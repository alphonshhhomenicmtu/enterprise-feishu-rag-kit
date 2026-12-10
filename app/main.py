"""FastAPI application wiring Feishu/DingTalk/WeCom webhooks, private citation RAG, and approval-gated actions."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field

from .actions import HashChainedAuditLog, evaluate_action_gate, extract_meeting_action_items
from .config import Settings
from .llm import PluggableLLMClient
from .rag import PrivateCitationRAG
from .webhooks import (
    EventDedupStore,
    WebhookAuthError,
    verify_dingtalk_signature,
    verify_feishu_signature,
    verify_wecom_signature,
)


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    actor_id: str = Field(default="anonymous")
    top_k: int = Field(default=3, ge=1, le=8)


class MeetingExtractRequest(BaseModel):
    notes: str = Field(..., min_length=1, max_length=20_000)
    actor_id: str = Field(default="meeting_bot")


class ActionProposalRequest(BaseModel):
    action_type: str = Field(..., min_length=1, max_length=100)
    actor_id: str = Field(..., min_length=1, max_length=100)
    params: Dict[str, Any] = Field(default_factory=dict)
    approver_id: Optional[str] = None
    approval_ticket_id: Optional[str] = None


def create_app(
    settings: Optional[Settings] = None,
    llm_client: Optional[PluggableLLMClient] = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)

    rag = PrivateCitationRAG(cfg.knowledge_dir, min_confidence=cfg.min_confidence)
    dedup = EventDedupStore(
        cfg.data_dir / "webhook_dedup.db",
        ttl_sec=cfg.dedup_ttl_sec,
        max_entries=cfg.dedup_max_entries,
    )
    audit = HashChainedAuditLog(cfg.data_dir / "audit_chain.jsonl")
    llm = llm_client or PluggableLLMClient(
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
        model=cfg.llm_model,
        timeout_sec=cfg.llm_timeout_sec,
    )

    app = FastAPI(
        title="Enterprise Feishu/DingTalk/WeCom Private RAG & Office Agent",
        version="1.0.0",
    )
    app.state.settings = cfg
    app.state.rag = rag
    app.state.dedup = dedup
    app.state.audit = audit
    app.state.llm = llm

    def _serialize_rag(ans) -> Dict[str, Any]:
        return {
            "query_redacted": ans.query_redacted,
            "answer": ans.answer,
            "refused": ans.refused,
            "confidence": ans.confidence,
            "mode": ans.mode,
            "pii_redacted_total": ans.pii_redacted_total,
            "citations": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_name": c.doc_name,
                    "section": c.section,
                    "citation_label": c.citation_label,
                    "score": c.score,
                    "excerpt": c.excerpt,
                }
                for c in ans.citations
            ],
        }

    @app.get("/health")
    def health() -> Dict[str, Any]:
        ok, count, _ = audit.verify()
        return {
            "status": "ok",
            "indexed_chunks": len(rag.chunks),
            "llm_mode": "openai_compatible_llm" if llm.is_configured else "offline_extractive",
            "audit_chain_valid": ok,
            "audit_entries": count,
        }

    @app.post("/api/v1/ask")
    def ask_policy(req: AskRequest) -> Dict[str, Any]:
        ans = rag.answer(req.query, llm_client=llm, top_k=req.top_k)
        out = _serialize_rag(ans)
        audit.append(
            "policy_qa",
            req.actor_id,
            "REFUSED" if ans.refused else "ANSWERED",
            {"query": ans.query_redacted, "confidence": ans.confidence, "citations": len(ans.citations)},
        )
        return out

    @app.post("/api/v1/meeting/extract")
    def meeting_extract(req: MeetingExtractRequest) -> Dict[str, Any]:
        extracted = extract_meeting_action_items(req.notes)
        audit.append("meeting_extract", req.actor_id, "EXTRACTED", {"count": extracted["action_count"]})
        return extracted

    @app.post("/api/v1/actions/propose")
    def propose_action(req: ActionProposalRequest) -> Dict[str, Any]:
        decision = evaluate_action_gate(
            action_type=req.action_type,
            actor_id=req.actor_id,
            params=req.params,
            approver_id=req.approver_id,
            approval_ticket_id=req.approval_ticket_id,
        )
        audit.append(
            "action_gate",
            req.actor_id,
            decision.decision,
            {"action_type": decision.action_type, "reason": decision.reason},
        )
        return {
            "action_type": decision.action_type,
            "decision": decision.decision,
            "reason": decision.reason,
            "requires_human_approval": decision.requires_human_approval,
            "sanitized_params": decision.sanitized_params,
        }

    @app.get("/api/v1/audit/verify")
    def verify_audit() -> Dict[str, Any]:
        valid, entry_count, errors = audit.verify()
        return {"valid": valid, "entry_count": entry_count, "errors": errors}

    @app.post("/webhooks/feishu")
    async def feishu_webhook(request: Request) -> Dict[str, Any]:
        raw_body = await request.body()
        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc

        # Challenge handshake (url_verification)
        if payload.get("type") == "url_verification":
            expected_token = cfg.feishu_verification_token
            if expected_token and payload.get("token") != expected_token:
                raise HTTPException(status_code=401, detail="Invalid Feishu verification token")
            return {"challenge": str(payload.get("challenge", ""))}

        try:
            verify_feishu_signature(
                secret=cfg.feishu_signing_secret,
                timestamp=request.headers.get("X-Lark-Request-Timestamp", ""),
                nonce=request.headers.get("X-Lark-Request-Nonce", ""),
                raw_body=raw_body,
                provided_signature=request.headers.get("X-Lark-Signature", ""),
                max_skew_sec=cfg.replay_window_sec,
            )
        except WebhookAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        event_id = str(
            payload.get("header", {}).get("event_id")
            or payload.get("event_id")
            or ""
        ).strip()
        if not event_id:
            raise HTTPException(status_code=400, detail="Missing Feishu event_id")

        is_new, _ = dedup.check_and_mark("feishu", event_id)
        if not is_new:
            return {"status": "duplicate_ignored", "deduplicated": True, "event_id": event_id}

        text = str(
            payload.get("event", {}).get("message", {}).get("text")
            or payload.get("text")
            or ""
        ).strip()
        actor = str(payload.get("event", {}).get("sender", {}).get("sender_id", "feishu_user"))
        ans = rag.answer(text, llm_client=llm)
        audit.append(
            "webhook_feishu",
            actor,
            "REFUSED" if ans.refused else "ANSWERED",
            {"event_id": event_id, "confidence": ans.confidence},
        )
        return {"status": "processed", "deduplicated": False, "event_id": event_id, "reply": _serialize_rag(ans)}

    @app.post("/webhooks/dingtalk")
    async def dingtalk_webhook(request: Request) -> Dict[str, Any]:
        raw_body = await request.body()
        try:
            verify_dingtalk_signature(
                secret=cfg.dingtalk_signing_secret,
                timestamp_ms=request.headers.get("timestamp", ""),
                provided_sign=request.headers.get("sign", ""),
                max_skew_sec=cfg.replay_window_sec,
            )
        except WebhookAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc

        event_id = str(payload.get("msgId") or payload.get("event_id") or "").strip()
        if not event_id:
            raise HTTPException(status_code=400, detail="Missing DingTalk msgId/event_id")

        is_new, _ = dedup.check_and_mark("dingtalk", event_id)
        if not is_new:
            return {"status": "duplicate_ignored", "deduplicated": True, "event_id": event_id}

        text = str(payload.get("text", {}).get("content") if isinstance(payload.get("text"), dict) else payload.get("text", "")).strip()
        actor = str(payload.get("senderStaffId") or payload.get("senderNick") or "dingtalk_user")
        ans = rag.answer(text, llm_client=llm)
        audit.append(
            "webhook_dingtalk",
            actor,
            "REFUSED" if ans.refused else "ANSWERED",
            {"event_id": event_id, "confidence": ans.confidence},
        )
        return {"status": "processed", "deduplicated": False, "event_id": event_id, "reply": _serialize_rag(ans)}

    @app.get("/webhooks/wecom")
    def wecom_handshake(
        msg_signature: str = Query(...),
        timestamp: str = Query(...),
        nonce: str = Query(...),
        echostr: str = Query(...),
    ) -> Dict[str, str]:
        try:
            verify_wecom_signature(
                token=cfg.wecom_callback_token,
                timestamp=timestamp,
                nonce=nonce,
                provided_signature=msg_signature,
                payload=echostr,
                max_skew_sec=cfg.replay_window_sec,
            )
        except WebhookAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        return {"echostr": echostr}

    @app.post("/webhooks/wecom")
    async def wecom_webhook(
        request: Request,
        msg_signature: str = Query(...),
        timestamp: str = Query(...),
        nonce: str = Query(...),
    ) -> Dict[str, Any]:
        raw_body = await request.body()
        raw_text = raw_body.decode("utf-8")
        try:
            verify_wecom_signature(
                token=cfg.wecom_callback_token,
                timestamp=timestamp,
                nonce=nonce,
                provided_signature=msg_signature,
                payload=raw_text,
                max_skew_sec=cfg.replay_window_sec,
            )
        except WebhookAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

        try:
            payload = json.loads(raw_text)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON body") from exc

        event_id = str(payload.get("MsgId") or payload.get("event_id") or "").strip()
        if not event_id:
            raise HTTPException(status_code=400, detail="Missing WeCom MsgId/event_id")

        is_new, _ = dedup.check_and_mark("wecom", event_id)
        if not is_new:
            return {"status": "duplicate_ignored", "deduplicated": True, "event_id": event_id}

        text = str(payload.get("Content") or payload.get("text") or "").strip()
        actor = str(payload.get("FromUserName") or "wecom_user")
        ans = rag.answer(text, llm_client=llm)
        audit.append(
            "webhook_wecom",
            actor,
            "REFUSED" if ans.refused else "ANSWERED",
            {"event_id": event_id, "confidence": ans.confidence},
        )
        return {"status": "processed", "deduplicated": False, "event_id": event_id, "reply": _serialize_rag(ans)}

    return app


app = create_app()
