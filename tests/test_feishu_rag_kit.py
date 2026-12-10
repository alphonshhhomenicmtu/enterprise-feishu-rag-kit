"""Comprehensive pytest suite (>=25 tests) for Enterprise Feishu/DingTalk/WeCom Private RAG Kit."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

from fastapi.testclient import TestClient
import httpx
import pytest
import yaml

from app.actions import HashChainedAuditLog, evaluate_action_gate, extract_meeting_action_items
from app.config import Settings
from app.llm import PluggableLLMClient
from app.main import create_app
from app.pii import redact_pii
from app.rag import PrivateCitationRAG
from app.webhooks import (
    EventDedupStore,
    compute_dingtalk_signature,
    compute_feishu_hmac_signature,
    compute_wecom_signature,
)

KIT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = KIT_ROOT / "knowledge_base"


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        knowledge_dir=KB_DIR,
        data_dir=tmp_path / "data",
        replay_window_sec=300,
        min_confidence=0.22,
        feishu_signing_secret="test-feishu-signing-key",
        feishu_verification_token="test-feishu-verify-tok",
        dingtalk_signing_secret="test-dingtalk-signing-key",
        wecom_callback_token="test-wecom-token",
        llm_base_url="",
        llm_api_key="",
    )


def _make_client(tmp_path: Path, llm_client: PluggableLLMClient | None = None) -> TestClient:
    app = create_app(settings=_make_settings(tmp_path), llm_client=llm_client)
    return TestClient(app)


# ===========================================================================
# 1. HEALTH & OFFLINE DEFAULT MODE
# ===========================================================================
def test_health_reports_indexed_chunks_and_offline_mode(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] >= 10
    assert body["llm_mode"] == "offline_extractive"
    assert body["audit_chain_valid"] is True


# ===========================================================================
# 2. FEISHU WEBHOOK: CHALLENGE, HMAC-SHA256, REPLAY GUARD, EVENT_ID DEDUP
# ===========================================================================
def test_feishu_url_verification_challenge_and_bad_token_rejected(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ok_resp = client.post(
        "/webhooks/feishu",
        json={"type": "url_verification", "token": "test-feishu-verify-tok", "challenge": "chal-9988"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"challenge": "chal-9988"}

    bad_resp = client.post(
        "/webhooks/feishu",
        json={"type": "url_verification", "token": "wrong-token", "challenge": "chal-9988"},
    )
    assert bad_resp.status_code == 401


def test_feishu_valid_hmac_returns_cited_rag_answer_and_deduplicates_retry(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    payload = {
        "header": {"event_id": "feishu-evt-001"},
        "event": {
            "sender": {"sender_id": "ou_12345"},
            "message": {"text": "北京出差住宿报销上限是多少？"},
        },
    }
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    ts = str(int(time.time()))
    nonce = "n-123456"
    sig = compute_feishu_hmac_signature("test-feishu-signing-key", ts, nonce, raw)
    headers = {
        "Content-Type": "application/json",
        "X-Lark-Request-Timestamp": ts,
        "X-Lark-Request-Nonce": nonce,
        "X-Lark-Signature": sig,
    }

    r1 = client.post("/webhooks/feishu", content=raw, headers=headers)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "processed"
    assert d1["deduplicated"] is False
    assert d1["reply"]["refused"] is False
    assert "650" in d1["reply"]["answer"]
    assert any("finance_reimbursement_sop.md §" in c["citation_label"] for c in d1["reply"]["citations"])

    # Exact webhook retry with same event_id MUST deduplicate cleanly
    r2 = client.post("/webhooks/feishu", content=raw, headers=headers)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "duplicate_ignored"
    assert d2["deduplicated"] is True

    # Audit log should have strictly 1 entry (retry did not trigger duplicate work)
    verify = client.get("/api/v1/audit/verify").json()
    assert verify["valid"] is True and verify["entry_count"] == 1


def test_feishu_tampered_signature_rejected_401(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    raw = json.dumps({"header": {"event_id": "feishu-bad-sig"}, "text": "年假几天"}).encode("utf-8")
    ts = str(int(time.time()))
    nonce = "n-abc"
    sig = compute_feishu_hmac_signature("test-feishu-signing-key", ts, nonce, raw)
    tampered = ("0" if sig[0] != "0" else "1") + sig[1:]

    resp = client.post(
        "/webhooks/feishu",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Lark-Request-Timestamp": ts,
            "X-Lark-Request-Nonce": nonce,
            "X-Lark-Signature": tampered,
        },
    )
    assert resp.status_code == 401


@pytest.mark.parametrize("offset_sec", [-360, 360])
def test_feishu_replay_window_rejects_stale_and_future_timestamps(tmp_path: Path, offset_sec: int) -> None:
    client = _make_client(tmp_path)
    raw = json.dumps({"header": {"event_id": f"feishu-ts-{offset_sec}"}, "text": "年假"}).encode("utf-8")
    ts = str(int(time.time()) + offset_sec)
    nonce = "n-replay"
    sig = compute_feishu_hmac_signature("test-feishu-signing-key", ts, nonce, raw)

    resp = client.post(
        "/webhooks/feishu",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Lark-Request-Timestamp": ts,
            "X-Lark-Request-Nonce": nonce,
            "X-Lark-Signature": sig,
        },
    )
    assert resp.status_code == 401
    assert "Replay window exceeded" in resp.json()["detail"]


def test_dedup_store_persists_across_process_restart(tmp_path: Path) -> None:
    db = tmp_path / "dedup.db"
    s1 = EventDedupStore(db)
    is_new_1, _ = s1.check_and_mark("feishu", "evt-persist-1", now_epoch=1000.0)
    assert is_new_1 is True

    s2 = EventDedupStore(db)
    is_new_2, _ = s2.check_and_mark("feishu", "evt-persist-1", now_epoch=1050.0)
    assert is_new_2 is False


# ===========================================================================
# 3. DINGTALK & WECOM WEBHOOK VERIFICATION + DEDUP + FAIL-CLOSED
# ===========================================================================
def test_dingtalk_valid_hmac_and_dedup_and_replay_rejection(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ts_ms = str(int(time.time() * 1000))
    sign = compute_dingtalk_signature("test-dingtalk-signing-key", ts_ms)
    body = {"msgId": "dt-msg-01", "senderStaffId": "staff_01", "text": {"content": "病假超过两天需要医院证明吗"}}

    r1 = client.post("/webhooks/dingtalk", json=body, headers={"timestamp": ts_ms, "sign": sign})
    assert r1.status_code == 200
    assert r1.json()["deduplicated"] is False
    assert "二级及以上公立医院" in r1.json()["reply"]["answer"]

    r2 = client.post("/webhooks/dingtalk", json=body, headers={"timestamp": ts_ms, "sign": sign})
    assert r2.status_code == 200
    assert r2.json()["deduplicated"] is True

    # Wrong signature -> 401
    r_bad = client.post("/webhooks/dingtalk", json=body, headers={"timestamp": ts_ms, "sign": "invalid-sign"})
    assert r_bad.status_code == 401

    # Stale timestamp (>300s) -> 401
    stale_ms = str(int((time.time() - 400) * 1000))
    stale_sign = compute_dingtalk_signature("test-dingtalk-signing-key", stale_ms)
    r_stale = client.post("/webhooks/dingtalk", json=body, headers={"timestamp": stale_ms, "sign": stale_sign})
    assert r_stale.status_code == 401


def test_wecom_handshake_and_post_callback_with_dedup(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    ts = str(int(time.time()))
    nonce = "wc-nonce-1"
    echostr = "echo-hello-99"
    sig_get = compute_wecom_signature("test-wecom-token", ts, nonce, echostr)

    g_ok = client.get(
        "/webhooks/wecom",
        params={"msg_signature": sig_get, "timestamp": ts, "nonce": nonce, "echostr": echostr},
    )
    assert g_ok.status_code == 200
    assert g_ok.json() == {"echostr": echostr}

    g_bad = client.get(
        "/webhooks/wecom",
        params={"msg_signature": "0" * 40, "timestamp": ts, "nonce": nonce, "echostr": echostr},
    )
    assert g_bad.status_code == 401

    raw = json.dumps({"MsgId": "wc-msg-77", "FromUserName": "u_wc", "Content": "供应商付款条款 30%定金"}).encode("utf-8")
    sig_post = compute_wecom_signature("test-wecom-token", ts, nonce, raw.decode("utf-8"))
    p1 = client.post(
        "/webhooks/wecom",
        params={"msg_signature": sig_post, "timestamp": ts, "nonce": nonce},
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert p1.status_code == 200
    assert p1.json()["deduplicated"] is False
    assert "30%" in p1.json()["reply"]["answer"]

    p2 = client.post(
        "/webhooks/wecom",
        params={"msg_signature": sig_post, "timestamp": ts, "nonce": nonce},
        content=raw,
        headers={"Content-Type": "application/json"},
    )
    assert p2.status_code == 200
    assert p2.json()["deduplicated"] is True


def test_webhooks_fail_closed_when_secrets_missing(tmp_path: Path) -> None:
    empty_cfg = Settings(knowledge_dir=KB_DIR, data_dir=tmp_path / "data")
    client = TestClient(create_app(settings=empty_cfg))
    ts = str(int(time.time()))
    r = client.post(
        "/webhooks/feishu",
        json={"header": {"event_id": "e1"}, "text": "hello"},
        headers={"X-Lark-Request-Timestamp": ts, "X-Lark-Request-Nonce": "x", "X-Lark-Signature": "abc"},
    )
    assert r.status_code == 401


# ===========================================================================
# 4. MULTI-FORMAT CITATION RAG & ZERO-HALLUCINATION REFUSAL
# ===========================================================================
@pytest.mark.parametrize(
    "query,expected_doc,expected_snippet",
    [
        ("上海出差每晚住宿上限多少钱？", "finance_reimbursement_sop.md", "650"),
        ("入职满3年有几天带薪年假，能否顺延？", "hr_leave_policy.md", "3 月 31 日"),
        ("办公网与VPN故障的响应时间是多少分钟？", "vendor_sla_contacts.csv", "15"),
        ("Webhook回调需要开启什么防重放时间窗？", "it_security_guide.txt", "300"),
        ("软件采购超过30000元需要谁审批？", "procurement_thresholds.json", "三家比价"),
        ("Tier-1 hotel cap for travel", "finance_reimbursement_sop.md", "650"),
    ],
)
def test_rag_retrieves_accurate_citations_across_md_csv_txt_json(
    query: str, expected_doc: str, expected_snippet: str
) -> None:
    rag = PrivateCitationRAG(KB_DIR, min_confidence=0.22)
    ans = rag.answer(query)
    assert ans.refused is False
    assert ans.confidence >= 0.22
    assert expected_snippet in ans.answer
    assert any(c.doc_name == expected_doc and c.citation_label.startswith(f"[{expected_doc} §") for c in ans.citations)


@pytest.mark.parametrize(
    "ood_query",
    [
        "明天沪深300指数收盘点位预测是多少？",
        "火星液氧甲烷火箭发动机推重比配方",
        "Quantum gravity string theory compactification manifold",
    ],
)
def test_rag_refuses_out_of_domain_queries_zero_hallucination(ood_query: str) -> None:
    rag = PrivateCitationRAG(KB_DIR, min_confidence=0.22)
    ans = rag.answer(ood_query)
    assert ans.refused is True
    assert ans.citations == []
    assert ans.confidence < 0.22
    assert "拒答" in ans.answer


# ===========================================================================
# 5. PII REDACTION BEFORE ANY EXTERNAL LLM CALL
# ===========================================================================
def test_pii_redactor_masks_all_five_cn_en_patterns() -> None:
    raw = "张三 13812345678 身份证 11010119920512123X 卡号 6222021001123456789 邮箱 zhang.san@corp.cn 电话 +1-415-555-0199"
    masked, counts = redact_pii(raw)
    assert counts["total"] == 5
    for secret in ("13812345678", "11010119920512123X", "6222021001123456789", "zhang.san@corp.cn", "415-555-0199"):
        assert secret not in masked


def test_pii_redacted_strictly_before_external_llm_request(tmp_path: Path) -> None:
    captured_requests: List[Dict[str, Any]] = []

    def _mock_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured_requests.append(payload)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "P1 响应 15 分钟 [vendor_sla_contacts.csv §办公网与VPN故障]"}}]},
        )

    llm = PluggableLLMClient(
        base_url="https://mock-llm.invalid/v1",
        api_key="ephemeral-test-placeholder",
        model="mock-model",
        transport=httpx.MockTransport(_mock_handler),
    )
    client = _make_client(tmp_path, llm_client=llm)

    resp = client.post(
        "/api/v1/ask",
        json={
            "actor_id": "u_alice",
            "query": "我是 13899998888 邮箱 alice@buyer.cn，请问办公网与VPN故障 SLA 响应时间是多少？",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "openai_compatible_llm"
    assert body["pii_redacted_total"] >= 4  # 2 in user query + 2 in vendor_sla_contacts.csv chunk
    assert len(captured_requests) == 1

    outbound_wire = json.dumps(captured_requests[0], ensure_ascii=False)
    # Neither user PII nor CSV oncall PII may ever leave the boundary to external LLM!
    for raw_pii in ("13899998888", "alice@buyer.cn", "13800138001", "it_ops@synthetic-corp.example"):
        assert raw_pii not in outbound_wire
    assert "138****8888" in outbound_wire
    assert "138****8001" in outbound_wire


# ===========================================================================
# 6. MEETING EXTRACTOR, DEFAULT-DENY APPROVAL GATE & TAMPER-EVIDENT AUDIT LOG
# ===========================================================================
def test_meeting_action_extractor_parses_cn_en_owners_deadlines_and_masks_pii(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    notes = """
    周例会纪要：
    1. 负责人:张伟 完成跨境财务对账脚本交付 截止:2026-12-12 联系 13911112222
    2. Owner:Alice Deliver Feishu webhook signing update Due:2026-12-15
    - 核对供应商 SLA 文档（无负责人）
    """
    resp = client.post("/api/v1/meeting/extract", json={"notes": notes, "actor_id": "pm_1"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["action_count"] == 3
    assert data["pii_redacted_total"] == 1
    assert data["action_items"][0]["owner"] == "张伟"
    assert data["action_items"][0]["due_date"] == "2026-12-12"
    assert "13911112222" not in data["action_items"][0]["task"]
    assert data["action_items"][1]["owner"] == "Alice"
    assert data["action_items"][1]["due_date"] == "2026-12-15"


def test_default_deny_approval_gate_and_separation_of_duties(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Safe read/draft action auto-approves
    r_safe = client.post(
        "/api/v1/actions/propose",
        json={"action_type": "policy_qa", "actor_id": "emp_1", "params": {"topic": "travel"}},
    )
    assert r_safe.json()["decision"] == "AUTO_APPROVED"
    assert r_safe.json()["requires_human_approval"] is False

    # Sensitive & unknown actions default-deny pending human approval
    for action in ("payment_transfer", "hr_payroll_export", "unknown_shell_exec"):
        r_block = client.post(
            "/api/v1/actions/propose",
            json={"action_type": action, "actor_id": "emp_1", "params": {"phone": "13812345678"}},
        )
        b = r_block.json()
        assert b["decision"] == "PENDING_HUMAN_APPROVAL"
        assert b["requires_human_approval"] is True
        assert "13812345678" not in json.dumps(b)

    # Self-approval denied (separation of duties)
    r_self = client.post(
        "/api/v1/actions/propose",
        json={
            "action_type": "payment_transfer",
            "actor_id": "emp_1",
            "params": {"amount": 5000},
            "approver_id": "emp_1",
            "approval_ticket_id": "APPR-1",
        },
    )
    assert r_self.json()["decision"] == "DENIED"

    # Independent human approver succeeds
    r_ok = client.post(
        "/api/v1/actions/propose",
        json={
            "action_type": "payment_transfer",
            "actor_id": "emp_1",
            "params": {"amount": 5000},
            "approver_id": "cfo_2",
            "approval_ticket_id": "APPR-2026-009",
        },
    )
    assert r_ok.json()["decision"] == "APPROVED_WITH_TOKEN"


def test_sha256_audit_chain_detects_single_byte_tampering(tmp_path: Path) -> None:
    log_path = tmp_path / "audit.jsonl"
    log = HashChainedAuditLog(log_path)
    log.append("policy_qa", "u1", "ANSWERED", {"q": "hotel"})
    log.append("action_gate", "u1", "PENDING_HUMAN_APPROVAL", {"action": "payment_transfer"})

    ok, count, errs = log.verify()
    assert ok is True and count == 2 and errs == []

    # Tamper line 1 decision from ANSWERED -> AUTO_APPROVED
    raw = log_path.read_text(encoding="utf-8")
    log_path.write_text(raw.replace('"ANSWERED"', '"AUTO_APPROVED"', 1), encoding="utf-8")
    ok_bad, _, errs_bad = log.verify()
    assert ok_bad is False and len(errs_bad) >= 1


# ===========================================================================
# 7. DOCKER COMPOSE & DEPLOYMENT HARDENING VALIDATION
# ===========================================================================
def test_docker_compose_and_dockerfile_security_hardening() -> None:
    compose = yaml.safe_load((KIT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    svc = compose["services"]["feishu-rag-agent"]
    assert "8080:8080" in svc["ports"]
    assert "no-new-privileges:true" in svc["security_opt"]
    assert any(str(v).endswith(":ro") for v in svc["volumes"])
    assert "healthcheck" in svc

    dockerfile = (KIT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
