"""Approval-gated office actions, meeting-minutes action extractor, and SHA-256 hash-chained JSONL audit log."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .pii import redact_pii

GENESIS_AUDIT_HASH = "0" * 64
AUDIT_DOMAIN_PREFIX = b"FEISHU_AUDIT_V1:"

AUTO_APPROVED_ACTIONS = frozenset({"policy_qa", "meeting_summary", "draft_memo", "create_reminder"})
SENSITIVE_ACTIONS = frozenset(
    {
        "payment_transfer",
        "expense_payout",
        "hr_payroll_export",
        "role_escalation",
        "bulk_data_export",
        "external_webhook_send",
    }
)

_OWNER_RE = re.compile(r"(?:负责人|责任人|Owner|@)\s*[:：]?\s*([A-Za-z0-9_\u4e00-\u9fff]{1,20})")
_DUE_RE = re.compile(r"(?:截止|DDL|Due|日期)\s*[:：]?\s*(\d{4}-\d{2}-\d{2}|\d{1,2}月\d{1,2}日|本周[一二三四五六日]|明天)")
_ACTION_LINE_RE = re.compile(r"^(?:[-*•]|\d+[.)、])\s*(.+)$")


def extract_meeting_action_items(notes_text: str) -> Dict[str, Any]:
    """Deterministically extract structured action items from CN/EN meeting minutes with PII masking."""
    redacted_notes, pii_counts = redact_pii(notes_text)
    items: List[Dict[str, str]] = []

    for raw_line in redacted_notes.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_line = _ACTION_LINE_RE.match(line)
        is_explicit = m_line is not None
        candidate = m_line.group(1).strip() if m_line else line

        has_owner = _OWNER_RE.search(candidate)
        has_due = _DUE_RE.search(candidate)
        has_verb = any(
            kw in candidate.lower()
            for kw in ("完成", "跟进", "提交", "核对", "部署", "确认", "修复", "todo", "action", "deliver", "follow up")
        )
        if not (is_explicit or has_owner or (has_due and has_verb)):
            continue

        owner = has_owner.group(1) if has_owner else "UNASSIGNED"
        due = has_due.group(1) if has_due else "TBD"
        items.append(
            {
                "index": str(len(items) + 1),
                "owner": owner,
                "due_date": due,
                "task": candidate,
            }
        )

    return {
        "action_count": len(items),
        "action_items": items,
        "pii_redacted_total": pii_counts["total"],
    }


@dataclass(frozen=True)
class ActionDecision:
    action_type: str
    decision: str  # AUTO_APPROVED | PENDING_HUMAN_APPROVAL | APPROVED_WITH_TOKEN | DENIED
    reason: str
    requires_human_approval: bool
    sanitized_params: Dict[str, Any]


def evaluate_action_gate(
    *,
    action_type: str,
    actor_id: str,
    params: Dict[str, Any],
    approver_id: Optional[str] = None,
    approval_ticket_id: Optional[str] = None,
) -> ActionDecision:
    """Default-deny approval gate: only explicitly safe read/draft actions auto-approve."""
    safe_params = json.loads(redact_pii(json.dumps(params, ensure_ascii=False))[0])

    if not actor_id or not actor_id.strip():
        return ActionDecision(
            action_type=action_type,
            decision="DENIED",
            reason="Missing authenticated actor_id",
            requires_human_approval=True,
            sanitized_params=safe_params,
        )

    if action_type in AUTO_APPROVED_ACTIONS:
        return ActionDecision(
            action_type=action_type,
            decision="AUTO_APPROVED",
            reason=f"Read/draft action {action_type!r} permitted without escalation",
            requires_human_approval=False,
            sanitized_params=safe_params,
        )

    # Sensitive or unknown action -> default-deny unless independent human approver & ticket provided
    if approver_id and approval_ticket_id:
        if approver_id.strip() == actor_id.strip():
            return ActionDecision(
                action_type=action_type,
                decision="DENIED",
                reason="Self-approval forbidden (separation of duties violation)",
                requires_human_approval=True,
                sanitized_params=safe_params,
            )
        return ActionDecision(
            action_type=action_type,
            decision="APPROVED_WITH_TOKEN",
            reason=f"Explicit human approval recorded by {approver_id.strip()} (ticket {approval_ticket_id.strip()})",
            requires_human_approval=False,
            sanitized_params=safe_params,
        )

    category = "sensitive" if action_type in SENSITIVE_ACTIONS else "unregistered"
    return ActionDecision(
        action_type=action_type,
        decision="PENDING_HUMAN_APPROVAL",
        reason=f"Default-deny gate blocked {category} action {action_type!r} pending independent human approval",
        requires_human_approval=True,
        sanitized_params=safe_params,
    )


class HashChainedAuditLog:
    """Tamper-evident SHA-256 hash-chained JSONL audit log."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    @staticmethod
    def _compute_entry_hash(record_without_hash: Dict[str, Any]) -> str:
        canonical = json.dumps(
            record_without_hash,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(AUDIT_DOMAIN_PREFIX + canonical).hexdigest()

    def _read_last_seq_and_hash(self) -> Tuple[int, str]:
        if not self.log_path.exists():
            return 0, GENESIS_AUDIT_HASH
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return 0, GENESIS_AUDIT_HASH
        last = json.loads(lines[-1])
        return int(last["seq"]), str(last["entry_hash"])

    def append(self, event_type: str, actor: str, decision: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        safe_payload_json, _ = redact_pii(json.dumps(payload, sort_keys=True, ensure_ascii=False))
        payload_sha = hashlib.sha256(safe_payload_json.encode("utf-8")).hexdigest()
        with self._lock:
            last_seq, prev_hash = self._read_last_seq_and_hash()
            rec: Dict[str, Any] = {
                "seq": last_seq + 1,
                "prev_hash": prev_hash,
                "ts_epoch": round(time.time(), 3),
                "event_type": event_type,
                "actor": redact_pii(actor)[0],
                "decision": decision,
                "payload_sha256": payload_sha,
            }
            rec["entry_hash"] = self._compute_entry_hash(rec)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=True) + "\n")
            return rec

    def verify(self) -> Tuple[bool, int, List[str]]:
        if not self.log_path.exists():
            return True, 0, []
        lines = [ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        errors: List[str] = []
        expected_prev = GENESIS_AUDIT_HASH
        for idx, raw in enumerate(lines, start=1):
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as exc:
                errors.append(f"line {idx}: invalid JSON ({exc})")
                continue
            if rec.get("seq") != idx:
                errors.append(f"line {idx}: expected seq={idx}, got {rec.get('seq')!r}")
            if rec.get("prev_hash") != expected_prev:
                errors.append(f"line {idx}: prev_hash mismatch")
            stored_hash = rec.get("entry_hash")
            body = {k: v for k, v in rec.items() if k != "entry_hash"}
            computed = self._compute_entry_hash(body)
            if stored_hash != computed:
                errors.append(f"line {idx}: entry_hash mismatch")
            expected_prev = computed
        return len(errors) == 0, len(lines), errors
