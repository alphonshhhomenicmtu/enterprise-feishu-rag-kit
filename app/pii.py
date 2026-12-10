"""CN/EN PII redactor executed strictly BEFORE any external LLM call or audit log write."""

from __future__ import annotations

import re
from typing import Dict, Tuple

_CN_ID_RE = re.compile(r"(?<!\d)(\d{6})(?:19|20)(\d{6})(\d{3}[\dXx])(?!\d)")
_BANK_CARD_RE = re.compile(r"(?<!\d)(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})[\s-]?(\d{4,7})(?!\d)")
_CN_MOBILE_RE = re.compile(r"(?<!\d)(1[3-9]\d)(\d{4})(\d{4})(?!\d)")
_INTL_PHONE_RE = re.compile(r"(\+\d{1,3}[\s-]?)(\d{2,4})[\s-]?(\d{3,4})[\s-]?(\d{4})(?!\d)")
_EMAIL_RE = re.compile(r"\b([A-Za-z0-9._%+-])([A-Za-z0-9._%+-]*)(@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def redact_pii(text: str) -> Tuple[str, Dict[str, int]]:
    """Redact CN mobile, 18-digit Resident ID, bank/card numbers, emails, and international phones."""
    if not text:
        return "", {"cn_id": 0, "bank_card": 0, "cn_mobile": 0, "intl_phone": 0, "email": 0, "total": 0}

    counts = {"cn_id": 0, "bank_card": 0, "cn_mobile": 0, "intl_phone": 0, "email": 0}
    out = text

    def _apply(key: str, pattern: re.Pattern[str], fn) -> None:
        nonlocal out

        def _cb(m: re.Match[str]) -> str:
            counts[key] += 1
            return fn(m)

        out = pattern.sub(_cb, out)

    _apply("cn_id", _CN_ID_RE, lambda m: f"{m.group(1)}********{m.group(3)}")
    _apply("bank_card", _BANK_CARD_RE, lambda m: f"****-****-****-{m.group(4)[-4:]}")
    _apply("cn_mobile", _CN_MOBILE_RE, lambda m: f"{m.group(1)}****{m.group(3)}")
    _apply("intl_phone", _INTL_PHONE_RE, lambda m: f"{m.group(1)}***-***-{m.group(4)}")
    _apply("email", _EMAIL_RE, lambda m: f"{m.group(1)}***{m.group(3)}")

    counts["total"] = sum(counts.values())
    return out, counts
