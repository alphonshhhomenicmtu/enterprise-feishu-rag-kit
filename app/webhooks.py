"""Feishu / DingTalk / WeCom webhook verification, replay-window guard, and SQLite event_id dedup."""

from __future__ import annotations

import base64
import hashlib
import hmac
from pathlib import Path
import sqlite3
import threading
import time
from typing import Optional, Tuple


class WebhookAuthError(PermissionError):
    """Raised when signature, token, or replay-window checks fail."""


def normalize_epoch_seconds(ts_raw: str | int | float) -> float:
    """Parse Unix epoch timestamp in either seconds or milliseconds."""
    try:
        val = float(str(ts_raw).strip())
    except (TypeError, ValueError) as exc:
        raise WebhookAuthError(f"Invalid webhook timestamp: {ts_raw!r}") from exc
    if val <= 0:
        raise WebhookAuthError(f"Non-positive webhook timestamp: {ts_raw!r}")
    # Treat 13-digit epoch values as milliseconds (standard for DingTalk)
    if val > 1e11:
        val = val / 1000.0
    return val


def verify_replay_window(
    ts_raw: str | int | float,
    *,
    max_skew_sec: int = 300,
    now_epoch: Optional[float] = None,
) -> float:
    """Reject stale or future-dated webhooks outside +/- max_skew_sec."""
    ts_sec = normalize_epoch_seconds(ts_raw)
    now = time.time() if now_epoch is None else float(now_epoch)
    skew = abs(now - ts_sec)
    if skew > max_skew_sec:
        raise WebhookAuthError(
            f"Replay window exceeded: skew={skew:.1f}s > {max_skew_sec}s"
        )
    return ts_sec


def compute_feishu_hmac_signature(
    secret: str,
    timestamp: str,
    nonce: str,
    raw_body: bytes,
) -> str:
    """Compute hex HMAC-SHA256 signature over Feishu timestamp + nonce + raw_body."""
    msg = f"{timestamp}\n{nonce}\n".encode("utf-8") + raw_body
    return hmac.new(secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def verify_feishu_signature(
    *,
    secret: str,
    timestamp: str,
    nonce: str,
    raw_body: bytes,
    provided_signature: str,
    max_skew_sec: int = 300,
    now_epoch: Optional[float] = None,
) -> None:
    if not secret:
        raise WebhookAuthError("Feishu signing secret is not configured (fail closed)")
    if not timestamp or not nonce or not provided_signature:
        raise WebhookAuthError("Missing Feishu signature headers")
    verify_replay_window(timestamp, max_skew_sec=max_skew_sec, now_epoch=now_epoch)
    expected = compute_feishu_hmac_signature(secret, timestamp, nonce, raw_body)
    cleaned = provided_signature.strip().lower()
    if cleaned.startswith("sha256="):
        cleaned = cleaned[7:]
    if len(cleaned) != len(expected) or not hmac.compare_digest(cleaned, expected):
        raise WebhookAuthError("Feishu HMAC-SHA256 signature mismatch")


def compute_dingtalk_signature(secret: str, timestamp_ms: str) -> str:
    """Compute official DingTalk Bot base64(HMAC-SHA256(secret, timestamp_ms + '\\n' + secret))."""
    string_to_sign = f"{timestamp_ms}\n{secret}".encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), string_to_sign, hashlib.sha256).digest()
    return base64.b64encode(digest).decode("utf-8")


def verify_dingtalk_signature(
    *,
    secret: str,
    timestamp_ms: str,
    provided_sign: str,
    max_skew_sec: int = 300,
    now_epoch: Optional[float] = None,
) -> None:
    if not secret:
        raise WebhookAuthError("DingTalk signing secret is not configured (fail closed)")
    if not timestamp_ms or not provided_sign:
        raise WebhookAuthError("Missing DingTalk timestamp or sign header")
    verify_replay_window(timestamp_ms, max_skew_sec=max_skew_sec, now_epoch=now_epoch)
    expected = compute_dingtalk_signature(secret, timestamp_ms.strip())
    got = provided_sign.strip()
    if len(got) != len(expected) or not hmac.compare_digest(got, expected):
        raise WebhookAuthError("DingTalk HMAC-SHA256 signature mismatch")


def compute_wecom_signature(token: str, timestamp: str, nonce: str, payload: str = "") -> str:
    """Compute official WeCom SHA-1 signature over lexicographically sorted fields."""
    parts = [token, timestamp, nonce]
    if payload:
        parts.append(payload)
    parts.sort()
    return hashlib.sha1("".join(parts).encode("utf-8")).hexdigest()


def verify_wecom_signature(
    *,
    token: str,
    timestamp: str,
    nonce: str,
    provided_signature: str,
    payload: str = "",
    max_skew_sec: int = 300,
    now_epoch: Optional[float] = None,
) -> None:
    if not token:
        raise WebhookAuthError("WeCom callback token is not configured (fail closed)")
    if not timestamp or not nonce or not provided_signature:
        raise WebhookAuthError("Missing WeCom signature parameters")
    verify_replay_window(timestamp, max_skew_sec=max_skew_sec, now_epoch=now_epoch)
    expected = compute_wecom_signature(token, timestamp.strip(), nonce.strip(), payload)
    got = provided_signature.strip().lower()
    if len(got) != len(expected) or not hmac.compare_digest(got, expected):
        raise WebhookAuthError("WeCom signature mismatch")


class EventDedupStore:
    """SQLite-backed bounded-TTL idempotent event_id store (survives restarts, prevents OOM)."""

    def __init__(self, db_path: Path, ttl_sec: int = 86_400, max_entries: int = 50_000) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_sec = ttl_sec
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=15000")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS seen_events (
                        event_key TEXT PRIMARY KEY,
                        seen_at REAL NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_seen_at ON seen_events(seen_at)")
                conn.execute("COMMIT")
            finally:
                conn.close()

    def check_and_mark(self, channel: str, event_id: str, now_epoch: Optional[float] = None) -> Tuple[bool, str]:
        """Return (is_new, composite_key). False means duplicate retry already processed."""
        now = time.time() if now_epoch is None else float(now_epoch)
        key = f"{channel}:{event_id.strip()}"
        cutoff = now - self.ttl_sec
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM seen_events WHERE seen_at < ?", (cutoff,))
                existing = conn.execute(
                    "SELECT 1 FROM seen_events WHERE event_key = ?",
                    (key,),
                ).fetchone()
                if existing is not None:
                    conn.execute("COMMIT")
                    return False, key
                conn.execute(
                    "INSERT INTO seen_events (event_key, seen_at) VALUES (?, ?)",
                    (key, now),
                )
                count_row = conn.execute("SELECT COUNT(*) FROM seen_events").fetchone()
                if count_row and int(count_row[0]) > self.max_entries:
                    excess = int(count_row[0]) - self.max_entries
                    conn.execute(
                        """
                        DELETE FROM seen_events
                        WHERE event_key IN (
                            SELECT event_key FROM seen_events ORDER BY seen_at ASC LIMIT ?
                        )
                        """,
                        (excess,),
                    )
                conn.execute("COMMIT")
                return True, key
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
            finally:
                conn.close()
