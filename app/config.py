"""Environment-only application settings (zero hardcoded credentials)."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    knowledge_dir: Path
    data_dir: Path
    replay_window_sec: int = 300
    min_confidence: float = 0.22
    dedup_ttl_sec: int = 86_400
    dedup_max_entries: int = 50_000
    feishu_signing_secret: str = ""
    feishu_verification_token: str = ""
    dingtalk_signing_secret: str = ""
    wecom_callback_token: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_sec: float = 20.0

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "Settings":
        root = base_dir or Path(__file__).resolve().parent.parent
        kb_dir = Path(os.environ.get("APP_KNOWLEDGE_DIR", str(root / "knowledge_base")))
        data_dir = Path(os.environ.get("APP_DATA_DIR", str(root / "data")))
        return cls(
            knowledge_dir=kb_dir,
            data_dir=data_dir,
            replay_window_sec=int(os.environ.get("APP_REPLAY_WINDOW_SEC", "300")),
            min_confidence=float(os.environ.get("APP_MIN_CONFIDENCE", "0.22")),
            feishu_signing_secret=os.environ.get("FEISHU_SIGNING_SECRET", ""),
            feishu_verification_token=os.environ.get("FEISHU_VERIFICATION_TOKEN", ""),
            dingtalk_signing_secret=os.environ.get("DINGTALK_SIGNING_SECRET", ""),
            wecom_callback_token=os.environ.get("WECOM_CALLBACK_TOKEN", ""),
            llm_base_url=os.environ.get("LLM_BASE_URL", "").strip(),
            llm_api_key=os.environ.get("LLM_API_KEY", "").strip(),
            llm_model=os.environ.get("LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat",
            llm_timeout_sec=float(os.environ.get("LLM_TIMEOUT_SEC", "20")),
        )
