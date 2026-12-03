"""Configuration from environment variables only (no secrets in code)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

APP_TITLE = "Dmytro Barinov — agent rekrutacyjny"
MCP_SERVER_NAME = "dmytro-barinov-recruiting-agent"
# Gemini entries are used only when GEMINI_API_KEY is set; otherwise the chain starts at the Groq models.
DEFAULT_CHAIN = (
    "gemini/gemini-4-hydrogen,gemini/gemini-3.5-flash-lite,openai/gpt-oss-120b,qwen/qwen3.8-27b,openai/gpt-oss-20b"
)


def load_dotenv(path: str | Path = ".env") -> None:
    """Tiny .env loader for local development (docker-compose uses env_file instead)."""
    p = Path(path)
    if not p.is_file():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = ""
    gemini_api_key: str = ""  # models named "gemini/<id>" in MODEL_CHAIN use Google's Gemini API
    admin_key: str = ""
    model_chain: tuple[str, ...] = tuple(DEFAULT_CHAIN.split(","))
    profile_path: str = "data/profile.md"
    db_path: str = "data/app.db"
    public_base_url: str = "http://localhost:8000"
    trusted_proxies: tuple[str, ...] = ("127.0.0.1",)
    global_daily_cap: int = 600
    default_code_per_day: int = 100
    default_code_per_min: int = 10
    max_question_chars: int = 1000
    max_answer_tokens: int = 500
    log_retention_days: int = 30
    guard_enabled: bool = True
    guard_model: str = "meta-llama/llama-prompt-guard-2-86m"
    guard_threshold: float = 0.9
    max_body_bytes: int = 8192
    failed_auth_per_min: int = 20
    ip_asks_per_min: int = 30
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "Settings":
        chain = os.environ.get("MODEL_CHAIN", "").strip() or DEFAULT_CHAIN
        proxies = os.environ.get("TRUSTED_PROXIES", "").strip() or "127.0.0.1"
        return cls(
            groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            admin_key=os.environ.get("ADMIN_KEY", "").strip(),
            model_chain=tuple(m.strip() for m in chain.split(",") if m.strip()),
            profile_path=os.environ.get("PROFILE_PATH", "").strip() or "data/profile.md",
            db_path=os.environ.get("DB_PATH", "").strip() or "data/app.db",
            public_base_url=(os.environ.get("PUBLIC_BASE_URL", "").strip() or "http://localhost:8000").rstrip("/"),
            trusted_proxies=tuple(p.strip() for p in proxies.split(",") if p.strip()),
            global_daily_cap=_int("GLOBAL_DAILY_CAP", 600),
            default_code_per_day=_int("DEFAULT_CODE_PER_DAY", 100),
            default_code_per_min=_int("DEFAULT_CODE_PER_MIN", 10),
            max_question_chars=_int("MAX_QUESTION_CHARS", 1000),
            max_answer_tokens=_int("MAX_ANSWER_TOKENS", 500),
            log_retention_days=_int("LOG_RETENTION_DAYS", 30),
            guard_enabled=_bool("GUARD_ENABLED", True),
            guard_model=os.environ.get("GUARD_MODEL", "").strip() or "meta-llama/llama-prompt-guard-2-86m",
        )
