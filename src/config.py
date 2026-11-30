"""Runtime configuration, driven by environment variables.

All values have safe defaults so the project runs with zero configuration.
No secrets are read here; see ``.env.example`` for the full list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Application configuration resolved from the environment."""

    model_path: Path
    data_path: Path
    host: str
    port: int
    log_level: str
    max_email_bytes: int

    @classmethod
    def from_env(cls) -> Config:
        return cls(
            model_path=Path(os.getenv("MODEL_PATH", str(ROOT / "models" / "classifier.joblib"))),
            data_path=Path(os.getenv("DATA_PATH", str(ROOT / "data" / "sample_emails.csv"))),
            host=os.getenv("HOST", "127.0.0.1"),
            port=_get_int("PORT", 8000),
            log_level=os.getenv("LOG_LEVEL", "info"),
            # Cap request size to protect the parser/model from abuse (1 MB default).
            max_email_bytes=_get_int("MAX_EMAIL_BYTES", 1_000_000),
        )


def get_config() -> Config:
    return Config.from_env()
