"""Configuration, model IDs, dates, paths, and rate limits for the crossword engine."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

# API keys loaded from .env / environment
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GUARDIAN_API_KEY: str = os.getenv("GUARDIAN_API_KEY", "").strip()

# Model IDs
CREATOR_MODEL: str = "gemini-3.8-flash"
PLAYER_MODEL: str = "gemini-3.5-flash-lite"

# Dataset date splits
TRAIN_DATES: list[str] = [
    "2026-12-20",
    "2026-12-21",
    "2026-12-22",
    "2026-12-23",
    "2026-12-28",
]
FINAL_DATES: list[str] = [
    "2026-12-30",
    "2026-12-31",
    "2027-01-01",
]

# Directories and quota timezone
DATA_DIR: Path = PROJECT_ROOT / "data"
CACHE_DIR: Path = PROJECT_ROOT / "cache"
LLM_CACHE_DIR: Path = CACHE_DIR / "llm"
LLM_USAGE_FILE: Path = CACHE_DIR / "usage.json"
RUNS_DIR: Path = PROJECT_ROOT / "runs"
RUNS_BUILD_DIR: Path = RUNS_DIR / "build"
QUOTA_TIMEZONE: str = "America/Los_Angeles"


@dataclass(frozen=True)
class ModelLimits:
    """Per-model request and token rate limits."""

    rpm: int
    rpd: int
    tpm: int


DEFAULT_RPM: int = 5
DEFAULT_RPD: int = 20
DEFAULT_TPM: int = 250_000


def _read_positive_int(env_name: str, default: int) -> int:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be an integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{env_name} must be > 0, got {value}")
    return value


MODEL_RATE_LIMITS: dict[str, ModelLimits] = {
    CREATOR_MODEL: ModelLimits(
        rpm=_read_positive_int("CREATOR_RPM", 5),
        rpd=_read_positive_int("CREATOR_RPD", 20),
        tpm=_read_positive_int("CREATOR_TPM", 250_000),
    ),
    PLAYER_MODEL: ModelLimits(
        rpm=_read_positive_int("PLAYER_RPM", 15),
        rpd=_read_positive_int("PLAYER_RPD", 500),
        tpm=_read_positive_int("PLAYER_TPM", 250_000),
    ),
}


def get_model_limits(model: str) -> ModelLimits:
    """Return configured RPM, RPD, and TPM limits for a model."""
    return MODEL_RATE_LIMITS.get(
        model,
        ModelLimits(rpm=DEFAULT_RPM, rpd=DEFAULT_RPD, tpm=DEFAULT_TPM),
    )
