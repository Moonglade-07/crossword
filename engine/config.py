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

# Model IDs (overridable via .env / environment)
DEFAULT_CREATOR_MODEL: str = "gemini-3.8-flash"
DEFAULT_PLAYER_MODEL: str = "gemini-3.5-flash-lite"
CREATOR_MODEL: str = os.getenv("CREATOR_MODEL", DEFAULT_CREATOR_MODEL).strip() or DEFAULT_CREATOR_MODEL
PLAYER_MODEL: str = os.getenv("PLAYER_MODEL", DEFAULT_PLAYER_MODEL).strip() or DEFAULT_PLAYER_MODEL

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
RUNS_PLAY_DIR: Path = RUNS_DIR / "play"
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


def _model_env_prefix(model: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in model.upper()).strip("_")


# Limits keyed by model ID so creator and player calls on the same model share one quota.
MODEL_RATE_LIMITS: dict[str, ModelLimits] = {
    "gemini-3.8-flash": ModelLimits(
        rpm=_read_positive_int("GEMINI_3_8_FLASH_RPM", 5),
        rpd=_read_positive_int("GEMINI_3_8_FLASH_RPD", 20),
        tpm=_read_positive_int("GEMINI_3_8_FLASH_TPM", 250_000),
    ),
    "gemini-3.5-flash-lite": ModelLimits(
        rpm=_read_positive_int("GEMINI_3_5_FLASH_LITE_RPM", 15),
        rpd=_read_positive_int("GEMINI_3_5_FLASH_LITE_RPD", 500),
        tpm=_read_positive_int("GEMINI_3_5_FLASH_LITE_TPM", 250_000),
    ),
}


def get_model_limits(model: str) -> ModelLimits:
    """Return configured RPM, RPD, and TPM limits for `model`."""
    if model in MODEL_RATE_LIMITS:
        return MODEL_RATE_LIMITS[model]
    prefix = _model_env_prefix(model)
    return ModelLimits(
        rpm=_read_positive_int(f"{prefix}_RPM", DEFAULT_RPM),
        rpd=_read_positive_int(f"{prefix}_RPD", DEFAULT_RPD),
        tpm=_read_positive_int(f"{prefix}_TPM", DEFAULT_TPM),
    )
