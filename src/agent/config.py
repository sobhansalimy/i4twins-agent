"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "google/gemma-4-31b-it:free"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


@dataclass(frozen=True)
class Settings:
    """Immutable application settings."""

    api_key: str
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    temperature: float = 0.0
    timeout_s: float = 60.0
    max_retries: int = 4
    confidence_threshold: float = 0.5
    max_input_chars: int = 8000


def _env_number(name: str, default: float, cast: type[float] | type[int]) -> float | int:
    """Read a numeric environment variable, failing with a clear message."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return cast(default)
    try:
        return cast(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def load_settings() -> Settings:
    """Load settings from the environment (and a local .env file, if present)."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise ConfigError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key."
        )

    model = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    if not model.endswith(":free"):
        logger.warning("Model %r is not a ':free' model.", model)

    return Settings(
        api_key=api_key,
        model=model,
        base_url=os.getenv("OPENROUTER_BASE_URL", DEFAULT_BASE_URL).strip(),
        temperature=float(_env_number("LLM_TEMPERATURE", 0.0, float)),
        timeout_s=float(_env_number("LLM_TIMEOUT_S", 60.0, float)),
        max_retries=int(_env_number("LLM_MAX_RETRIES", 4, int)),
        confidence_threshold=float(_env_number("ROUTER_CONFIDENCE_THRESHOLD", 0.5, float)),
        max_input_chars=int(_env_number("MAX_INPUT_CHARS", 8000, int)),
    )
