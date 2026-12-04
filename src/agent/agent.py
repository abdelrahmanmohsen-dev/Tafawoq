"""Gemini LLM initialization, multi-key pool, and quota error utilities for Tafawoq."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel


# Load .env from project root
_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(_ROOT_DIR / ".env")

DEFAULT_MODEL_NAME = "gemini-3.5-flash-lite"


class GeminiUnavailableError(RuntimeError):
    """Raised when Google Gemini is unavailable or not configured."""


class GeminiQuotaExceededError(RuntimeError):
    """Raised when Google Gemini API quota or rate limit is exhausted."""

    def __init__(self, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


def get_model_name() -> str:
    """Return the configured Gemini model name, defaulting to gemini-3.5-flash-lite."""
    return os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME).strip() or DEFAULT_MODEL_NAME


def get_configured_api_keys() -> list[str]:
    """Return deduplicated, valid (>10 chars) Gemini API keys in priority order.

    Order of precedence:
    1. GOOGLE_API_KEY
    2. GOOGLE_API_KEY_FALLBACK
    3. Comma-separated GOOGLE_API_KEYS
    """
    candidates: list[str] = []

    primary = os.getenv("GOOGLE_API_KEY", "").strip()
    if primary:
        candidates.append(primary)

    fallback = os.getenv("GOOGLE_API_KEY_FALLBACK", "").strip()
    if fallback:
        candidates.append(fallback)

    multi = os.getenv("GOOGLE_API_KEYS", "").strip()
    if multi:
        for item in multi.split(","):
            cleaned = item.strip()
            if cleaned:
                candidates.append(cleaned)

    seen: set[str] = set()
    valid_keys: list[str] = []
    for key in candidates:
        if len(key) > 10 and key not in seen:
            seen.add(key)
            valid_keys.append(key)

    return valid_keys


def is_gemini_available() -> bool:
    """Check whether at least one valid Google Gemini API key is configured."""
    return bool(get_configured_api_keys())


def is_quota_error(exc: Exception) -> bool:
    """Detect whether an exception indicates Gemini API quota or rate-limit exhaustion."""
    indicators = (
        "resourceexhausted",
        "resource_exhausted",
        "429",
        "quota",
        "rate limit",
        "rate_limit",
        "too many requests",
        "exhausted",
    )

    visited: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in visited:
        visited.add(id(current))

        if isinstance(current, GeminiQuotaExceededError):
            return True

        if getattr(current, "status_code", None) == 429 or getattr(current, "code", None) == 429:
            return True

        cls_name = type(current).__name__.lower()
        msg_text = str(current).lower()
        combined = f"{cls_name} {msg_text}"
        if any(token in combined for token in indicators):
            return True

        current = current.__cause__ or current.__context__

    return False


_RETRY_PATTERNS = (
    re.compile(r"retry\s+in\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b", re.IGNORECASE),
    re.compile(r"retry_delay\s*[:=]?\s*\{\s*seconds\s*:\s*(\d+(?:\.\d+)?)\s*\}", re.IGNORECASE),
    re.compile(r"retry[-_\s]?after\s*[:=]?\s*(\d+(?:\.\d+)?)", re.IGNORECASE),
)


def extract_retry_after(exc: Exception) -> int | None:
    """Extract a retry-after delay in seconds from a quota/rate-limit exception if present."""
    visited: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in visited:
        visited.add(id(current))

        if isinstance(current, GeminiQuotaExceededError) and current.retry_after is not None:
            return current.retry_after

        text = str(current)
        for pattern in _RETRY_PATTERNS:
            match = pattern.search(text)
            if match:
                try:
                    seconds = int(round(float(match.group(1))))
                    return max(1, seconds)
                except ValueError:
                    continue

        current = current.__cause__ or current.__context__

    return None


def get_gemini_model(
    model_name: str | None = None,
    api_key: str | None = None,
) -> BaseChatModel:
    """Initialize and return Google Gemini ChatModel.

    Args:
        model_name: Optional override for the Gemini model name.
        api_key: Optional explicit API key. Defaults to the first configured key.

    Raises:
        GeminiUnavailableError: If no valid Gemini API key is configured.
    """
    if api_key is not None:
        key = api_key.strip()
    else:
        keys = get_configured_api_keys()
        key = keys[0] if keys else ""

    if not key or len(key) <= 10:
        raise GeminiUnavailableError(
            "Google Gemini API key is missing or unconfigured. "
            "Please configure GOOGLE_API_KEY in your .env file or environment."
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        target_model = (model_name or get_model_name()).strip() or DEFAULT_MODEL_NAME

        return ChatGoogleGenerativeAI(
            model=target_model,
            google_api_key=key,
            temperature=0.3,
        )

    except ImportError as exc:
        raise GeminiUnavailableError(
            "langchain-google-genai is not installed. "
            "Install it using: pip install langchain-google-genai"
        ) from exc
