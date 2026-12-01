
"""Gemini LLM initialization and Agent utilities for Tafawoq."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel


# Load .env from project root
_ROOT_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(_ROOT_DIR / ".env")


class GeminiUnavailableError(RuntimeError):
    """Raised when Google Gemini is unavailable or not configured."""
    pass


def is_gemini_available() -> bool:
    """Check whether a Google Gemini API key is configured."""

    key = os.getenv("GOOGLE_API_KEY", "").strip()
    return bool(key and len(key) > 10)


def get_gemini_model(
    model_name: str | None = None,
) -> BaseChatModel:
    """Initialize and return Google Gemini ChatModel.

    Raises:
        GeminiUnavailableError: If GOOGLE_API_KEY is missing.
    """

    key = os.getenv("GOOGLE_API_KEY", "").strip()

    if not key or len(key) <= 10:
        raise GeminiUnavailableError(
            "Google Gemini API key is missing or unconfigured. "
            "Please configure GOOGLE_API_KEY in your .env file or environment."
        )

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        target_model = (
            model_name
            or os.getenv("MODEL_NAME", "gemini-3.5-flash-lite").strip()
        )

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
