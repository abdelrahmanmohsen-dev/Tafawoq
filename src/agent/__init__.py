"""Agent module exposing Gemini model, prompts, quota utilities, and prediction tool."""

from src.agent.agent import (
    DEFAULT_MODEL_NAME,
    GeminiQuotaExceededError,
    GeminiUnavailableError,
    extract_retry_after,
    get_configured_api_keys,
    get_gemini_model,
    get_model_name,
    is_gemini_available,
    is_quota_error,
)
from src.agent.prompts import (
    SUGGESTED_QUESTIONS,
    SYSTEM_PROMPT,
)
from src.agent.tools import predict_student_academic_tier

__all__ = [
    "DEFAULT_MODEL_NAME",
    "predict_student_academic_tier",
    "SYSTEM_PROMPT",
    "SUGGESTED_QUESTIONS",
    "get_model_name",
    "get_configured_api_keys",
    "get_gemini_model",
    "is_gemini_available",
    "is_quota_error",
    "extract_retry_after",
    "GeminiUnavailableError",
    "GeminiQuotaExceededError",
]
