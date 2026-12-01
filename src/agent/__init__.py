"""Agent module exposing Gemini model, prompts, and prediction tool."""

from src.agent.agent import (
    GeminiUnavailableError,
    get_gemini_model,
    is_gemini_available,
)
from src.agent.prompts import (
    SUGGESTED_QUESTIONS,
    SYSTEM_PROMPT,
)
from src.agent.tools import predict_student_academic_tier

__all__ = [
    "predict_student_academic_tier",
    "SYSTEM_PROMPT",
    "SUGGESTED_QUESTIONS",
    "get_gemini_model",
    "is_gemini_available",
    "GeminiUnavailableError",
]
