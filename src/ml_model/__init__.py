"""ML Model module exposing model loading and prediction."""

from src.ml_model.model_loader import get_model, load_model
from src.ml_model.prediction import (
    FEATURE_DEFINITIONS,
    SELECTED_FEATURES,
    predict_student_performance,
)

__all__ = [
    "load_model",
    "get_model",
    "predict_student_performance",
    "SELECTED_FEATURES",
    "FEATURE_DEFINITIONS",
]
