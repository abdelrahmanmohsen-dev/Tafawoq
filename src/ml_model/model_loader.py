"""Model loader and in-memory caching for Tafawoq."""

from pathlib import Path
from typing import Any
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "models" / "student_performance_model.joblib"
FALLBACK_PATH = BASE_DIR / "model" / "model.pkl"

_cached_model: Any = None


def load_model(path: Path | str | None = None) -> Any:
    """Load and cache the trained scikit-learn Pipeline artifact."""
    global _cached_model

    if path is not None:
        target_path = Path(path)
    elif MODEL_PATH.exists():
        target_path = MODEL_PATH
    else:
        target_path = FALLBACK_PATH

    if not target_path.exists():
        raise FileNotFoundError(f"Model file not found at {target_path}")

    if _cached_model is None or path is not None:
        _cached_model = joblib.load(target_path)

    return _cached_model


def get_model() -> Any:
    """Retrieve the cached model instance."""
    return load_model()
