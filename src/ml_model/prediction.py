"""Feature engineering transformer, feature metadata, and model prediction logic."""

from __future__ import annotations

import sys
from typing import Any
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.ml_model.model_loader import load_model

SELECTED_FEATURES = [
    "raisedhands",
    "VisITedResources",
    "AnnouncementsView",
    "Discussion",
    "StudentAbsenceDays",
    "ParentAnsweringSurvey",
    "ParentschoolSatisfaction",
    "Relation",
]

CLASS_LABEL_MAP = {
    "H": "High",
    "M": "Middle",
    "L": "Low",
}

FEATURE_DEFINITIONS = {
    "raisedhands": {"type": "numeric", "min": 0, "max": 100, "label": "Raised Hands"},
    "VisITedResources": {"type": "numeric", "min": 0, "max": 100, "label": "LMS Resource Visits"},
    "AnnouncementsView": {"type": "numeric", "min": 0, "max": 100, "label": "Announcements Viewed"},
    "Discussion": {"type": "numeric", "min": 0, "max": 100, "label": "Discussion Participation"},
    "StudentAbsenceDays": {"type": "categorical", "options": ["Under-7", "Above-7"], "label": "Absence Days"},
    "ParentAnsweringSurvey": {"type": "categorical", "options": ["Yes", "No"], "label": "Parent Answered Survey"},
    "ParentschoolSatisfaction": {"type": "categorical", "options": ["Good", "Bad"], "label": "School Satisfaction"},
    "Relation": {"type": "categorical", "options": ["Father", "Mum"], "label": "Responsible Guardian"},
}


class AcademicFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature engineering transformer required by the trained model pipeline."""

    def __init__(
        self,
        include_parental_index: bool = True,
        include_aggregates: bool = False,
        include_interactions: bool = False,
    ):
        self.include_parental_index = include_parental_index
        self.include_aggregates = include_aggregates
        self.include_interactions = include_interactions

    def fit(self, X: Any, y: Any = None) -> "AcademicFeatureEngineer":
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        if isinstance(X, dict):
            df = pd.DataFrame([X])
        elif isinstance(X, pd.DataFrame):
            df = X.copy()
        else:
            df = pd.DataFrame(X, columns=SELECTED_FEATURES)

        if self.include_parental_index:
            survey = (df["ParentAnsweringSurvey"] == "Yes").astype(float)
            sat = (df["ParentschoolSatisfaction"] == "Good").astype(float)
            rel = (df["Relation"] == "Mum").astype(float)
            absence = (df["StudentAbsenceDays"] == "Under-7").astype(float)
            extra = pd.DataFrame(
                {"Parental_Involvement": survey + sat + rel + absence},
                index=df.index,
            )
            return pd.concat([df, extra], axis=1)

        return df

    def get_feature_names_out(self, input_features=None) -> list[str]:
        base = list(input_features) if input_features is not None else list(SELECTED_FEATURES)
        if self.include_parental_index:
            base.append("Parental_Involvement")
        return base


# Ensure backward compatibility for unpickling the trained pipeline
sys.modules["src.ml_model.features"] = sys.modules[__name__]


def predict_student_performance(student_data: dict[str, Any]) -> dict[str, Any]:
    """Execute real ML prediction on student behavioral data.

    Args:
        student_data: Dictionary containing the 8 student metrics.

    Returns:
        Structured prediction result dictionary.
    """
    try:
        missing = [f for f in SELECTED_FEATURES if f not in student_data]
        if missing:
            return {
                "success": False,
                "error": f"Missing required student feature(s): {missing}",
            }

        row = {
            "raisedhands": int(student_data["raisedhands"]),
            "VisITedResources": int(student_data["VisITedResources"]),
            "AnnouncementsView": int(student_data["AnnouncementsView"]),
            "Discussion": int(student_data["Discussion"]),
            "StudentAbsenceDays": str(student_data["StudentAbsenceDays"]).strip(),
            "ParentAnsweringSurvey": str(student_data["ParentAnsweringSurvey"]).strip(),
            "ParentschoolSatisfaction": str(student_data["ParentschoolSatisfaction"]).strip(),
            "Relation": str(student_data["Relation"]).strip(),
        }

        df = pd.DataFrame([row])[SELECTED_FEATURES]
        pipeline = load_model()

        pred_raw = str(pipeline.predict(df)[0])
        label = CLASS_LABEL_MAP.get(pred_raw, "Unknown")

        probabilities: dict[str, float] = {}
        confidence = 1.0
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(df)[0]
            classes = pipeline.classes_
            probabilities = {
                str(cls_name): round(float(p), 4)
                for cls_name, p in zip(classes, probs)
            }
            confidence = probabilities.get(pred_raw, float(max(probs)))

        classifier_step = pipeline.named_steps.get("classifier", pipeline)
        model_name = type(classifier_step).__name__

        return {
            "success": True,
            "predicted_class": pred_raw,
            "predicted_label": label,
            "confidence": round(float(confidence), 3),
            "probabilities": probabilities,
            "model_name": model_name,
            "message": "Prediction generated successfully.",
            "error": None,
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "predicted_class": None,
            "predicted_label": None,
            "confidence": None,
            "probabilities": None,
            "model_name": None,
            "message": f"Inference execution failed: {exc}",
        }
