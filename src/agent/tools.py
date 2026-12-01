"""LangChain Prediction Tool for Tafawoq."""

from typing import Any
from langchain_core.tools import tool

from src.ml_model.prediction import predict_student_performance


@tool
def predict_student_academic_tier(
    raisedhands: int,
    VisITedResources: int,
    AnnouncementsView: int,
    Discussion: int,
    StudentAbsenceDays: str,
    ParentAnsweringSurvey: str,
    ParentschoolSatisfaction: str,
    Relation: str = "Father",
) -> dict[str, Any]:
    """Predict student academic performance ('Low', 'Middle', 'High') and probabilities using the trained ML model.

    Args:
        raisedhands: Times the student raised hand in class (0 to 100).
        VisITedResources: Times the student checked LMS course resources (0 to 100).
        AnnouncementsView: Times the student viewed course announcements (0 to 100).
        Discussion: Times the student participated in discussions (0 to 100).
        StudentAbsenceDays: Absence record ('Under-7' or 'Above-7').
        ParentAnsweringSurvey: Whether parent answered school survey ('Yes' or 'No').
        ParentschoolSatisfaction: School satisfaction level ('Good' or 'Bad').
        Relation: Parent responsible for student ('Father' or 'Mum').

    Returns:
        Structured prediction result dictionary with predicted_class, predicted_label,
        confidence, and probabilities.
    """
    payload = {
        "raisedhands": raisedhands,
        "VisITedResources": VisITedResources,
        "AnnouncementsView": AnnouncementsView,
        "Discussion": Discussion,
        "StudentAbsenceDays": StudentAbsenceDays,
        "ParentAnsweringSurvey": ParentAnsweringSurvey,
        "ParentschoolSatisfaction": ParentschoolSatisfaction,
        "Relation": Relation,
    }
    return predict_student_performance(payload)
