"""Consolidated test suite for Tafawoq AI Academic Advisor."""

from pathlib import Path
import sys
import json
from typing import Any, List

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.outputs import ChatGeneration, ChatResult

from src.workflow.graph import AcademicAdvisorAgent, create_advisor_graph, extract_text_content
from src.agent.tools import predict_student_academic_tier
from src.agent.agent import GeminiUnavailableError
from src.agent.prompts import SUGGESTED_QUESTIONS
from src.app import app, SAMPLE_STUDENTS
from src.ml_model import load_model, predict_student_performance


class MockGemini(BaseChatModel):
    """Mock Gemini ChatModel simulating Gemini's tool-calling, conversational reasoning, and block content."""

    model_name: str = "mock-gemini-2.0-flash"
    use_blocks: bool = True

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last_msg = messages[-1]
        # If last message was a ToolMessage, Gemini analyzes the prediction
        if isinstance(last_msg, ToolMessage):
            tool_res = json.loads(last_msg.content)
            lbl = tool_res.get("predicted_label", "High")
            conf = tool_res.get("confidence", 0.82)
            content_str = (
                f"### 1. Overall Performance Assessment\n"
                f"You have been classified into the {lbl} tier with {conf*100:.1f}% confidence.\n\n"
                f"### 2. Academic Strengths\n"
                f"- Strong attendance record (Under 7 days).\n"
                f"- High LMS resource access (90/100).\n\n"
                f"### 3. Areas for Improvement (Weaknesses)\n"
                f"- Increase classroom discussions.\n\n"
                f"### 4. Detailed Feature Analysis\n"
                f"- **Participation:** 85/100 questions raised.\n\n"
                f"### 5. Academic Insights\nHigh engagement consistency.\n\n"
                f"### 6. Practical Recommendations\n1. Maintain attendance.\n2. Review slides.\n\n"
                f"### 7. Step-by-Step Improvement Plan\n1. Phase 1: Daily preview.\n2. Phase 2: Office hours."
            )
            # Simulate Gemini returning content blocks instead of plain string
            if self.use_blocks:
                content = [{"type": "text", "text": content_str, "extras": {"signature": "simulated_sig"}}]
            else:
                content = content_str
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

        # If user asks to evaluate/predict, Gemini decides to call the tool
        text = str(last_msg.content).lower()
        if "evaluate" in text or "predict" in text:
            tool_call = {
                "name": "predict_student_academic_tier",
                "args": {
                    "raisedhands": 85,
                    "VisITedResources": 90,
                    "AnnouncementsView": 75,
                    "Discussion": 80,
                    "StudentAbsenceDays": "Under-7",
                    "ParentAnsweringSurvey": "Yes",
                    "ParentschoolSatisfaction": "Good",
                    "Relation": "Mum",
                },
                "id": "call_mock_1",
                "type": "tool_call",
            }
            ai_msg = AIMessage(content="", tool_calls=[tool_call])
            return ChatResult(generations=[ChatGeneration(message=ai_msg)])

        # Otherwise, Gemini answers conversationally WITHOUT calling the tool (using blocks)
        reply_str = f"Hello! I am your Gemini AI academic advisor. Responding to: {last_msg.content}"
        if self.use_blocks:
            content = [{"type": "text", "text": reply_str, "extras": {"signature": "simulated_sig"}}]
        else:
            content = reply_str
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    @property
    def _llm_type(self) -> str:
        return "mock-gemini"

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def high_student():
    return SAMPLE_STUDENTS["high"]


@pytest.fixture
def low_student():
    return SAMPLE_STUDENTS["low"]


def test_model_loading():
    """Verify that the model artifact loads successfully."""
    model = load_model()
    assert model is not None
    assert hasattr(model, "predict")


def test_core_ml_prediction(high_student, low_student):
    """Verify standalone ML prediction."""
    res_high = predict_student_performance(high_student)
    assert res_high["success"] is True
    assert res_high["predicted_class"] == "H"
    assert res_high["confidence"] > 0.6

    res_low = predict_student_performance(low_student)
    assert res_low["success"] is True
    assert res_low["predicted_class"] == "L"


def test_langchain_tool(high_student):
    """Verify LangChain prediction tool invocation."""
    res = predict_student_academic_tier.invoke(high_student)
    assert res["success"] is True
    assert res["predicted_class"] == "H"
    assert "probabilities" in res


def test_extract_text_content():
    """Verify extract_text_content handles all LLM response formats."""
    # Normal string
    assert extract_text_content("Hello world") == "Hello world"
    # List of blocks with extras and type
    blocks = [{"type": "text", "text": "Extracted from list block", "extras": {"signature": "abc"}}]
    assert extract_text_content(blocks) == "Extracted from list block"
    # Stringified Python list of blocks
    str_blocks = str(blocks)
    assert extract_text_content(str_blocks) == "Extracted from list block"
    # Single dict
    single_dict = {"type": "text", "text": "Extracted from single dict"}
    assert extract_text_content(single_dict) == "Extracted from single dict"
    # Multiple blocks
    multi = [{"type": "text", "text": "Part 1"}, {"type": "text", "text": "Part 2"}]
    assert extract_text_content(multi) == "Part 1\nPart 2"


def test_gemini_unavailable_error(monkeypatch):
    """Verify clear error is raised when Gemini API key is missing (no silent fallback)."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(GeminiUnavailableError):
        AcademicAdvisorAgent(model=None)


def test_gemini_agent_tool_calling_and_analysis_with_blocks(high_student):
    """Verify Gemini controls tool selection and extracts clean text even when Gemini returns content blocks."""
    mock_model = MockGemini(use_blocks=True)
    agent = AcademicAdvisorAgent(model=mock_model)
    output = agent.run(high_student)

    assert output["success"] is True
    assert output["error"] is None
    assert output["prediction"] is not None
    assert output["prediction"]["predicted_class"] == "H"
    advice = output["advice"]
    assert advice is not None
    # Crucial: advice must be pure text, NOT raw python object representation
    assert not advice.startswith("[{")
    assert "extras" not in advice
    assert "### 1. Overall Performance Assessment" in advice
    assert "Academic Strengths" in advice
    assert "Step-by-Step Improvement Plan" in advice


def test_gemini_conversational_bypass_with_blocks():
    """Verify conversational responses extract clean text from blocks."""
    mock_model = MockGemini(use_blocks=True)
    agent = AcademicAdvisorAgent(model=mock_model)
    output = agent.chat(message="Hello, can you help me?")

    assert output["success"] is True
    assert output["tool_called"] is False
    assert output["prediction"] is None
    reply = output["reply"]
    # Crucial: reply must be pure text, NOT raw python list
    assert not reply.startswith("[{")
    assert "extras" not in reply
    assert "Gemini AI academic advisor" in reply


def test_serve_gui(client):
    """Verify root GET / serves the consolidated minimal HTML page."""
    res = client.get("/")
    assert res.status_code == 200
    assert "Tafawoq" in res.text
    assert "Run ML Prediction" in res.text
    assert "suggestedSection" in res.text


def test_api_health(client):
    """Verify system health endpoint."""
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["model_loaded"] is True
    assert "gemini_available" in res.json()


def test_api_suggested_questions(client):
    """Verify GET /api/suggested-questions returns the full collection."""
    res = client.get("/api/suggested-questions")
    assert res.status_code == 200
    data = res.json()
    assert "questions" in data
    assert len(data["questions"]) == 10
    assert "Why did I receive this performance prediction?" in data["questions"]
    assert "Can you create a study improvement plan for me?" in data["questions"]


def test_api_workflow_run_with_gemini_blocks(client, monkeypatch, high_student):
    """Verify POST /api/workflow/run returns clean text when Gemini returns blocks."""
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    res = client.post("/api/workflow/run", json=high_student)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["prediction"]["predicted_class"] == "H"
    advice = data["advice"]
    assert not advice.startswith("[{")
    assert "extras" not in advice
    assert "Overall Performance Assessment" in advice
    assert len(data["trace"]) >= 4


def test_api_advisor_followup_with_gemini_blocks(client, monkeypatch, high_student):
    """Verify POST /api/advisor/followup returns clean text when Gemini returns blocks."""
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    req = {
        "student_data": high_student,
        "predicted_label": "High",
        "confidence": 0.822,
        "previous_advice": "Overall Performance: High tier.",
        "question": "What are my strongest academic indicators?",
    }
    res = client.post("/api/advisor/followup", json=req)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["tool_called"] is False
    answer = data["answer"]
    assert not answer.startswith("[{")
    assert "extras" not in answer
    assert "Gemini AI academic advisor" in answer


def test_api_chat_endpoint_with_blocks(client, monkeypatch):
    """Verify POST /api/chat returns clean text when Gemini returns blocks."""
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    res = client.post("/api/chat", json={"message": "What is machine learning?", "history": []})
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["tool_called"] is False
    reply = data["reply"]
    assert not reply.startswith("[{")
    assert "extras" not in reply
    assert "Gemini AI academic advisor" in reply
