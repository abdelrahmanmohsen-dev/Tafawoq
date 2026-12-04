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

from src.workflow.graph import (
    AcademicAdvisorAgent,
    create_advisor_graph,
    extract_text_content,
    reset_memory,
)
from src.agent.tools import predict_student_academic_tier
from src.agent.agent import (
    DEFAULT_MODEL_NAME,
    GeminiQuotaExceededError,
    GeminiUnavailableError,
    extract_retry_after,
    is_quota_error,
)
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


@pytest.fixture(autouse=True)
def isolated_session_store(monkeypatch, tmp_path):
    """Ensure all tests use an isolated temporary JSON session store."""
    monkeypatch.setenv("SESSION_STORE_PATH", str(tmp_path / "test_sessions.json"))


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
    monkeypatch.delenv("GOOGLE_API_KEY_FALLBACK", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEYS", raising=False)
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


# --- Upgraded Memory, Context Injection & Quota Handling Tests ---


class QuotaErrorMockGemini(BaseChatModel):
    """Mock Gemini ChatModel that always raises a 429 ResourceExhausted quota error."""

    error_message: str = "429 ResourceExhausted: You exceeded your current quota. Please retry in 35s."

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise RuntimeError(self.error_message)

    @property
    def _llm_type(self) -> str:
        return "quota-error-mock-gemini"

    def bind_tools(self, tools, **kwargs):
        return self


class RecordingMockGemini(MockGemini):
    """Mock Gemini that records every message list passed to _generate for inspection."""

    seen_calls: List[List[Any]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_calls.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_langgraph_multiturn_memory_persistence(high_student):
    """Verify MemorySaver retains prior turns on the same thread_id with no duplicates and accurate tool_called."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    agent = AcademicAdvisorAgent(model=mock_model)

    first = agent.run(high_student, thread_id="t1")
    assert first["success"] is True
    assert first["thread_id"] == "t1"
    assert first["prediction"]["predicted_class"] == "H"

    followup_q = "What did you just say?"
    second = agent.chat(
        message=followup_q,
        history=[{"role": "user", "content": followup_q}],
        thread_id="t1",
    )
    assert second["success"] is True
    assert second["thread_id"] == "t1"
    assert second["tool_called"] is False
    assert second["prediction"] is None

    # Earlier turn messages (evaluation prompt + tool call + tool result + analysis) must be retained
    saved = second["messages"]
    assert any(isinstance(m, ToolMessage) for m in saved)
    human_msgs = [m for m in saved if isinstance(m, HumanMessage)]
    assert len(human_msgs) == 2
    assert sum(1 for m in human_msgs if m.content == followup_q) == 1


def test_langgraph_thread_isolation(high_student):
    """Verify a separate thread_id starts with clean memory and does not leak messages from another thread."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    agent = AcademicAdvisorAgent(model=mock_model)

    agent.run(high_student, thread_id="t1")
    isolated = agent.chat("Hello on a brand new thread!", thread_id="t2")

    assert isolated["success"] is True
    assert isolated["thread_id"] == "t2"
    assert isolated["tool_called"] is False
    assert not any(isinstance(m, ToolMessage) for m in isolated["messages"])
    human_msgs = [m for m in isolated["messages"] if isinstance(m, HumanMessage)]
    assert len(human_msgs) == 1
    assert human_msgs[0].content == "Hello on a brand new thread!"


def test_chat_deduplication_and_student_context_injection(high_student):
    """Verify student_data context is injected on fresh threads without duplicating the user message."""
    reset_memory()
    recorder = RecordingMockGemini(use_blocks=True, seen_calls=[])
    agent = AcademicAdvisorAgent(model=recorder)

    question = "What are my strongest academic indicators?"
    res = agent.chat(
        message=question,
        history=[
            {"role": "ai", "content": "Welcome!"},
            {"role": "user", "content": question},
        ],
        student_data=high_student,
        prediction_context={
            "predicted_label": "High",
            "confidence": 0.822,
            "previous_advice": "You are performing strongly.",
        },
        thread_id="fresh-ctx-thread",
    )

    assert res["success"] is True
    assert res["tool_called"] is False

    # Inspect the messages received by the model
    assert len(recorder.seen_calls) == 1
    human_msgs = [m for m in recorder.seen_calls[0] if isinstance(m, HumanMessage)]
    assert len(human_msgs) == 1
    injected = human_msgs[0].content
    assert "85/100" in injected
    assert "90/100" in injected
    assert "Under-7" in injected
    assert "High (82.2% confidence)" in injected
    assert "You are performing strongly." in injected
    assert question in injected


def test_api_memory_endpoints_and_unified_model_health(client, monkeypatch, high_student):
    """Verify API thread_id persistence, GET /api/memory/{thread_id}, and unified /api/health model name."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    # Default model name in /api/health
    monkeypatch.delenv("MODEL_NAME", raising=False)
    health_default = client.get("/api/health").json()
    assert DEFAULT_MODEL_NAME in health_default["agent_framework"]
    assert "gemini-3.5-flash-lite" in health_default["agent_framework"]
    assert "configured_api_keys_count" in health_default

    # Overridden MODEL_NAME in /api/health
    monkeypatch.setenv("MODEL_NAME", "gemini-2.5-pro")
    health_override = client.get("/api/health").json()
    assert "gemini-2.5-pro" in health_override["agent_framework"]

    # Run workflow + follow-up on the same thread_id
    tid = "api-mem-thread-1"
    run_res = client.post("/api/workflow/run", json={**high_student, "thread_id": tid})
    assert run_res.status_code == 200
    run_data = run_res.json()
    assert run_data["success"] is True
    assert run_data["thread_id"] == tid

    followup_res = client.post(
        "/api/advisor/followup",
        json={
            "student_data": high_student,
            "predicted_label": "High",
            "confidence": 0.822,
            "previous_advice": run_data["advice"],
            "question": "Which metric helped me most?",
            "history": [],
            "thread_id": tid,
        },
    )
    assert followup_res.status_code == 200
    f_data = followup_res.json()
    assert f_data["success"] is True
    assert f_data["thread_id"] == tid
    assert f_data["tool_called"] is False

    # Inspect saved memory via GET /api/memory/{thread_id}
    mem_res = client.get(f"/api/memory/{tid}")
    assert mem_res.status_code == 200
    mem_data = mem_res.json()
    assert mem_data["thread_id"] == tid
    assert mem_data["message_count"] >= 5
    roles = [m["role"] for m in mem_data["messages"]]
    assert "user" in roles
    assert "tool" in roles
    assert "assistant" in roles


def test_quota_error_detection_and_retry_extraction():
    """Verify is_quota_error() and extract_retry_after() accurately classify 429/ResourceExhausted errors."""
    err_429 = RuntimeError("429 ResourceExhausted: You exceeded your current quota. Please retry in 35s.")
    assert is_quota_error(err_429) is True
    assert extract_retry_after(err_429) == 35

    err_proto = RuntimeError("Too Many Requests; retry_delay { seconds: 45 }")
    assert is_quota_error(err_proto) is True
    assert extract_retry_after(err_proto) == 45

    err_header = RuntimeError("Rate limit reached. Retry-After: 60")
    assert is_quota_error(err_header) is True
    assert extract_retry_after(err_header) == 60

    err_other = ValueError("Invalid input parameter")
    assert is_quota_error(err_other) is False
    assert extract_retry_after(err_other) is None


def test_agent_raises_quota_exceeded_error_with_retry_after(high_student):
    """Verify AcademicAdvisorAgent raises GeminiQuotaExceededError with retry_after=35 on 429."""
    reset_memory()
    agent = AcademicAdvisorAgent(model=QuotaErrorMockGemini())

    with pytest.raises(GeminiQuotaExceededError) as exc_info:
        agent.run(high_student, thread_id="quota-t1")

    assert exc_info.value.retry_after == 35
    assert "GOOGLE_API_KEY_FALLBACK" in str(exc_info.value)


def test_agent_automatic_backup_key_rotation(monkeypatch, high_student):
    """Verify automatic rotation to GOOGLE_API_KEY_FALLBACK when primary key hits 429 quota."""
    reset_memory()
    primary_key = "primary_key_1234567890"
    backup_key = "backup_key_0987654321"
    monkeypatch.setenv("GOOGLE_API_KEY", primary_key)
    monkeypatch.setenv("GOOGLE_API_KEY_FALLBACK", backup_key)
    monkeypatch.delenv("GOOGLE_API_KEYS", raising=False)

    requested_keys: list[str | None] = []

    def fake_get_gemini_model(model_name=None, api_key=None):
        requested_keys.append(api_key)
        if api_key == primary_key:
            return QuotaErrorMockGemini()
        return MockGemini(use_blocks=True)

    monkeypatch.setattr("src.workflow.graph.get_gemini_model", fake_get_gemini_model)

    agent = AcademicAdvisorAgent()
    result = agent.run(high_student, thread_id="rotation-thread")

    assert result["success"] is True
    assert result["prediction"]["predicted_class"] == "H"
    assert "Overall Performance Assessment" in result["advice"]
    assert requested_keys == [primary_key, backup_key]


def test_api_workflow_run_quota_exceeded_returns_local_prediction(client, monkeypatch, high_student):
    """Verify /api/workflow/run returns QUOTA_EXCEEDED, advice=None, and valid local ML prediction."""
    reset_memory()
    monkeypatch.setattr(
        "src.app.AcademicAdvisorAgent",
        lambda: AcademicAdvisorAgent(model=QuotaErrorMockGemini()),
    )

    res = client.post("/api/workflow/run", json=high_student)
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is False
    assert data["error_code"] == "QUOTA_EXCEEDED"
    assert data["retry_after"] == 35
    assert data["advice"] is None
    assert "quota" in data["error"].lower()
    assert data["prediction"] is not None
    assert data["prediction"]["predicted_class"] == "H"


def test_api_followup_and_chat_quota_exceeded(client, monkeypatch, high_student):
    """Verify /api/advisor/followup and /api/chat return clean QUOTA_EXCEEDED payloads."""
    reset_memory()
    monkeypatch.setattr(
        "src.app.AcademicAdvisorAgent",
        lambda: AcademicAdvisorAgent(model=QuotaErrorMockGemini()),
    )

    f_res = client.post(
        "/api/advisor/followup",
        json={
            "student_data": high_student,
            "question": "How can I improve my discussion score?",
        },
    )
    assert f_res.status_code == 200
    f_data = f_res.json()
    assert f_data["success"] is False
    assert f_data["error_code"] == "QUOTA_EXCEEDED"
    assert f_data["retry_after"] == 35
    assert "quota" in f_data["error"].lower()

    c_res = client.post("/api/chat", json={"message": "Hello advisor!"})
    assert c_res.status_code == 200
    c_data = c_res.json()
    assert c_data["success"] is False
    assert c_data["error_code"] == "QUOTA_EXCEEDED"
    assert c_data["retry_after"] == 35
    assert "quota" in c_data["error"].lower()


# --- Persistent Chat History Session Store & Sidebar Tests ---


def test_sessions_persist_and_list_newest_first(client, monkeypatch, high_student, low_student):
    """Verify workflow + followup turns persist and appear newest-first in GET /api/sessions."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    # First session (older)
    res1 = client.post("/api/workflow/run", json={**high_student, "thread_id": "sess-1"})
    assert res1.status_code == 200 and res1.json()["success"] is True

    # Follow-up on first session
    f1 = client.post(
        "/api/advisor/followup",
        json={
            "student_data": high_student,
            "question": "What should I focus on next?",
            "thread_id": "sess-1",
        },
    )
    assert f1.status_code == 200 and f1.json()["success"] is True

    # Second session (newer)
    res2 = client.post(
        "/api/chat",
        json={"message": "Give me quick exam study tips", "thread_id": "sess-2"},
    )
    assert res2.status_code == 200 and res2.json()["success"] is True

    list_res = client.get("/api/sessions")
    assert list_res.status_code == 200
    sessions = list_res.json()["sessions"]
    assert len(sessions) == 2
    assert sessions[0]["thread_id"] == "sess-2"
    assert sessions[0]["title"] == "Give me quick exam study tips"
    assert sessions[0]["message_count"] == 2

    assert sessions[1]["thread_id"] == "sess-1"
    assert "High" in sessions[1]["title"]
    assert sessions[1]["predicted_class"] == "H"
    assert sessions[1]["predicted_label"] == "High"
    assert sessions[1]["message_count"] == 3  # 1 evaluation advice + 1 user followup + 1 ai followup


def test_session_detail_and_404(client, monkeypatch, high_student):
    """Verify GET /api/sessions/{thread_id} returns full session data and 404 for unknown IDs."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    client.post("/api/workflow/run", json={**high_student, "thread_id": "sess-detail"})

    detail_res = client.get("/api/sessions/sess-detail")
    assert detail_res.status_code == 200
    detail = detail_res.json()
    assert detail["thread_id"] == "sess-detail"
    assert detail["student_data"]["raisedhands"] == 85
    assert detail["prediction"]["predicted_class"] == "H"
    assert len(detail["messages"]) == 1
    assert detail["messages"][0]["role"] == "ai"

    missing_res = client.get("/api/sessions/non-existent-thread")
    assert missing_res.status_code == 404


def test_session_delete_and_404(client, monkeypatch, high_student):
    """Verify DELETE /api/sessions/{thread_id} removes the session and returns 404 thereafter."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    client.post("/api/workflow/run", json={**high_student, "thread_id": "sess-del"})

    del_res = client.delete("/api/sessions/sess-del")
    assert del_res.status_code == 200
    assert del_res.json() == {"deleted": True, "thread_id": "sess-del"}

    assert client.get("/api/sessions/sess-del").status_code == 404
    assert client.delete("/api/sessions/sess-del").status_code == 404


def test_session_rehydration_after_memory_reset(client, monkeypatch, high_student):
    """Verify clearing in-memory LangGraph state still allows seamless resume from persistent store."""
    reset_memory()
    mock_model = MockGemini(use_blocks=True)
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=mock_model))

    # Run initial evaluation and persist to JSON session store
    run_res = client.post("/api/workflow/run", json={**high_student, "thread_id": "sess-resume"})
    assert run_res.status_code == 200 and run_res.json()["success"] is True

    # Simulate a server restart by wiping LangGraph in-memory MemorySaver
    reset_memory()

    # Now use a recording mock to verify prior saved messages & student context are re-hydrated
    recorder = RecordingMockGemini(use_blocks=True, seen_calls=[])
    monkeypatch.setattr("src.app.AcademicAdvisorAgent", lambda: AcademicAdvisorAgent(model=recorder))

    followup_res = client.post(
        "/api/advisor/followup",
        json={
            "question": "Can you summarize my main strength?",
            "history": [],
            "thread_id": "sess-resume",
        },
    )
    assert followup_res.status_code == 200
    data = followup_res.json()
    assert data["success"] is True
    assert data["thread_id"] == "sess-resume"
    assert data["tool_called"] is False

    # Verify the model received both the prior AI evaluation message and the re-hydrated student profile
    assert len(recorder.seen_calls) == 1
    sent_messages = recorder.seen_calls[0]
    ai_history_msgs = [m for m in sent_messages if isinstance(m, AIMessage)]
    assert len(ai_history_msgs) >= 1
    assert "Overall Performance Assessment" in str(ai_history_msgs[0].content)

    human_msgs = [m for m in sent_messages if isinstance(m, HumanMessage)]
    assert len(human_msgs) == 1
    assert "85/100" in human_msgs[0].content
    assert "Can you summarize my main strength?" in human_msgs[0].content


def test_gui_contains_chat_history_panel(client):
    """Verify GET / HTML includes the Chat History Sidebar elements."""
    res = client.get("/")
    assert res.status_code == 200
    html = res.text
    assert "historySidebar" in html
    assert "historyList" in html
    assert "btnToggleHistory" in html
    assert "btnSidebarNewChat" in html
    assert "Chat History" in html
