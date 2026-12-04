"""FastAPI application connecting GUI to Gemini ReAct Agent and ML Tool."""

import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, AsyncGenerator, Literal
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

from src.agent.agent import (
    GeminiQuotaExceededError,
    GeminiUnavailableError,
    get_configured_api_keys,
    get_model_name,
    is_gemini_available,
)
from src.agent.prompts import SUGGESTED_QUESTIONS, SYSTEM_PROMPT
from src.ml_model.model_loader import get_model
from src.ml_model.prediction import (
    FEATURE_DEFINITIONS,
    SELECTED_FEATURES,
    predict_student_performance,
)
from src.workflow.graph import (
    AcademicAdvisorAgent,
    extract_text_content,
    get_thread_messages,
)
from src.workflow.session_store import (
    delete_session,
    get_session,
    list_sessions,
    save_session_turn,
)

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
GUI_FILE = BASE_DIR / "src" / "gui" / "index.html"

SAMPLE_STUDENTS = {
    "high": {
        "raisedhands": 85,
        "VisITedResources": 90,
        "AnnouncementsView": 75,
        "Discussion": 80,
        "StudentAbsenceDays": "Under-7",
        "ParentAnsweringSurvey": "Yes",
        "ParentschoolSatisfaction": "Good",
        "Relation": "Mum",
    },
    "middle": {
        "raisedhands": 45,
        "VisITedResources": 50,
        "AnnouncementsView": 35,
        "Discussion": 40,
        "StudentAbsenceDays": "Under-7",
        "ParentAnsweringSurvey": "Yes",
        "ParentschoolSatisfaction": "Bad",
        "Relation": "Father",
    },
    "low": {
        "raisedhands": 10,
        "VisITedResources": 15,
        "AnnouncementsView": 5,
        "Discussion": 12,
        "StudentAbsenceDays": "Above-7",
        "ParentAnsweringSurvey": "No",
        "ParentschoolSatisfaction": "Bad",
        "Relation": "Father",
    },
}


# --- Pydantic Schemas ---
class StudentInput(BaseModel):
    raisedhands: int = Field(..., ge=0, le=100)
    VisITedResources: int = Field(..., ge=0, le=100)
    AnnouncementsView: int = Field(..., ge=0, le=100)
    Discussion: int = Field(..., ge=0, le=100)
    StudentAbsenceDays: Literal["Under-7", "Above-7"]
    ParentAnsweringSurvey: Literal["Yes", "No"]
    ParentschoolSatisfaction: Literal["Good", "Bad"]
    Relation: Literal["Father", "Mum"] = "Father"
    thread_id: str | None = None


class FollowUpRequest(BaseModel):
    student_data: StudentInput | None = None
    predicted_label: str = "Middle"
    confidence: float = 0.75
    previous_advice: str = ""
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, str]] = []
    thread_id: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, str]] = []
    thread_id: str | None = None


# --- FastAPI App ---
app = FastAPI(
    title="Tafawoq AI Academic Performance Advisor",
    description="Agentic AI system powered by Google Gemini (Brain) with ML Performance Prediction Tool",
    version="3.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _message_role(msg: Any) -> str:
    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    if isinstance(msg, ToolMessage):
        return "tool"
    if isinstance(msg, SystemMessage):
        return "system"
    return type(msg).__name__.lower()


@app.get("/", include_in_schema=False)
def serve_gui() -> FileResponse:
    """Serve the conversational web interface."""
    return FileResponse(str(GUI_FILE))


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    """Verify ML model and Gemini Agent health."""
    try:
        model = get_model()
        model_loaded = model is not None
        classifier_step = model.named_steps.get("classifier", model)
        model_type = type(classifier_step).__name__
    except Exception as exc:
        model_loaded = False
        model_type = f"Error: {exc}"

    configured_keys = get_configured_api_keys()
    llm_ready = bool(configured_keys)

    return {
        "status": "healthy" if (model_loaded and llm_ready) else "degraded",
        "model_loaded": model_loaded,
        "model_type": model_type,
        "gemini_available": llm_ready,
        "configured_api_keys_count": len(configured_keys),
        "agent_framework": f"LangGraph ReAct ({get_model_name()})",
        "features_accepted": SELECTED_FEATURES,
    }


@app.get("/api/features")
def get_features() -> dict[str, Any]:
    """Retrieve accepted student input features and definitions."""
    return {
        "features": FEATURE_DEFINITIONS,
        "selected_order": SELECTED_FEATURES,
    }


@app.get("/api/samples")
def get_samples() -> dict[str, Any]:
    """Retrieve preset demonstration student profiles."""
    return SAMPLE_STUDENTS


@app.get("/api/suggested-questions")
def get_suggested_questions() -> dict[str, list[str]]:
    """Retrieve recommended academic guidance questions for the chatbot."""
    return {"questions": SUGGESTED_QUESTIONS}


@app.get("/api/memory/{thread_id}")
def get_memory_thread(thread_id: str) -> dict[str, Any]:
    """Inspect saved LangGraph conversation memory for a specific thread_id."""
    saved_messages = get_thread_messages(thread_id)
    summary = [
        {
            "role": _message_role(msg),
            "content": extract_text_content(getattr(msg, "content", "")),
        }
        for msg in saved_messages
    ]
    return {
        "thread_id": thread_id,
        "message_count": len(summary),
        "messages": summary,
    }


@app.get("/api/sessions")
def get_sessions_list() -> dict[str, Any]:
    """List all persisted chat sessions sorted by most recently updated."""
    return {"sessions": list_sessions()}


@app.get("/api/sessions/{thread_id}")
def get_session_detail(thread_id: str) -> dict[str, Any]:
    """Retrieve a full persisted chat session by thread_id."""
    session = get_session(thread_id)
    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{thread_id}' not found.")
    return session


@app.delete("/api/sessions/{thread_id}")
def remove_session(thread_id: str) -> dict[str, Any]:
    """Delete a persisted chat session by thread_id."""
    deleted = delete_session(thread_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Session '{thread_id}' not found.")
    return {"deleted": True, "thread_id": thread_id}


@app.post("/api/workflow/run")
def run_workflow(input_data: StudentInput) -> dict[str, Any]:
    """Execute Gemini ReAct Agent workflow to predict and analyze student performance."""
    active_thread_id = input_data.thread_id or str(uuid.uuid4())
    payload = input_data.model_dump(exclude={"thread_id"})
    traces = [
        {
            "stage_id": 1,
            "stage_name": "Student Profile Submitted",
            "node_name": "entry",
            "status": "completed",
            "timestamp": _iso_now(),
        },
        {
            "stage_id": 2,
            "stage_name": "Gemini ReAct Agent Invoked",
            "node_name": "__start__",
            "status": "completed",
            "timestamp": _iso_now(),
        },
    ]

    try:
        agent = AcademicAdvisorAgent()
        result = agent.run(payload, thread_id=active_thread_id)

        pred = result.get("prediction")
        if pred:
            traces.append({
                "stage_id": 3,
                "stage_name": "Gemini Decided: Invoke ML Prediction Tool",
                "node_name": "tools:predict_student_academic_tier",
                "status": "completed",
                "timestamp": _iso_now(),
                "details": pred,
            })
            traces.append({
                "stage_id": 4,
                "stage_name": "Gemini Generated Performance Analysis",
                "node_name": "agent:dynamic_gemini_analysis",
                "status": "completed",
                "timestamp": _iso_now(),
            })

        advice_text = extract_text_content(result.get("advice"))
        resolved_thread_id = result.get("thread_id", active_thread_id)
        title_hint = (
            f"{pred['predicted_label']} Tier Evaluation"
            if isinstance(pred, dict) and pred.get("predicted_label")
            else "Student Profile Evaluation"
        )
        save_session_turn(
            thread_id=resolved_thread_id,
            user_message=None,
            ai_message=advice_text,
            student_data=payload,
            prediction=pred if isinstance(pred, dict) else None,
            title_hint=title_hint,
        )

        return {
            "success": True,
            "thread_id": resolved_thread_id,
            "prediction": pred,
            "advice": advice_text,
            "error": None,
            "trace": traces,
            "messages": [
                {"role": type(m).__name__, "content": extract_text_content(getattr(m, "content", ""))}
                for m in result.get("messages", [])
            ],
        }

    except GeminiQuotaExceededError as exc:
        local_pred = predict_student_performance(payload)
        valid_pred = local_pred if local_pred.get("success") else None
        if valid_pred:
            traces.append({
                "stage_id": 3,
                "stage_name": "Local ML Prediction Executed (Gemini Quota Exhausted)",
                "node_name": "tools:predict_student_academic_tier",
                "status": "completed",
                "timestamp": _iso_now(),
                "details": valid_pred,
            })
        return {
            "success": False,
            "thread_id": active_thread_id,
            "prediction": valid_pred,
            "advice": None,
            "error_code": "QUOTA_EXCEEDED",
            "retry_after": exc.retry_after,
            "error": str(exc),
            "trace": traces,
            "messages": [],
        }

    except GeminiUnavailableError as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "prediction": None,
            "advice": None,
            "error_code": "GEMINI_UNAVAILABLE",
            "error": str(exc),
            "trace": traces,
            "messages": [],
        }
    except Exception as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "prediction": None,
            "advice": None,
            "error": f"Agent execution error: {exc}",
            "trace": traces,
            "messages": [],
        }


@app.post("/api/workflow/stream")
async def stream_workflow(input_data: StudentInput):
    """Server-Sent Events streaming execution of the Gemini ReAct workflow."""
    active_thread_id = input_data.thread_id or str(uuid.uuid4())
    payload = input_data.model_dump(exclude={"thread_id"})

    async def event_generator() -> AsyncGenerator[str, None]:
        yield f"data: {json.dumps({'stage_id': 1, 'stage_name': 'Student Profile Submitted', 'status': 'completed', 'thread_id': active_thread_id, 'timestamp': _iso_now()})}\n\n"
        await asyncio.sleep(0.05)

        tool_pred_emitted = False
        streamed_pred: dict[str, Any] | None = None
        streamed_advice = ""

        try:
            agent = AcademicAdvisorAgent()
            student_prompt = (
                f"Please evaluate my academic performance based on my student engagement profile:\n"
                f"- Classroom Participation (raised hands): {payload.get('raisedhands')}/100\n"
                f"- LMS Course Resources Visited: {payload.get('VisITedResources')}/100\n"
                f"- Course Announcements Viewed: {payload.get('AnnouncementsView')}/100\n"
                f"- Discussion Forum Posts: {payload.get('Discussion')}/100\n"
                f"- Absence Record: {payload.get('StudentAbsenceDays')}\n"
                f"- Parent Completed Survey: {payload.get('ParentAnsweringSurvey')}\n"
                f"- School Satisfaction: {payload.get('ParentschoolSatisfaction')}\n"
                f"- Responsible Guardian: {payload.get('Relation', 'Father')}\n\n"
                f"Please invoke the prediction tool and provide your detailed academic performance analysis."
            )

            yield f"data: {json.dumps({'stage_id': 2, 'stage_name': 'Gemini Reasoning & Tool Selection', 'status': 'completed', 'thread_id': active_thread_id, 'timestamp': _iso_now()})}\n\n"

            for step in agent.stream_with_rotation(
                [HumanMessage(content=student_prompt)],
                thread_id=active_thread_id,
            ):
                for node_name, node_output in step.items():
                    if node_name == "agent":
                        msgs = node_output.get("messages", [])
                        last = msgs[-1] if msgs else None
                        if last and getattr(last, "tool_calls", None):
                            yield f"data: {json.dumps({'stage_id': 3, 'stage_name': 'Gemini Decided: Call ML Prediction Tool', 'status': 'completed', 'node': 'agent_tool_call', 'thread_id': active_thread_id, 'timestamp': _iso_now()})}\n\n"
                            await asyncio.sleep(0.05)
                        elif last and getattr(last, "content", None):
                            streamed_advice = extract_text_content(last.content)
                            yield f"data: {json.dumps({'stage_id': 5, 'stage_name': 'Gemini Generated Detailed Analysis', 'status': 'completed', 'node': 'agent_final_response', 'thread_id': active_thread_id, 'timestamp': _iso_now(), 'advice': streamed_advice})}\n\n"
                            await asyncio.sleep(0.05)
                    elif node_name == "tools":
                        msgs = node_output.get("messages", [])
                        pred = None
                        if msgs and isinstance(msgs[-1], ToolMessage):
                            try:
                                pred = json.loads(msgs[-1].content)
                            except Exception:
                                pred = {"raw": msgs[-1].content}
                        tool_pred_emitted = pred is not None
                        if isinstance(pred, dict):
                            streamed_pred = pred
                        yield f"data: {json.dumps({'stage_id': 4, 'stage_name': 'ML Prediction Tool Executed', 'status': 'completed', 'node': 'tools_predict', 'thread_id': active_thread_id, 'timestamp': _iso_now(), 'prediction': pred})}\n\n"
                        await asyncio.sleep(0.05)

            if streamed_advice or streamed_pred:
                title_hint = (
                    f"{streamed_pred['predicted_label']} Tier Evaluation"
                    if streamed_pred and streamed_pred.get("predicted_label")
                    else "Student Profile Evaluation"
                )
                save_session_turn(
                    thread_id=active_thread_id,
                    user_message=None,
                    ai_message=streamed_advice or None,
                    student_data=payload,
                    prediction=streamed_pred,
                    title_hint=title_hint,
                )

            yield f"data: {json.dumps({'stage_id': 6, 'stage_name': 'Execution Finished', 'status': 'done', 'thread_id': active_thread_id})}\n\n"

        except GeminiQuotaExceededError as exc:
            valid_pred = None
            if not tool_pred_emitted:
                local_pred = predict_student_performance(payload)
                valid_pred = local_pred if local_pred.get("success") else None
            yield f"data: {json.dumps({'stage_id': -1, 'stage_name': 'Quota Exceeded', 'status': 'failed', 'thread_id': active_thread_id, 'error_code': 'QUOTA_EXCEEDED', 'retry_after': exc.retry_after, 'error': str(exc), 'prediction': valid_pred, 'advice': None})}\n\n"
        except GeminiUnavailableError as exc:
            yield f"data: {json.dumps({'stage_id': -1, 'stage_name': 'Error', 'status': 'failed', 'thread_id': active_thread_id, 'error_code': 'GEMINI_UNAVAILABLE', 'error': str(exc)})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'stage_id': -1, 'stage_name': 'Error', 'status': 'failed', 'thread_id': active_thread_id, 'error': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/advisor/followup")
def advisor_followup(req: FollowUpRequest) -> dict[str, Any]:
    """Handle follow-up academic consultation question through the Gemini Agent."""
    active_thread_id = req.thread_id or str(uuid.uuid4())
    student_dict = (
        req.student_data.model_dump(exclude={"thread_id"}) if req.student_data else None
    )
    prediction_context: dict[str, Any] = {
        "predicted_label": req.predicted_label,
        "confidence": req.confidence,
        "previous_advice": req.previous_advice,
    }
    effective_history = list(req.history or [])

    # Seamlessly re-hydrate from persistent session store if in-memory LangGraph state was cleared
    if not get_thread_messages(active_thread_id):
        saved = get_session(active_thread_id)
        if saved:
            if not effective_history and saved.get("messages"):
                effective_history = [
                    {"role": m.get("role", "user"), "content": m.get("content", "")}
                    for m in saved["messages"]
                    if m.get("content")
                ]
            if student_dict is None and saved.get("student_data"):
                student_dict = saved["student_data"]
            if not (prediction_context.get("previous_advice") or "").strip():
                saved_pred = saved.get("prediction") or {}
                if saved_pred.get("predicted_label"):
                    prediction_context["predicted_label"] = saved_pred["predicted_label"]
                if saved_pred.get("confidence") is not None:
                    prediction_context["confidence"] = saved_pred["confidence"]
                for m in reversed(saved.get("messages") or []):
                    if m.get("role") in ("ai", "assistant") and m.get("content"):
                        prediction_context["previous_advice"] = m["content"]
                        break

    try:
        agent = AcademicAdvisorAgent()
        res = agent.chat(
            message=req.question,
            history=effective_history,
            student_data=student_dict,
            thread_id=active_thread_id,
            prediction_context=prediction_context,
        )
        answer_text = extract_text_content(res.get("reply", ""))
        resolved_thread_id = res.get("thread_id", active_thread_id)
        new_pred = res.get("prediction")
        save_session_turn(
            thread_id=resolved_thread_id,
            user_message=req.question,
            ai_message=answer_text,
            student_data=student_dict,
            prediction=new_pred if isinstance(new_pred, dict) else None,
        )
        return {
            "success": True,
            "thread_id": resolved_thread_id,
            "answer": answer_text,
            "tool_called": res.get("tool_called", False),
            "prediction": new_pred,
        }
    except GeminiQuotaExceededError as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "error_code": "QUOTA_EXCEEDED",
            "retry_after": exc.retry_after,
            "error": str(exc),
            "answer": str(exc),
        }
    except GeminiUnavailableError as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "error_code": "GEMINI_UNAVAILABLE",
            "error": str(exc),
            "answer": f"⚠️ Gemini Agent Unavailable: {exc}",
        }
    except Exception as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "error": str(exc),
            "answer": f"Agent error: {exc}",
        }


@app.post("/api/chat")
def general_chat(req: ChatRequest) -> dict[str, Any]:
    """Handle conversational chat message through the Gemini Agent."""
    active_thread_id = req.thread_id or str(uuid.uuid4())
    effective_history = list(req.history or [])
    resumed_student_data: dict[str, Any] | None = None

    # Seamlessly re-hydrate from persistent session store if in-memory LangGraph state was cleared
    if not get_thread_messages(active_thread_id):
        saved = get_session(active_thread_id)
        if saved:
            if not effective_history and saved.get("messages"):
                effective_history = [
                    {"role": m.get("role", "user"), "content": m.get("content", "")}
                    for m in saved["messages"]
                    if m.get("content")
                ]
            if saved.get("student_data"):
                resumed_student_data = saved["student_data"]

    try:
        agent = AcademicAdvisorAgent()
        res = agent.chat(
            message=req.message,
            history=effective_history,
            student_data=resumed_student_data,
            thread_id=active_thread_id,
        )
        reply_text = extract_text_content(res.get("reply", ""))
        resolved_thread_id = res.get("thread_id", active_thread_id)
        new_pred = res.get("prediction")
        save_session_turn(
            thread_id=resolved_thread_id,
            user_message=req.message,
            ai_message=reply_text,
            student_data=resumed_student_data,
            prediction=new_pred if isinstance(new_pred, dict) else None,
        )
        return {
            "success": True,
            "thread_id": resolved_thread_id,
            "reply": reply_text,
            "tool_called": res.get("tool_called", False),
            "prediction": new_pred,
        }
    except GeminiQuotaExceededError as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "error_code": "QUOTA_EXCEEDED",
            "retry_after": exc.retry_after,
            "error": str(exc),
            "reply": str(exc),
        }
    except GeminiUnavailableError as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "error_code": "GEMINI_UNAVAILABLE",
            "error": str(exc),
            "reply": f"⚠️ Gemini Agent Unavailable: {exc}",
        }
    except Exception as exc:
        return {
            "success": False,
            "thread_id": active_thread_id,
            "error": str(exc),
            "reply": f"Agent error: {exc}",
        }
