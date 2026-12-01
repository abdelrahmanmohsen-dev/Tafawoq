"""FastAPI application connecting GUI to Gemini ReAct Agent and ML Tool."""

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, AsyncGenerator, Literal
from dotenv import load_dotenv

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from src.agent.agent import GeminiUnavailableError, is_gemini_available
from src.agent.prompts import SUGGESTED_QUESTIONS, SYSTEM_PROMPT
from src.ml_model.model_loader import get_model
from src.ml_model.prediction import FEATURE_DEFINITIONS, SELECTED_FEATURES
from src.workflow.graph import AcademicAdvisorAgent, extract_text_content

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


class FollowUpRequest(BaseModel):
    student_data: StudentInput | None = None
    predicted_label: str = "Middle"
    confidence: float = 0.75
    previous_advice: str = ""
    question: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, str]] = []


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    history: list[dict[str, str]] = []


# --- FastAPI App ---
app = FastAPI(
    title="Tafawoq AI Academic Performance Advisor",
    description="Agentic AI system powered by Google Gemini (Brain) with ML Performance Prediction Tool",
    version="3.0.0",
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

    llm_ready = is_gemini_available()

    return {
        "status": "healthy" if (model_loaded and llm_ready) else "degraded",
        "model_loaded": model_loaded,
        "model_type": model_type,
        "gemini_available": llm_ready,
        "agent_framework": "LangGraph ReAct (Gemini 2.0 Flash)",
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


@app.post("/api/workflow/run")
def run_workflow(input_data: StudentInput) -> dict[str, Any]:
    """Execute Gemini ReAct Agent workflow to predict and analyze student performance."""
    payload = input_data.model_dump()
    traces = [
        {"stage_id": 1, "stage_name": "Student Profile Submitted", "node_name": "entry", "status": "completed", "timestamp": _iso_now()},
        {"stage_id": 2, "stage_name": "Gemini ReAct Agent Invoked", "node_name": "__start__", "status": "completed", "timestamp": _iso_now()},
    ]

    try:
        agent = AcademicAdvisorAgent()
        result = agent.run(payload)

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

        return {
            "success": True,
            "prediction": pred,
            "advice": extract_text_content(result.get("advice")),
            "error": None,
            "trace": traces,
            "messages": [
                {"role": type(m).__name__, "content": extract_text_content(getattr(m, "content", ""))}
                for m in result.get("messages", [])
            ],
        }

    except GeminiUnavailableError as exc:
        return {
            "success": False,
            "prediction": None,
            "advice": None,
            "error": str(exc),
            "trace": traces,
            "messages": [],
        }
    except Exception as exc:
        return {
            "success": False,
            "prediction": None,
            "advice": None,
            "error": f"Agent execution error: {exc}",
            "trace": traces,
            "messages": [],
        }


@app.post("/api/workflow/stream")
async def stream_workflow(input_data: StudentInput):
    """Server-Sent Events streaming execution of the Gemini ReAct workflow."""
    payload = input_data.model_dump()

    async def event_generator() -> AsyncGenerator[str, None]:
        yield f"data: {json.dumps({'stage_id': 1, 'stage_name': 'Student Profile Submitted', 'status': 'completed', 'timestamp': _iso_now()})}\n\n"
        await asyncio.sleep(0.05)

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

            yield f"data: {json.dumps({'stage_id': 2, 'stage_name': 'Gemini Reasoning & Tool Selection', 'status': 'completed', 'timestamp': _iso_now()})}\n\n"

            for step in agent.graph.stream({"messages": [HumanMessage(content=student_prompt)]}):
                for node_name, node_output in step.items():
                    if node_name == "agent":
                        msgs = node_output.get("messages", [])
                        last = msgs[-1] if msgs else None
                        if last and getattr(last, "tool_calls", None):
                            yield f"data: {json.dumps({'stage_id': 3, 'stage_name': 'Gemini Decided: Call ML Prediction Tool', 'status': 'completed', 'node': 'agent_tool_call', 'timestamp': _iso_now()})}\n\n"
                            await asyncio.sleep(0.05)
                        elif last and getattr(last, "content", None):
                            yield f"data: {json.dumps({'stage_id': 5, 'stage_name': 'Gemini Generated Detailed Analysis', 'status': 'completed', 'node': 'agent_final_response', 'timestamp': _iso_now(), 'advice': extract_text_content(last.content)})}\n\n"
                            await asyncio.sleep(0.05)
                    elif node_name == "tools":
                        msgs = node_output.get("messages", [])
                        pred = None
                        if msgs and isinstance(msgs[-1], ToolMessage):
                            try:
                                pred = json.loads(msgs[-1].content)
                            except Exception:
                                pred = {"raw": msgs[-1].content}
                        yield f"data: {json.dumps({'stage_id': 4, 'stage_name': 'ML Prediction Tool Executed', 'status': 'completed', 'node': 'tools_predict', 'timestamp': _iso_now(), 'prediction': pred})}\n\n"
                        await asyncio.sleep(0.05)

            yield f"data: {json.dumps({'stage_id': 6, 'stage_name': 'Execution Finished', 'status': 'done'})}\n\n"

        except GeminiUnavailableError as exc:
            yield f"data: {json.dumps({'stage_id': -1, 'stage_name': 'Error', 'status': 'failed', 'error': str(exc)})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'stage_id': -1, 'stage_name': 'Error', 'status': 'failed', 'error': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/api/advisor/followup")
def advisor_followup(req: FollowUpRequest) -> dict[str, Any]:
    """Handle follow-up academic consultation question through the Gemini Agent."""
    try:
        agent = AcademicAdvisorAgent()
        res = agent.chat(
            message=req.question,
            history=req.history,
            student_data=req.student_data.model_dump() if req.student_data else None,
        )
        return {
            "success": True,
            "answer": extract_text_content(res.get("reply", "")),
            "tool_called": res.get("tool_called", False),
            "prediction": res.get("prediction"),
        }
    except GeminiUnavailableError as exc:
        return {
            "success": False,
            "error": str(exc),
            "answer": f"⚠️ Gemini Agent Unavailable: {exc}",
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "answer": f"Agent error: {exc}",
        }


@app.post("/api/chat")
def general_chat(req: ChatRequest) -> dict[str, Any]:
    """Handle conversational chat message through the Gemini Agent."""
    try:
        agent = AcademicAdvisorAgent()
        res = agent.chat(message=req.message, history=req.history)
        return {
            "success": True,
            "reply": extract_text_content(res.get("reply", "")),
            "tool_called": res.get("tool_called", False),
            "prediction": res.get("prediction"),
        }
    except GeminiUnavailableError as exc:
        return {
            "success": False,
            "error": str(exc),
            "reply": f"⚠️ Gemini Agent Unavailable: {exc}",
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "reply": f"Agent error: {exc}",
        }
