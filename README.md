# Tafawoq (تفوّق) — AI Academic Performance Advisor

An intelligent AI Agent powered by **Google Gemini (the Brain)** using a trained scikit-learn model as a **LangChain Tool**, orchestrated via a standard **LangGraph ReAct** architecture.

---

## 1. Project Overview

Tafawoq evaluates student academic engagement metrics to predict performance tiers (**High**, **Middle**, **Low / At-Risk**).

**Core Philosophy:**
- **Gemini is the Agent (the Brain):** Gemini dynamically reasons, understands student intents, asks for missing metrics when needed, decides when to invoke the ML tool, and synthesizes in-depth academic guidance.
- **ML Model is a Tool:** The scikit-learn pipeline executes independently as a callable tool (`predict_student_academic_tier`). It remains solely responsible for the empirical Low/Middle/High tier prediction.
- **No Hardcoded Agent Logic:** No keyword intent detection, no hardcoded decision trees, and no static fallback templates. Gemini dynamically handles natural conversations and tool selection.

---

## 2. Architecture

```text
Student → Gemini Agent (Reasoning) ──[Decides Tool Call]──> ML Prediction Tool (scikit-learn)
              │                                                             │
              │                                                             ▼
              └──<──────────[Receives Prediction Result]────────────────────┘
              │
              ▼
   Comprehensive Student Analysis & Guidance
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/ml_model/` | Trained pipeline loading, preprocessing, and standalone inference |
| `src/agent/` | Gemini model initialization (`get_gemini_model`), system prompt, and `@tool predict_student_academic_tier` |
| `src/workflow/` | LangGraph ReAct StateGraph (`agent` ↔ `tools` ↔ `tools_condition`) |
| `src/gui/` | Conversational interface with suggested questions & markdown rendering |
| `src/app.py` | FastAPI application serving GUI and REST / SSE endpoints |

---

## 3. Project Structure

```text
Tafawoq/
├── src/
│   ├── __init__.py
│   ├── ml_model/
│   │   ├── __init__.py
│   │   ├── model_loader.py      # Load & cache trained model artifact
│   │   └── prediction.py        # Feature engineering & ML inference
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── agent.py             # Gemini ChatModel init & error handling
│   │   ├── prompts.py           # Gemini Agent system prompt & suggested questions
│   │   └── tools.py             # LangChain @tool predict_student_academic_tier
│   ├── workflow/
│   │   ├── __init__.py
│   │   └── graph.py             # LangGraph ReAct Agent workflow & AcademicAdvisorAgent
│   ├── gui/
│   │   └── index.html           # Conversational chat GUI (embedded CSS & JS)
│   └── app.py                   # FastAPI REST API & SSE streaming
├── models/
│   └── student_performance_model.joblib   # Trained scikit-learn pipeline
├── tests/
│   └── test_app.py              # 12 comprehensive unit and integration tests
├── main.py                      # Application entrypoint (Web server & CLI)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 4. Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Gemini API Key

Copy `.env.example` to `.env` and set your Google API key:

```bash
cp .env.example .env
# Edit .env and set:
# GOOGLE_API_KEY=your_gemini_api_key_here
```

*(If the key is missing or unconfigured, the application will display a clear configuration error instead of silently falling back to a hardcoded bot).*

### 3. Run Web GUI

```bash
python main.py
```

Or with uvicorn:

```bash
uvicorn src.app:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser.

### 4. Run CLI Demo

```bash
python main.py --cli --profile high
python main.py --cli --profile middle
python main.py --cli --profile low
```

---

## 5. Running Tests

```bash
pytest
```

All 12 tests validate:
- Trained scikit-learn model loading and standalone execution
- LangChain `@tool` invocation and output formatting
- `GeminiUnavailableError` raised cleanly when unconfigured
- Gemini controlling tool calls and synthesizing the 7-section analysis
- Ordinary conversational questions bypassing the tool directly to `END`
- GUI serving and health endpoint
- Suggested questions API (`/api/suggested-questions`)
- Workflow and followup execution via Gemini Agent

---

## 6. API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Serves conversational web interface |
| GET | `/api/health` | Verifies ML model & Gemini Agent readiness |
| GET | `/api/features` | Input feature definitions and accepted ranges |
| GET | `/api/samples` | Preset student engagement profiles |
| GET | `/api/suggested-questions` | Recommended guidance questions for the chatbot |
| POST | `/api/workflow/run` | Executes Gemini ReAct Agent for a student profile |
| POST | `/api/workflow/stream` | Server-Sent Events (SSE) streaming execution |
| POST | `/api/advisor/followup` | Follow-up multi-turn conversation with Gemini |
| POST | `/api/chat` | General conversational chat with Gemini |
