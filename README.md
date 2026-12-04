# Tafawoq (تفوّق) — AI Academic Performance Advisor

An intelligent AI Agent powered by **Google Gemini (`gemini-3.5-flash-lite` by default)** using a trained scikit-learn model as a **LangChain Tool**, orchestrated via a standard **LangGraph ReAct** architecture with built-in **`MemorySaver`** multi-turn conversation memory and automatic API key quota rotation.

---

## 1. Project Overview

Tafawoq evaluates student academic engagement metrics to predict performance tiers (**High**, **Middle**, **Low / At-Risk**).

**Core Philosophy:**
- **Gemini is the Agent (the Brain):** Gemini (`gemini-3.5-flash-lite` by default, configurable via `MODEL_NAME`) dynamically reasons, understands student intents, asks for missing metrics when needed, decides when to invoke the ML tool, and synthesizes in-depth academic guidance.
- **ML Model is a Tool:** The scikit-learn pipeline executes independently as a callable tool (`predict_student_academic_tier`). It remains solely responsible for the empirical Low/Middle/High tier prediction.
- **Real Multi-Turn Memory:** Powered by LangGraph's `MemorySaver` checkpointer keyed by `thread_id`, preserving conversation context across predictions and follow-ups without duplicating messages.
- **Production-Grade Quota Resilience:** Detects `429 / ResourceExhausted` rate-limit errors, automatically rotates through optional backup keys (`GOOGLE_API_KEY_FALLBACK` / `GOOGLE_API_KEYS`), and returns graceful user-facing notices (while still computing local ML tier diagnostics on `/api/workflow/run` and `/api/workflow/stream`).
- **No Hardcoded Agent Logic:** No keyword intent detection, no hardcoded decision trees, and no fake fallback bot responses when Gemini is unavailable or out of quota.

---

## 2. Architecture

```text
Student → Gemini Agent (Reasoning + MemorySaver[thread_id]) ──[Decides Tool Call]──> ML Prediction Tool (scikit-learn)
               │                                                                                   │
               │                                                                                   ▼
               └──<───────────────────────────[Receives Prediction Result]─────────────────────────┘
               │
               ▼
    Comprehensive Student Analysis & Multi-Turn Guidance
```

### Module Responsibilities

| Module | Responsibility |
|---|---|
| `src/ml_model/` | Trained pipeline loading, preprocessing, and standalone inference |
| `src/agent/` | Gemini model initialization (`gemini-3.5-flash-lite`), multi-key pool, quota error classification, system prompt, and `@tool predict_student_academic_tier` |
| `src/workflow/` | LangGraph ReAct StateGraph with `MemorySaver` (`thread_id`), persistent JSON session store (`session_store.py`), and automatic backup key rotation |
| `src/gui/` | Conversational interface with persistent Chat History Sidebar, `thread_id` tracking, suggested questions, markdown rendering, and amber quota warnings |
| `src/app.py` | FastAPI application serving GUI, memory inspection, and REST / SSE endpoints |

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
│   │   ├── agent.py             # Gemini ChatModel init, multi-key pool & quota handling
│   │   ├── prompts.py           # Gemini Agent system prompt & suggested questions
│   │   └── tools.py             # LangChain @tool predict_student_academic_tier
│   ├── workflow/
│   │   ├── __init__.py
│   │   ├── graph.py             # LangGraph ReAct Agent, MemorySaver & AcademicAdvisorAgent
│   │   └── session_store.py     # Thread-safe JSON persistent chat history store
│   ├── gui/
│   │   └── index.html           # Conversational chat GUI with Chat History Sidebar
│   └── app.py                   # FastAPI REST API, sessions/memory endpoints & SSE streaming
├── models/
│   └── student_performance_model.joblib   # Trained scikit-learn pipeline
├── tests/
│   └── test_app.py              # 27 comprehensive unit and integration tests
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

### 2. Configure Gemini API Key & Optional Backup Keys

Copy `.env.example` to `.env` and set your Google API key:

```bash
cp .env.example .env
# Edit .env and set:
# GOOGLE_API_KEY=your_gemini_api_key_here
# Optional backup keys for automatic rotation on 429 / ResourceExhausted quota errors:
# GOOGLE_API_KEY_FALLBACK=your_backup_gemini_api_key_here
# GOOGLE_API_KEYS=key1,key2,key3
# MODEL_NAME=gemini-3.5-flash-lite
```

*(If no valid API key is configured, or if all configured keys hit quota, the application returns a clear, structured error notice instead of silently falling back to a hardcoded bot).*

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
pytest -v
```

All 27 tests validate:
- Trained scikit-learn model loading and standalone execution
- LangChain `@tool` invocation and output formatting
- `GeminiUnavailableError` raised cleanly when unconfigured
- Gemini controlling tool calls and synthesizing the 7-section analysis
- Ordinary conversational questions bypassing the tool directly to `END`
- Multi-turn LangGraph `MemorySaver` persistence (`thread_id`) and thread isolation
- Follow-up user message deduplication and fresh-thread student context injection
- Persistent JSON chat history (`GET /api/sessions`, `GET /api/sessions/{thread_id}`, `DELETE /api/sessions/{thread_id}`) and seamless resume after in-memory state reset
- GUI serving (including Chat History Sidebar), unified `gemini-3.5-flash-lite` health endpoint, and `GET /api/memory/{thread_id}`
- Suggested questions API (`/api/suggested-questions`)
- `429 / ResourceExhausted` quota detection, retry delay parsing, automatic `GOOGLE_API_KEY_FALLBACK` rotation, and graceful API error handling with local ML diagnostic preservation

---

## 6. API Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Serves conversational web interface with Chat History Sidebar |
| GET | `/api/health` | Verifies ML model, active Gemini model name, and configured API key count |
| GET | `/api/features` | Input feature definitions and accepted ranges |
| GET | `/api/samples` | Preset student engagement profiles |
| GET | `/api/suggested-questions` | Recommended guidance questions for the chatbot |
| GET | `/api/memory/{thread_id}` | Returns saved LangGraph `MemorySaver` message count and role/content summary |
| GET | `/api/sessions` | Lists all persisted chat sessions sorted by most recently updated |
| GET | `/api/sessions/{thread_id}` | Retrieves full persisted session (`messages`, `student_data`, `prediction`) |
| DELETE | `/api/sessions/{thread_id}` | Deletes a persisted chat session by `thread_id` |
| POST | `/api/workflow/run` | Executes Gemini ReAct Agent for a student profile (supports optional `thread_id`) |
| POST | `/api/workflow/stream` | Server-Sent Events (SSE) streaming execution (supports optional `thread_id`) |
| POST | `/api/advisor/followup` | Follow-up multi-turn conversation with Gemini (supports optional `thread_id`) |
| POST | `/api/chat` | General conversational chat with Gemini (supports optional `thread_id`) |
