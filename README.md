# Tafawoq (تفوّق) — AI Academic Performance Advisor

An intelligent AI Agent powered by **Google Gemini (`gemini-3.5-flash-lite` by default)** using a trained scikit-learn model as a **LangChain Tool**, orchestrated via a **LangGraph ReAct** architecture with built-in **`MemorySaver`** multi-turn conversation memory and automatic API key quota rotation.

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

| Module / Directory | Responsibility |
|---|---|
| `data/` | Raw `xAPI-Edu-Data.csv` student engagement dataset (480 records, 478 unique) |
| `notebooks/` | End-to-end Jupyter notebooks: EDA, preprocessing, feature engineering/training, and evaluation |
| `models/` | Serialized production scikit-learn pipeline (`student_performance_model.joblib`) |
| `src/ml_model/` | Trained pipeline loading, `AcademicFeatureEngineer` transformer, and standalone inference |
| `src/agent/` | Gemini model initialization (`gemini-3.5-flash-lite`), multi-key pool, quota error classification, system prompt, and `@tool predict_student_academic_tier` |
| `src/workflow/` | LangGraph ReAct `StateGraph` with `MemorySaver` (`thread_id`), persistent JSON session store (`session_store.py`), and automatic backup key rotation |
| `src/gui/` | Conversational interface with persistent Chat History Sidebar, `thread_id` tracking, suggested questions, markdown rendering, and amber quota warnings |
| `src/app.py` | FastAPI application serving GUI, memory inspection, and REST / SSE endpoints |

---

## 3. Project Structure

```text
Tafawoq_Submission/
├── data/
│   └── xAPI-Edu-Data.csv                    # Student academic engagement dataset
├── notebooks/
│   ├── 01_data_exploration.ipynb            # Exploratory data analysis & target/feature distributions
│   ├── 02_preprocessing.ipynb               # Deduplication, stratified split & preprocessing pipeline
│   ├── 03_model_training.ipynb              # Feature ablation, regularization & GridSearchCV tuning
│   └── 04_model_evaluation.ipynb            # Holdout diagnostics, confusion matrix & error analysis
├── models/
│   └── student_performance_model.joblib     # Trained scikit-learn pipeline artifact
├── src/
│   ├── ml_model/
│   │   ├── __init__.py
│   │   ├── model_loader.py                  # Load & cache trained model artifact
│   │   └── prediction.py                    # Feature engineering & ML inference
│   ├── agent/
│   │   ├── __init__.py
│   │   ├── agent.py                         # Gemini ChatModel init, multi-key pool & quota handling
│   │   ├── prompts.py                       # Gemini Agent system prompt & suggested questions
│   │   └── tools.py                         # LangChain @tool predict_student_academic_tier
│   ├── workflow/
│   │   ├── __init__.py
│   │   ├── graph.py                         # LangGraph ReAct Agent, MemorySaver & AcademicAdvisorAgent
│   │   └── session_store.py                 # Thread-safe JSON persistent chat history store
│   ├── gui/
│   │   └── index.html                       # Conversational chat GUI with Chat History Sidebar
│   └── app.py                               # FastAPI REST API, sessions/memory endpoints & SSE streaming
├── tests/
│   └── test_app.py                          # 27 comprehensive unit and integration tests
├── main.py                                  # Application entrypoint (Web server & CLI)
├── requirements.txt                         # Consolidated backend, agent, ML & notebook dependencies
├── .env.example
├── .gitignore
└── README.md
```

---

## 4. Quick Start (`.venv` Setup & Execution)

### 1. Create & Activate Virtual Environment (`.venv`)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Register `.venv` as a Jupyter Kernel

Register the virtual environment so Jupyter notebooks run directly against `.venv`:

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name=tafawoq-venv --display-name="Python (tafawoq)"
```

### 3. Configure Gemini API Key & Optional Backup Keys

Copy `.env.example` to `.env` and set your Google API key:

```powershell
Copy-Item .env.example .env
# Edit .env and set:
# GOOGLE_API_KEY=your_gemini_api_key_here
# Optional backup keys for automatic rotation on 429 / ResourceExhausted quota errors:
# GOOGLE_API_KEY_FALLBACK=your_backup_gemini_api_key_here
# GOOGLE_API_KEYS=key1,key2,key3
# MODEL_NAME=gemini-3.5-flash-lite
```

*(If no valid API key is configured, or if all configured keys hit quota, the application returns a clear, structured error notice instead of silently falling back to a hardcoded bot).*

### 4. Run FastAPI Backend & Web GUI (`src/app.py`)

Using the project entrypoint:

```powershell
.\.venv\Scripts\python.exe main.py
```

Or directly via Uvicorn (`src/app.py`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser.

### 5. Open & Run Jupyter Notebooks

Launch Jupyter from the activated `.venv` (or directly via `.venv\Scripts\jupyter.exe`):

```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks/
```

Or open any notebook in `notebooks/` inside VS Code / JupyterLab and select the **`Python (tafawoq)`** kernel (`tafawoq-venv`):
1. `notebooks/01_data_exploration.ipynb` — Exploratory Data Analysis
2. `notebooks/02_preprocessing.ipynb` — Preprocessing & Stratified Split
3. `notebooks/03_model_training.ipynb` — Feature Engineering, Model Selection & Serialization
4. `notebooks/04_model_evaluation.ipynb` — Holdout Evaluation & Error Analysis

### 6. Run CLI Demo

```powershell
.\.venv\Scripts\python.exe main.py --cli --profile high
.\.venv\Scripts\python.exe main.py --cli --profile middle
.\.venv\Scripts\python.exe main.py --cli --profile low
```

---

## 5. Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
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
