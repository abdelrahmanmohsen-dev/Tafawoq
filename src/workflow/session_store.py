"""Thread-safe JSON persistent session store for Tafawoq chat history."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import threading
from typing import Any


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_STORE_PATH = BASE_DIR / ".tafawoq_sessions.json"

_LOCK = threading.RLock()


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_store_path(store_path: str | Path | None = None) -> Path:
    """Resolve the JSON storage path, honoring explicit argument or SESSION_STORE_PATH env var."""
    if store_path is not None:
        return Path(store_path)
    env_path = os.getenv("SESSION_STORE_PATH", "").strip()
    if env_path:
        return Path(env_path)
    return DEFAULT_STORE_PATH


def _load_all(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        raw = path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_all(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def _truncate_title(text: str, max_len: int = 48) -> str:
    cleaned = " ".join(text.strip().split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _derive_title(
    user_message: str | None,
    prediction: dict[str, Any] | None,
    title_hint: str | None,
) -> str:
    if title_hint and title_hint.strip():
        return _truncate_title(title_hint)
    if user_message and user_message.strip():
        return _truncate_title(user_message)
    if prediction and prediction.get("predicted_label"):
        return _truncate_title(f"{prediction['predicted_label']} Tier Evaluation")
    return "New Conversation"


def list_sessions(store_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return summary metadata for all saved sessions sorted by updated_at descending."""
    path = get_store_path(store_path)
    with _LOCK:
        sessions = _load_all(path)

    summaries: list[dict[str, Any]] = []
    for tid, s in sessions.items():
        pred = s.get("prediction") or {}
        summaries.append(
            {
                "thread_id": s.get("thread_id", tid),
                "title": s.get("title", "New Conversation"),
                "created_at": s.get("created_at", ""),
                "updated_at": s.get("updated_at", ""),
                "message_count": len(s.get("messages") or []),
                "predicted_class": pred.get("predicted_class"),
                "predicted_label": pred.get("predicted_label"),
            }
        )

    summaries.sort(key=lambda item: item.get("updated_at", ""), reverse=True)
    return summaries


def get_session(
    thread_id: str,
    store_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return the full saved session for thread_id, or None if not found."""
    path = get_store_path(store_path)
    with _LOCK:
        sessions = _load_all(path)
        session = sessions.get(thread_id)
        if session is None:
            return None
        return json.loads(json.dumps(session))


def save_session_turn(
    thread_id: str,
    user_message: str | None,
    ai_message: str | None,
    student_data: dict[str, Any] | None = None,
    prediction: dict[str, Any] | None = None,
    title_hint: str | None = None,
    store_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create or update a persistent session with the latest conversation turn."""
    path = get_store_path(store_path)
    now = _iso_now()

    with _LOCK:
        sessions = _load_all(path)
        existing = sessions.get(thread_id)

        if existing is None:
            session: dict[str, Any] = {
                "thread_id": thread_id,
                "title": _derive_title(user_message, prediction, title_hint),
                "created_at": now,
                "updated_at": now,
                "student_data": dict(student_data) if student_data else None,
                "prediction": dict(prediction) if prediction else None,
                "messages": [],
            }
        else:
            session = existing
            session["updated_at"] = now
            if student_data:
                session["student_data"] = dict(student_data)
            if prediction:
                session["prediction"] = dict(prediction)
            if session.get("title") in ("", "New Conversation"):
                derived = _derive_title(user_message, prediction, title_hint)
                if derived != "New Conversation":
                    session["title"] = derived

        msgs: list[dict[str, str]] = session.setdefault("messages", [])
        if user_message and user_message.strip():
            msgs.append(
                {
                    "role": "user",
                    "content": user_message.strip(),
                    "timestamp": now,
                }
            )
        if ai_message and ai_message.strip():
            msgs.append(
                {
                    "role": "ai",
                    "content": ai_message.strip(),
                    "timestamp": now,
                }
            )

        sessions[thread_id] = session
        _write_all(path, sessions)
        return json.loads(json.dumps(session))


def delete_session(
    thread_id: str,
    store_path: str | Path | None = None,
) -> bool:
    """Delete a saved session by thread_id. Returns True if deleted, False if not found."""
    path = get_store_path(store_path)
    with _LOCK:
        sessions = _load_all(path)
        if thread_id not in sessions:
            return False
        del sessions[thread_id]
        _write_all(path, sessions)
        return True
