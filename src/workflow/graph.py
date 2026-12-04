"""LangGraph ReAct agent workflow connecting Google Gemini (Brain) to ML Prediction Tool."""

from __future__ import annotations

import ast
import json
import uuid
from typing import Any, Iterator

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.agent import (
    GeminiQuotaExceededError,
    extract_retry_after,
    get_configured_api_keys,
    get_gemini_model,
    is_quota_error,
)
from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tools import predict_student_academic_tier


_DEFAULT_CHECKPOINTER = MemorySaver()


def reset_memory() -> None:
    """Reset the shared default LangGraph MemorySaver checkpointer (useful for tests)."""
    global _DEFAULT_CHECKPOINTER
    _DEFAULT_CHECKPOINTER = MemorySaver()


def get_thread_messages(thread_id: str, checkpointer: Any = None) -> list[BaseMessage]:
    """Retrieve saved LangGraph messages for a given thread_id without invoking the LLM."""
    saver = checkpointer or _DEFAULT_CHECKPOINTER
    config = {"configurable": {"thread_id": thread_id}}
    try:
        checkpoint_tuple = saver.get_tuple(config)
        if not checkpoint_tuple or not checkpoint_tuple.checkpoint:
            return []
        channel_values = checkpoint_tuple.checkpoint.get("channel_values", {})
        return list(channel_values.get("messages", []))
    except Exception:
        return []


def extract_text_content(content: Any) -> str:
    """Extract clean string text from various LLM response formats.

    Handles:
    - Standard strings
    - Lists of content blocks: [{'type': 'text', 'text': '...', 'extras': {...}}]
    - Serialized string representations of Python lists or dicts
    - Single dict blocks: {'type': 'text', 'text': '...'}
    - Objects with .text or .content attributes
    """
    if not content:
        return ""

    if isinstance(content, str):
        trimmed = content.strip()
        if (trimmed.startswith("[") and trimmed.endswith("]")) or (
            trimmed.startswith("{") and trimmed.endswith("}")
        ):
            try:
                parsed = None
                try:
                    parsed = json.loads(trimmed)
                except Exception:
                    try:
                        parsed = ast.literal_eval(trimmed)
                    except Exception:
                        pass
                if parsed is not None and not isinstance(parsed, str):
                    return extract_text_content(parsed)
            except Exception:
                pass
        return trimmed

    if isinstance(content, (list, tuple)):
        extracted_parts = []
        for block in content:
            if isinstance(block, str):
                extracted_parts.append(block)
            elif isinstance(block, dict):
                txt = block.get("text") or block.get("content") or ""
                if isinstance(txt, (dict, list)):
                    txt = extract_text_content(txt)
                if txt:
                    extracted_parts.append(str(txt))
            elif hasattr(block, "text"):
                extracted_parts.append(str(block.text))
            elif hasattr(block, "content"):
                extracted_parts.append(str(block.content))
        return "\n".join(extracted_parts).strip()

    if isinstance(content, dict):
        txt = content.get("text") or content.get("content") or ""
        if isinstance(txt, (dict, list)):
            return extract_text_content(txt)
        return str(txt).strip()

    return str(content).strip()


def _format_student_profile_context(
    student_data: dict[str, Any],
    prediction_context: dict[str, Any] | None = None,
) -> str:
    """Build a concise student profile context block for fresh follow-up threads."""
    lines = [
        "[Student Profile Context]",
        f"- Classroom Participation (raised hands): {student_data.get('raisedhands')}/100",
        f"- LMS Course Resources Visited: {student_data.get('VisITedResources')}/100",
        f"- Course Announcements Viewed: {student_data.get('AnnouncementsView')}/100",
        f"- Discussion Forum Posts: {student_data.get('Discussion')}/100",
        f"- Absence Record: {student_data.get('StudentAbsenceDays')}",
        f"- Parent Completed Survey: {student_data.get('ParentAnsweringSurvey')}",
        f"- School Satisfaction: {student_data.get('ParentschoolSatisfaction')}",
        f"- Responsible Guardian: {student_data.get('Relation', 'Father')}",
    ]

    if prediction_context and (prediction_context.get("previous_advice") or "").strip():
        lbl = prediction_context.get("predicted_label", "Unknown")
        conf = prediction_context.get("confidence")
        if conf is not None:
            try:
                lines.append(f"- Current Academic Tier: {lbl} ({float(conf) * 100:.1f}% confidence)")
            except (TypeError, ValueError):
                lines.append(f"- Current Academic Tier: {lbl}")
        else:
            lines.append(f"- Current Academic Tier: {lbl}")
        lines.append(f"- Prior Advisor Summary: {prediction_context['previous_advice'].strip()}")

    return "\n".join(lines)


def create_advisor_graph(
    model: BaseChatModel | None = None,
    checkpointer: Any = None,
) -> CompiledStateGraph:
    """Build and compile the standard LangGraph ReAct workflow for Tafawoq.

    Architecture:
        START -> agent (Gemini) -> tools_condition
                     ^                    |
                     |--- (ToolMessage) <-+ (ToolNode: predict_student_academic_tier)
                     |
                    END (Direct conversational response)
    """
    if model is None:
        model = get_gemini_model()

    tools = [predict_student_academic_tier]
    model_with_tools = model.bind_tools(tools)

    def agent_node(state: MessagesState) -> dict[str, list[BaseMessage]]:
        """Gemini Agent reasoning node: Decides whether to call tools or respond directly."""
        messages = list(state["messages"])
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages

        response = model_with_tools.invoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile(checkpointer=checkpointer or _DEFAULT_CHECKPOINTER)


class AcademicAdvisorAgent:
    """Agentic Academic Advisor where Google Gemini is the reasoning brain and ML is a tool."""

    def __init__(
        self,
        model: BaseChatModel | None = None,
        checkpointer: Any = None,
    ) -> None:
        self._custom_model = model is not None
        self._tried_keys: set[str] = set()
        self.checkpointer = checkpointer or _DEFAULT_CHECKPOINTER

        if model is not None:
            self.model = model
        else:
            keys = get_configured_api_keys()
            first_key = keys[0] if keys else None
            if first_key:
                self._tried_keys.add(first_key)
            self.model = get_gemini_model(api_key=first_key)

        self.tools = [predict_student_academic_tier]
        self.graph = create_advisor_graph(self.model, checkpointer=self.checkpointer)

    def _rotate_api_key(self) -> bool:
        """Rebuild the Gemini model and graph with the next unused backup API key."""
        if self._custom_model:
            return False

        for key in get_configured_api_keys():
            if key not in self._tried_keys:
                self._tried_keys.add(key)
                self.model = get_gemini_model(api_key=key)
                self.graph = create_advisor_graph(self.model, checkpointer=self.checkpointer)
                return True

        return False

    def _build_quota_error(self, exc: Exception) -> GeminiQuotaExceededError:
        retry_after = extract_retry_after(exc)
        msg = (
            "Google Gemini API quota has been exceeded for all configured API key(s). "
            "Please wait a moment and try again, or add a backup key via "
            "GOOGLE_API_KEY_FALLBACK in your .env file."
        )
        return GeminiQuotaExceededError(msg, retry_after=retry_after)

    def _get_saved_messages(self, config: dict[str, Any]) -> list[BaseMessage]:
        try:
            state_snapshot = self.graph.get_state(config)
            if state_snapshot and state_snapshot.values:
                return list(state_snapshot.values.get("messages", []))
        except Exception:
            pass
        return []

    def _invoke_with_rotation(
        self,
        messages: list[BaseMessage],
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Invoke the compiled LangGraph with automatic backup API key rotation on 429/quota errors."""
        prev_len = len(self._get_saved_messages(config))
        while True:
            try:
                current_len = len(self._get_saved_messages(config))
                if current_len > prev_len:
                    # Input messages were already checkpointed before the failure; resume cleanly
                    return self.graph.invoke(None, config=config)
                return self.graph.invoke({"messages": messages}, config=config)
            except Exception as exc:
                if is_quota_error(exc):
                    if self._rotate_api_key():
                        continue
                    raise self._build_quota_error(exc) from exc
                raise

    def stream_with_rotation(
        self,
        messages: list[BaseMessage],
        thread_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream LangGraph execution steps with automatic backup API key rotation on quota errors."""
        active_thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": active_thread_id}}
        prev_len = len(self._get_saved_messages(config))

        while True:
            try:
                current_len = len(self._get_saved_messages(config))
                graph_input: Any = None if current_len > prev_len else {"messages": messages}
                for step in self.graph.stream(graph_input, config=config):
                    yield step
                return
            except Exception as exc:
                if is_quota_error(exc):
                    if self._rotate_api_key():
                        continue
                    raise self._build_quota_error(exc) from exc
                raise

    def run(
        self,
        input_data: dict[str, Any] | str,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute the agent workflow for a student evaluation or text prompt.

        When passed a student profile dict, prompts Gemini to evaluate the profile.
        Gemini decides to call the ML prediction tool, receives the tool's prediction,
        and dynamically generates the complete academic performance analysis.
        """
        active_thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": active_thread_id}}

        if isinstance(input_data, dict):
            student_prompt = (
                f"Please evaluate my academic performance based on my student engagement profile:\n"
                f"- Classroom Participation (raised hands): {input_data.get('raisedhands')}/100\n"
                f"- LMS Course Resources Visited: {input_data.get('VisITedResources')}/100\n"
                f"- Course Announcements Viewed: {input_data.get('AnnouncementsView')}/100\n"
                f"- Discussion Forum Posts: {input_data.get('Discussion')}/100\n"
                f"- Absence Record: {input_data.get('StudentAbsenceDays')}\n"
                f"- Parent Completed Survey: {input_data.get('ParentAnsweringSurvey')}\n"
                f"- School Satisfaction: {input_data.get('ParentschoolSatisfaction')}\n"
                f"- Responsible Guardian: {input_data.get('Relation', 'Father')}\n\n"
                f"Please invoke the prediction tool and provide your detailed academic performance analysis."
            )
            messages: list[BaseMessage] = [HumanMessage(content=student_prompt)]
        elif isinstance(input_data, str):
            messages = [HumanMessage(content=input_data)]
        else:
            messages = list(input_data)

        existing = self._get_saved_messages(config)
        prev_len = len(existing)

        state = self._invoke_with_rotation(messages, config)
        final_messages = state["messages"]
        new_messages = final_messages[prev_len:]

        # Extract prediction from ToolMessage in the current turn only
        prediction: dict[str, Any] | None = None
        for msg in new_messages:
            if isinstance(msg, ToolMessage):
                try:
                    prediction = json.loads(msg.content)
                except Exception:
                    prediction = {"raw": msg.content}
                break

        last_ai_message = ""
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage) and msg.content:
                last_ai_message = extract_text_content(msg.content)
                if last_ai_message:
                    break

        return {
            "success": True,
            "thread_id": active_thread_id,
            "prediction": prediction,
            "advice": last_ai_message,
            "messages": final_messages,
            "error": None,
        }

    def chat(
        self,
        message: str,
        history: list[dict[str, str]] | None = None,
        student_data: dict[str, Any] | None = None,
        thread_id: str | None = None,
        prediction_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute multi-turn conversation with Gemini Agent backed by LangGraph MemorySaver."""
        active_thread_id = thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": active_thread_id}}

        existing = self._get_saved_messages(config)
        prev_len = len(existing)
        messages: list[BaseMessage] = []

        if prev_len == 0:
            # Fresh thread: optionally seed with client-provided history (deduplicated)
            clean_history = list(history or [])
            if clean_history:
                last_item = clean_history[-1]
                if (
                    last_item.get("role", "user") in ("user", "human")
                    and last_item.get("content", "").strip() == message.strip()
                ):
                    clean_history = clean_history[:-1]

            for item in clean_history:
                role = item.get("role", "user")
                content = item.get("content", "")
                if not content:
                    continue
                if role in ("user", "human"):
                    messages.append(HumanMessage(content=content))
                elif role in ("ai", "assistant"):
                    messages.append(AIMessage(content=content))

            # Inject student metrics & prior prediction context on fresh threads
            if student_data:
                context_block = _format_student_profile_context(student_data, prediction_context)
                user_content = f"{context_block}\n\nStudent Question: {message}"
            else:
                user_content = message

            messages.append(HumanMessage(content=user_content))
        else:
            # Existing thread in MemorySaver: rely on checkpointed state without duplicating history/context
            messages.append(HumanMessage(content=message))

        state = self._invoke_with_rotation(messages, config)
        final_messages = state["messages"]
        new_messages = final_messages[prev_len:]

        # Detect tool_called strictly for the current turn
        tool_called = False
        prediction: dict[str, Any] | None = None
        for msg in new_messages:
            if isinstance(msg, ToolMessage):
                tool_called = True
                try:
                    prediction = json.loads(msg.content)
                except Exception:
                    prediction = {"raw": msg.content}

        last_ai_message = ""
        for msg in reversed(new_messages):
            if isinstance(msg, AIMessage) and msg.content:
                last_ai_message = extract_text_content(msg.content)
                if last_ai_message:
                    break

        return {
            "success": True,
            "thread_id": active_thread_id,
            "reply": last_ai_message,
            "tool_called": tool_called,
            "prediction": prediction,
            "messages": final_messages,
        }
