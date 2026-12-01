"""LangGraph ReAct agent workflow connecting Google Gemini (Brain) to ML Prediction Tool."""

from __future__ import annotations

import ast
import json
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.agent import get_gemini_model
from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tools import predict_student_academic_tier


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
        if (trimmed.startswith("[") and trimmed.endswith("]")) or (trimmed.startswith("{") and trimmed.endswith("}")):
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


def create_advisor_graph(model: BaseChatModel | None = None) -> CompiledStateGraph:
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

    return workflow.compile()


class AcademicAdvisorAgent:
    """Agentic Academic Advisor where Google Gemini is the actual reasoning brain and ML is a tool."""

    def __init__(self, model: BaseChatModel | None = None) -> None:
        if model is not None:
            self.model = model
        else:
            self.model = get_gemini_model()

        self.tools = [predict_student_academic_tier]
        self.graph = create_advisor_graph(self.model)

    def run(self, input_data: dict[str, Any] | str) -> dict[str, Any]:
        """Execute the agent workflow for a student evaluation or text prompt.

        When passed a student profile dict, prompts Gemini to evaluate the profile.
        Gemini decides to call the ML prediction tool, receives the tool's prediction,
        and dynamically generates the complete academic performance analysis.
        """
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

        state = self.graph.invoke({"messages": messages})
        final_messages = state["messages"]

        # Extract prediction from ToolMessage if the ML tool was invoked
        prediction: dict[str, Any] | None = None
        for msg in final_messages:
            if isinstance(msg, ToolMessage):
                try:
                    prediction = json.loads(msg.content)
                except Exception:
                    prediction = {"raw": msg.content}
                break

        last_ai_message = ""
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage) and msg.content:
                last_ai_message = extract_text_content(msg.content)
                if last_ai_message:
                    break

        return {
            "success": True,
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
    ) -> dict[str, Any]:
        """Execute multi-turn conversation with Gemini Agent."""
        history = history or []
        messages: list[BaseMessage] = []

        # Add existing conversation history
        for item in history:
            role = item.get("role", "user")
            content = item.get("content", "")
            if role in ("user", "human"):
                messages.append(HumanMessage(content=content))
            elif role in ("ai", "assistant"):
                messages.append(AIMessage(content=content))

        # Add current user message
        messages.append(HumanMessage(content=message))

        state = self.graph.invoke({"messages": messages})
        final_messages = state["messages"]

        tool_called = False
        prediction: dict[str, Any] | None = None
        for msg in final_messages:
            if isinstance(msg, ToolMessage):
                tool_called = True
                try:
                    prediction = json.loads(msg.content)
                except Exception:
                    prediction = {"raw": msg.content}

        last_ai_message = ""
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage) and msg.content:
                last_ai_message = extract_text_content(msg.content)
                if last_ai_message:
                    break

        return {
            "success": True,
            "reply": last_ai_message,
            "tool_called": tool_called,
            "prediction": prediction,
            "messages": final_messages,
        }
