from __future__ import annotations

from typing import Any, Literal

from langgraph.types import Command

from agent.state import OverallState
from agent.node.node_logging import log_node_runtime


LearningStatusRoute = Literal["feedback_node", "progress_advance_node"]


@log_node_runtime("learning_status_router")
def learning_status_router(state: OverallState) -> Command[LearningStatusRoute]:
    intent = _intent_from_state(state)
    route = _route_from_intent(intent)
    return Command(
        update={
            "learning_status_intent": intent,
            "learning_status_route": route,
        },
        goto=route,
    )


def _intent_from_state(state: OverallState) -> str:
    explicit_intent = _normalized_text(state.get("learning_status_intent"))
    if explicit_intent in {"feedback", "next_step"}:
        return explicit_intent

    content_type = _normalized_text(state.get("content_type"))
    prompt_text = _normalized_text(state.get("raw_prompt") or state.get("task_draft"))
    text = f"{content_type} {prompt_text}"
    if _has_any(text, ("next_step", "next", "下一步", "继续学习", "进入下一阶段", "推进学习进度")):
        return "next_step"
    return "feedback"


def _route_from_intent(intent: str) -> LearningStatusRoute:
    if intent == "next_step":
        return "progress_advance_node"
    return "feedback_node"


def _normalized_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _has_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword.lower() in text for keyword in keywords)
