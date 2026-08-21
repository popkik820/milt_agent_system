from __future__ import annotations

import json
import logging
import re
from typing import Any

from dotenv import load_dotenv

from agent.node.node_logging import log_node_runtime
from agent.state import OverallState
from agent.tools.profile_tools import apply_profile_update_suggestions


load_dotenv(override=True)

_feedback_model: Any | None = None
LOGGER = logging.getLogger("agent.feedback")


@log_node_runtime("feedback_node")
def feedback_node(state: OverallState) -> OverallState:
    blocked_result = _preflight_block_result(state)
    if blocked_result:
        return blocked_result

    raw_prompt = _feedback_text(state)
    response = _model_from_state(state).invoke([_human_message(build_feedback_prompt(state, raw_prompt))])
    llm_raw_output = str(response.content)
    suggestions = parse_feedback_llm_output(llm_raw_output)
    LOGGER.info(
        "feedback_node parsed profile suggestions user_id=%s request_id=%s metric_patches=%d "
        "knowledge_gap_patches=%d progress_patches=%d markdown_patch=%s",
        str(state.get("user_id") or "default_user"),
        str(state.get("request_id") or ""),
        len(suggestions.get("metric_patches") or []),
        len(suggestions.get("knowledge_gap_patches") or []),
        len(suggestions.get("progress_patches") or []),
        bool(suggestions.get("markdown_patch")),
    )

    if not _has_any_suggestion(suggestions):
        LOGGER.info(
            "feedback_node skipped profile update user_id=%s request_id=%s reason=no_valid_feedback_suggestions",
            str(state.get("user_id") or "default_user"),
            str(state.get("request_id") or ""),
        )
        return {
            "feedback_llm_raw_output": llm_raw_output,
            "profile_update_suggestions": suggestions,
            "feedback_assessment": suggestions.get("feedback_assessment") or {},
            "profile_update_result": {"accepted": False, "reason": "no_valid_feedback_suggestions"},
            "feedback_result": {
                "status": "no_update",
                "feedback_type": _feedback_type(suggestions),
                "message": "LLM 未生成可写入画像的有效建议。",
            },
        }

    update_result = apply_profile_update_suggestions(
        user_id=str(state.get("user_id") or "default_user"),
        request_id=str(state.get("request_id") or ""),
        suggestions=suggestions,
        storage_root=state.get("_storage_root"),
    )
    LOGGER.info(
        "feedback_node applied profile update user_id=%s request_id=%s accepted=%s event_id=%s "
        "applied_metrics=%d applied_knowledge_gaps=%d applied_learning_progress=%d markdown_updated=%s",
        str(state.get("user_id") or "default_user"),
        str(state.get("request_id") or ""),
        bool(update_result.get("accepted")),
        str(update_result.get("event_id") or ""),
        len(update_result.get("applied_metrics") or []),
        len(update_result.get("applied_knowledge_gaps") or []),
        len(update_result.get("applied_learning_progress") or []),
        bool(update_result.get("markdown_updated")),
    )

    return {
        "feedback_llm_raw_output": llm_raw_output,
        "profile_update_suggestions": suggestions,
        "feedback_assessment": suggestions.get("feedback_assessment") or {},
        "profile_update_result": update_result,
        "feedback_result": {
            "status": "success",
            "feedback_type": _feedback_type(suggestions),
            "message": "已根据学习反馈更新用户画像。",
            "applied_metrics": len(update_result.get("applied_metrics") or []),
            "applied_knowledge_gaps": len(update_result.get("applied_knowledge_gaps") or []),
            "applied_learning_progress": len(update_result.get("applied_learning_progress") or []),
        },
    }


def _preflight_block_result(state: OverallState) -> dict[str, Any]:
    user_id = str(state.get("user_id") or "").strip()
    if not user_id:
        return _blocked_feedback_result(
            reason="missing_user_id",
            feedback_type=str(state.get("feedback_source_type") or ""),
            message="feedback update requires an explicit user_id",
        )

    load_result = state.get("feedback_context_load_result")
    if isinstance(load_result, dict):
        status = str(load_result.get("status") or "").strip()
        if status and status != "success":
            return _blocked_feedback_result(
                reason="feedback_context_load_failed",
                feedback_type=str(state.get("feedback_source_type") or ""),
                message="feedback context could not be loaded, profile update skipped",
            )
    return {}


def _blocked_feedback_result(*, reason: str, feedback_type: str, message: str) -> dict[str, Any]:
    return {
        "profile_update_result": {"accepted": False, "reason": reason},
        "feedback_result": {
            "status": "no_update",
            "feedback_type": feedback_type,
            "message": message,
        },
    }


def build_feedback_prompt(state: OverallState, raw_prompt: str) -> str:
    payload = {
        "user_id": state.get("user_id") or "default_user",
        "course_id": state.get("course_id") or "",
        "chapter_id": state.get("chapter_id") or "",
        "feedback_source_type": state.get("feedback_source_type") or "",
        "feedback_context_load_result": state.get("feedback_context_load_result") or {},
        "feedback_context": state.get("feedback_context") or {},
        "raw_prompt": raw_prompt,
        "quiz_attempt": state.get("quiz_attempt") or {},
        "qa_messages": state.get("qa_messages") or [],
        "generated_materials": state.get("generated_materials") or {},
        "final_materials": state.get("final_materials") or {},
        "generated_content": state.get("generated_content") or {},
        "final_output": state.get("final_output") or {},
        "profile_context": state.get("profile_context") or {},
    }
    return f"""
Feedback taxonomy:
- quiz_result: quiz accuracy, wrong answers, and concept mastery evidence.
- qa_dialogue: QA conversation records that reveal misunderstanding or uncertainty.
- lecture_feedback: feedback about lecture difficulty, pace, depth, or coverage.
- practice_feedback: feedback about practice guide steps, safety reminders, or operability.
- mixed_feedback: two or more feedback source types appear together.
- unknown: evidence is insufficient for classification.

Required classification field:
{{
  "feedback_assessment": {{
    "feedback_type": "quiz_result|qa_dialogue|lecture_feedback|practice_feedback|mixed_feedback|unknown",
    "confidence": 0.0,
    "rationale": "why this feedback type was selected"
  }}
}}

Rules:
- QA, lecture, and practice feedback may update learning preferences, weak points, knowledge gaps, or progress; do not invent quiz accuracy.
- quiz_result may update metrics, knowledge gaps, and progress from accuracy, wrong answers, and concept evidence.

你是学习画像更新节点，只负责把前端传回的学习反馈整理为可写入用户画像数据库的 JSON。

你不要生成讲义、题目或问答内容。
你只能根据输入中的正确率、错题、问答表现、学习反馈、当前课程章节，生成画像更新建议。
如果证据不足，可以返回空数组或省略对应字段。

输出必须是 JSON，不要 Markdown，不要解释。

JSON 格式:
{{
  "metric_patches": [
    {{"field": "safety_score", "delta": 0, "reason": "依据"}}
  ],
  "knowledge_gap_patches": [
    {{"concept": "知识点", "severity": "low|medium|high", "evidence": "依据", "status": "open|resolved"}}
  ],
  "progress_patches": [
    {{"course_id": "课程ID", "chapter_id": "章节ID", "status": "completed|needs_review|in_progress", "completion_rate": 0.0}}
  ],
  "markdown_patch": {{"section": "当前薄弱点", "content": "需要写入 Markdown 的简短内容"}}
}}

约束:
- metric_patches.delta 建议在 -5 到 +5 之间。
- completion_rate 使用 0 到 1 的小数。
- 不要编造输入中没有依据的课程章节或知识点。
- markdown_patch.content 必须简短，适合追加到用户画像 Markdown。

输入:
{json.dumps(payload, ensure_ascii=False, indent=2)}
""".strip()


def parse_feedback_llm_output(llm_output: str) -> dict[str, Any]:
    data = _load_json_object(llm_output)
    suggestions: dict[str, Any] = {
        "feedback_assessment": _feedback_assessment(data.get("feedback_assessment")),
        "metric_patches": _list_of_dicts(data.get("metric_patches")),
        "knowledge_gap_patches": _list_of_dicts(data.get("knowledge_gap_patches")),
        "progress_patches": _list_of_dicts(data.get("progress_patches")),
    }
    markdown_patch = data.get("markdown_patch")
    if isinstance(markdown_patch, dict):
        section = str(markdown_patch.get("section") or "").strip()
        content = str(markdown_patch.get("content") or "").strip()
        if section and content:
            suggestions["markdown_patch"] = {"section": section, "content": content}
    return suggestions


def _feedback_text(state: OverallState) -> str:
    prompt = state.get("raw_prompt") or state.get("task_draft") or ""
    return re.sub(r"\s+", " ", str(prompt).strip())


def _model_from_state(state: OverallState) -> Any:
    return state.get("_feedback_model") or state.get("_model") or _default_model()


def _default_model() -> Any:
    global _feedback_model
    if _feedback_model is None:
        from langchain_deepseek import ChatDeepSeek

        _feedback_model = ChatDeepSeek(
            model="deepseek-v4-flash",
            extra_body={
                "thinking": {
                    "type": "disabled",
                }
            },
        )
    return _feedback_model


def _human_message(content: str) -> Any:
    try:
        from langchain.messages import HumanMessage
    except ModuleNotFoundError:
        from langchain_core.messages import HumanMessage
    return HumanMessage(content)


def _load_json_object(text: str) -> dict[str, Any]:
    cleaned = _strip_code_fence(str(text).strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if not match:
            return {}
        try:
            value = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}
    return value if isinstance(value, dict) else {}


def _strip_code_fence(text: str) -> str:
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _feedback_assessment(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}

    allowed_types = {
        "quiz_result",
        "qa_dialogue",
        "lecture_feedback",
        "practice_feedback",
        "mixed_feedback",
        "unknown",
    }
    feedback_type = str(value.get("feedback_type") or "").strip()
    if feedback_type and feedback_type not in allowed_types:
        feedback_type = "unknown"

    result: dict[str, Any] = {}
    if feedback_type:
        result["feedback_type"] = feedback_type

    try:
        confidence = float(value.get("confidence"))
    except (TypeError, ValueError):
        confidence = None
    if confidence is not None:
        result["confidence"] = min(max(confidence, 0.0), 1.0)

    rationale = str(value.get("rationale") or "").strip()
    if rationale:
        result["rationale"] = rationale
    return result


def _feedback_type(suggestions: dict[str, Any]) -> str:
    assessment = suggestions.get("feedback_assessment")
    if isinstance(assessment, dict):
        return str(assessment.get("feedback_type") or "")
    return ""


def _has_any_suggestion(suggestions: dict[str, Any]) -> bool:
    return bool(
        suggestions.get("metric_patches")
        or suggestions.get("knowledge_gap_patches")
        or suggestions.get("progress_patches")
        or suggestions.get("markdown_patch")
    )
