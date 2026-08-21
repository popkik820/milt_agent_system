from __future__ import annotations

from typing import Any

from agent.node.node_logging import log_node_runtime
from agent.state import OverallState
from agent.storage_layout import safe_segment
from agent.tools.feedback_context_tools import load_qa_feedback_context, load_quiz_feedback_context
from agent.tools.profile_tools import apply_profile_update_suggestions


@log_node_runtime("quiz_feedback_context_loader_node")
def quiz_feedback_context_loader_node(state: OverallState) -> OverallState:
    try:
        load_result = load_quiz_feedback_context(
            user_id=str(state.get("user_id") or ""),
            course_id=str(state.get("course_id") or ""),
            chapter_id=str(state.get("chapter_id") or ""),
            artifact_id=str(state.get("artifact_id") or state.get("question_artifact_id") or ""),
            attempt_id=str(state.get("attempt_id") or ""),
            question_scope=str(state.get("question_scope") or "path_generated"),
            storage_root=state.get("_storage_root"),
        )
    except ValueError as exc:
        load_result = _invalid_context_result("quiz_result", exc)
    if load_result.get("feedback_context_load_result", {}).get("status") != "success":
        return {
            **load_result,
            "feedback_result": {
                "status": "no_update",
                "feedback_type": "quiz_result",
                "message": "quiz feedback context could not be loaded",
            },
            "profile_update_result": {"accepted": False, "reason": "feedback_context_load_failed"},
        }

    suggestions = _quiz_profile_suggestions(
        user_id=str(state.get("user_id") or ""),
        course_id=str(state.get("course_id") or ""),
        chapter_id=str(state.get("chapter_id") or ""),
        context=load_result.get("feedback_context") or {},
    )
    update_result = apply_profile_update_suggestions(
        user_id=str(state.get("user_id") or ""),
        request_id=str(state.get("request_id") or state.get("attempt_id") or ""),
        suggestions=suggestions,
        storage_root=state.get("_storage_root"),
    )
    return {
        **load_result,
        "profile_update_suggestions": suggestions,
        "profile_update_result": update_result,
        "feedback_assessment": suggestions["feedback_assessment"],
        "feedback_result": {
            "status": "success",
            "feedback_type": "quiz_result",
            "message": "updated profile from quiz attempt evidence",
            "applied_metrics": len(update_result.get("applied_metrics") or []),
            "applied_knowledge_gaps": len(update_result.get("applied_knowledge_gaps") or []),
            "applied_learning_progress": len(update_result.get("applied_learning_progress") or []),
        },
    }


@log_node_runtime("qa_feedback_context_loader_node")
def qa_feedback_context_loader_node(state: OverallState) -> OverallState:
    try:
        return load_qa_feedback_context(
            user_id=str(state.get("user_id") or ""),
            course_id=str(state.get("course_id") or ""),
            session_id=str(state.get("session_id") or state.get("qa_session_id") or ""),
            storage_root=state.get("_storage_root"),
        )
    except ValueError as exc:
        return _invalid_context_result("qa_dialogue", exc)


def _quiz_profile_suggestions(*, user_id: str, course_id: str, chapter_id: str, context: dict[str, Any]) -> dict[str, Any]:
    accuracy = _coerce_accuracy(context.get("accuracy"))
    knowledge_results = context.get("knowledge_point_results") if isinstance(context.get("knowledge_point_results"), dict) else {}
    gap_patches = []
    for concept, result in knowledge_results.items():
        if not isinstance(result, dict):
            continue
        wrong_count = int(result.get("wrong_count") or 0)
        correct_count = int(result.get("correct_count") or 0)
        if wrong_count > 0:
            gap_patches.append(
                {
                    "gap_id": _gap_id(user_id, course_id, chapter_id, str(concept)),
                    "concept": str(concept),
                    "severity": "high" if wrong_count >= 2 else "medium",
                    "evidence": _wrong_evidence(str(concept), result),
                    "status": "open",
                    "source": "quiz_result",
                }
            )
        elif correct_count > 0:
            gap_patches.append(
                {
                    "gap_id": _gap_id(user_id, course_id, chapter_id, str(concept)),
                    "concept": str(concept),
                    "severity": "low",
                    "evidence": f"quiz attempt answered {correct_count} related item(s) correctly",
                    "status": "resolved",
                    "source": "quiz_result",
                }
            )
    return {
        "source_node": "quiz_feedback_context_loader_node",
        "feedback_assessment": {
            "feedback_type": "quiz_result",
            "confidence": 1.0,
            "rationale": "deterministic update from stored quiz answers and question knowledge points",
        },
        "metric_patches": [
            {
                "field": "theory_score",
                "value": round(accuracy * 100),
                "reason": "quiz attempt accuracy",
            }
        ],
        "knowledge_gap_patches": gap_patches,
        "progress_patches": [
            {
                "course_id": course_id,
                "chapter_id": chapter_id,
                "status": "completed" if accuracy >= 0.8 else "needs_review",
                "completion_rate": accuracy,
            }
        ],
    }


def _invalid_context_result(source_type: str, exc: ValueError) -> dict[str, Any]:
    return {
        "feedback_source_type": source_type,
        "feedback_context_load_result": {
            "status": "invalid",
            "missing_files": [],
            "mismatched_fields": [_invalid_field_from_error(str(exc))],
            "error": str(exc),
        },
    }


def _invalid_field_from_error(message: str) -> str:
    if ":" not in message:
        return "unknown"
    return message.split(":", 1)[0].replace("unsafe", "").strip() or "unknown"


def _coerce_accuracy(value: Any) -> float:
    try:
        return min(max(float(value), 0.0), 1.0)
    except (TypeError, ValueError):
        return 0.0


def _gap_id(user_id: str, course_id: str, chapter_id: str, concept: str) -> str:
    return "gap_" + "_".join(safe_segment(part) for part in (user_id, course_id, chapter_id, concept) if part)


def _wrong_evidence(concept: str, result: dict[str, Any]) -> str:
    examples = [str(item) for item in result.get("evidence") or [] if str(item).strip()]
    if examples:
        return f"{concept} wrong_count={int(result.get('wrong_count') or 0)}; examples: {'; '.join(examples[:3])}"
    return f"{concept} wrong_count={int(result.get('wrong_count') or 0)}"
