from __future__ import annotations
from typing import Any, TypedDict


ContentType = str


class RuntimeState(TypedDict, total=False):
    """Runtime-only dependency injection fields used by tests and demos."""

    _model: Any
    _feedback_model: Any
    _generation_model: Any
    _personalization_model: Any
    _rag_llm: Any
    _rag_retriever: Any
    _profile_path: str
    _storage_root: str


class InputState(TypedDict, total=False):
    """Raw request fields from user or upstream service."""

    request_id: str
    user_id: str
    course_id: str
    chapter_id: str
    raw_prompt: str
    task_draft: str
    content_type: ContentType
    retry_count: int
    export_formats: list[str]


class InputRoutingState(TypedDict, total=False):
    """Fields produced by the input routing node."""

    input_route: str
    learning_status_intent: str
    learning_status_route: str


class InputUnderstandingState(TypedDict, total=False):
    """Fields produced by the input understanding node."""

    task: str
    rag_questions: list[str]
    llm_raw_output: str
    task_constraints: dict[str, Any]


class RagState(TypedDict, total=False):
    """Fields produced by the RAG node."""

    rag_package: dict[str, Any]
    rag_llm_raw_output: str


class GenerationState(TypedDict, total=False):
    """Fields used and produced by generation routing and generators."""

    generation_route: str
    stage_generation_prompts: dict[str, str]
    qa_generation_prompt: str
    quiz_generation_prompt: str
    lecture_generation_prompt: str
    practice_generation_prompt: str
    generated_content: dict[str, Any]
    generated_materials: dict[str, Any]
    generated_question_content: dict[str, Any]
    generated_lecture_content: dict[str, Any]
    generated_practice_guide_content: dict[str, Any]
    generated_qa_content: dict[str, Any]
    final_output: dict[str, Any]
    final_materials: dict[str, Any]
    final_question_output: dict[str, Any]
    final_lecture_output: dict[str, Any]
    final_practice_guide_output: dict[str, Any]
    final_qa_output: dict[str, Any]


class PersonalizationState(TypedDict, total=False):
    """Fields produced by the final personalization node."""

    profile_md_ref: str
    profile_md_content: str
    personalized_output: dict[str, Any]
    personalized_question_output: dict[str, Any]
    personalized_lecture_output: dict[str, Any]
    personalized_practice_guide_output: dict[str, Any]
    personalized_qa_output: dict[str, Any]
    personalization_llm_raw_outputs: dict[str, str]
    profile_update_suggestions: dict[str, Any]


class ProfileToolState(TypedDict, total=False):
    """Fields loaded from or written back to the profile tool layer."""

    profile_context: dict[str, Any]
    feedback_llm_raw_output: str
    profile_update_result: dict[str, Any]
    feedback_result: dict[str, Any]
    feedback_assessment: dict[str, Any]
    progress_advance_result: dict[str, Any]


class LearningStageState(TypedDict, total=False):
    """Static learning stage prompt fields used by progress advancement."""

    progress_profile_context: dict[str, Any]
    previous_chapter_id: str | None
    learning_stage: dict[str, Any]
    next_chapter_id: str | None


class ArchiveToolState(TypedDict, total=False):
    """Fields produced by learning archive tool calls."""

    saved_outputs: dict[str, Any]
    artifact_id: str
    artifact_paths: dict[str, str]
    saved_artifact: dict[str, Any]
    question_artifact_id: str
    question_artifact_paths: dict[str, str]
    saved_question_artifact: dict[str, Any]
    lecture_artifact_id: str
    lecture_artifact_paths: dict[str, str]
    saved_lecture_artifact: dict[str, Any]
    practice_guide_artifact_id: str
    practice_guide_artifact_paths: dict[str, str]
    saved_practice_guide_artifact: dict[str, Any]
    qa_artifact_id: str
    qa_artifact_paths: dict[str, str]
    saved_qa_artifact: dict[str, Any]
    quiz_attempt: dict[str, Any]
    qa_session_id: str
    qa_context: dict[str, Any]
    qa_messages: list[dict[str, Any]]


class OverallState(
    RuntimeState,
    InputState,
    InputRoutingState,
    InputUnderstandingState,
    RagState,
    GenerationState,
    PersonalizationState,
    ProfileToolState,
    LearningStageState,
    ArchiveToolState,
    total=False,
):
    """Shared LangGraph state assembled from focused state slices."""
