from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langgraph.types import Command

from agent.node.node_logging import log_node_runtime
from agent.rag.config import RagConfig
from agent.rag.schemas import RagPackage
from agent.rag.simple_retriever import SimpleResourceRetriever
from agent.state import OverallState
from agent.storage_layout import resolve_storage_root, safe_segment
from agent.tools.archive_tools import save_generated_artifact, save_question_set_json
from agent.tools.course_resource_tools import load_chapter_asset_bundle, load_reference_quiz
from agent.tools.profile_tools import load_profile_context


_progress_model: Any | None = None


@log_node_runtime("knowledge_gap_loader_node")
def knowledge_gap_loader_node(state: OverallState) -> OverallState:
    user_id = str(state.get("user_id") or "default_user")
    context = load_profile_context(user_id=user_id, storage_root=state.get("_storage_root"))
    files = context.get("knowledge_gap_files") if isinstance(context.get("knowledge_gap_files"), dict) else {}
    documents: dict[str, Any] = {"json": {}, "markdown": "", "events": []}
    if files:
        documents["json"] = _read_json_file(files.get("json"))
        documents["markdown"] = _read_text_file(files.get("markdown"))
        documents["events"] = _read_jsonl_file(files.get("events"))
    return {
        "profile_context": context,
        "profile_md_ref": str(context.get("profile_md_ref") or ""),
        "profile_md_content": str(context.get("profile_md_content") or ""),
        "knowledge_gap_files": {str(key): str(value) for key, value in files.items()},
        "knowledge_gap_documents": documents,
        "knowledge_gap_events": [item for item in documents["events"] if isinstance(item, dict)],
        "knowledge_gap_load_result": {
            "status": "success",
            "gap_count": len((documents.get("json") or {}).get("gaps") or []),
            "event_count": len(documents["events"]),
        },
    }


@log_node_runtime("gap_focus_analysis_node")
def gap_focus_analysis_node(state: OverallState) -> OverallState:
    raw = _invoke_progress_llm(state, _gap_focus_prompt(state))
    data = _load_json_object(raw)
    related = _list_of_dicts(data.get("related_knowledge_gaps"))
    patch_targets = _list_of_dicts(data.get("patch_target_points"))
    quiz_focus = _list_of_dicts(data.get("quiz_relevant_focus_points"))
    if not data:
        related, patch_targets, quiz_focus = _fallback_gap_focus_analysis(state)
        data = {
            "related_knowledge_gaps": related,
            "patch_target_points": patch_targets,
            "quiz_relevant_focus_points": quiz_focus,
        }
    return {
        "gap_focus_analysis": data,
        "related_knowledge_gaps": related,
        "patch_target_points": patch_targets,
        "quiz_relevant_focus_points": quiz_focus,
        "knowledge_gap_patch_plan": {"patch_target_points": patch_targets},
        "gap_focus_analysis_raw_output": raw,
    }


@log_node_runtime("chapter_resource_loader_node")
def chapter_resource_loader_node(state: OverallState) -> OverallState:
    course_id = str(state.get("course_id") or "cnc_lathe")
    chapter_id = str(state.get("chapter_id") or "").strip()
    resource_root = state.get("_course_resource_root")
    try:
        bundle = load_chapter_asset_bundle(course_id, chapter_id, resource_root=resource_root)
    except (OSError, KeyError, ValueError) as exc:
        return {
            "course_resource_bundle": {},
            "manual_lecture_content": "",
            "manual_practice_content": "",
            "reference_quiz": {},
            "chapter_base_materials": {"lecture": "", "practice": "", "reference_quiz": {}},
            "chapter_resource_paths": {},
            "chapter_resource_load_result": {
                "status": "missing",
                "reason": str(exc),
                "has_lecture": False,
                "has_practice": False,
                "has_reference_quiz": False,
            },
        }
    assets = bundle.get("assets") if isinstance(bundle.get("assets"), dict) else {}
    manual_lecture = _read_asset_content(((assets.get("lecture") or {}).get("manual_lecture")))
    manual_practice = _read_asset_content(((assets.get("practice") or {}).get("practice_manual")))
    reference_quiz: dict[str, Any] = {}
    try:
        reference_quiz = load_reference_quiz(course_id, chapter_id, resource_root=resource_root)
    except (OSError, KeyError, ValueError):
        reference_quiz = {}
    paths = _resource_paths_from_assets(assets)
    return {
        "course_resource_bundle": bundle,
        "manual_lecture_content": manual_lecture,
        "manual_practice_content": manual_practice,
        "reference_quiz": reference_quiz,
        "chapter_base_materials": {
            "lecture": manual_lecture,
            "practice": manual_practice,
            "reference_quiz": reference_quiz,
        },
        "chapter_resource_paths": paths,
        "chapter_resource_load_result": {
            "status": "success",
            "has_lecture": bool(manual_lecture),
            "has_practice": bool(manual_practice),
            "has_reference_quiz": bool(reference_quiz),
        },
    }


@log_node_runtime("quiz_adaptation_context_node")
def quiz_adaptation_context_node(state: OverallState) -> OverallState:
    profile = state.get("profile_context") if isinstance(state.get("profile_context"), dict) else {}
    raw_metrics = profile.get("metrics")
    average_score = _average_metric_score(raw_metrics)
    target = "easy" if average_score < 0.45 else "normal" if average_score < 0.75 else "hard"
    policy = {
        "target_difficulty": target,
        "easy_ratio": 0.5 if target == "easy" else 0.3 if target == "normal" else 0.2,
        "normal_ratio": 0.4 if target == "easy" else 0.5 if target == "normal" else 0.4,
        "hard_ratio": 0.1 if target == "easy" else 0.2 if target == "normal" else 0.4,
        "reason": "根据用户画像中的量化学习指标确定。",
    }
    return {
        "user_quantitative_profile": {"average_score": average_score, "metrics": raw_metrics or {}},
        "quiz_difficulty_policy": policy,
        "quiz_reference_examples": state.get("reference_quiz") if isinstance(state.get("reference_quiz"), dict) else {},
        "quiz_adaptation_result": {"status": "success", "target_difficulty": target},
    }


@log_node_runtime("quiz_strategy_node")
def quiz_strategy_node(state: OverallState) -> Command[str]:
    strategy = _quiz_strategy_for_state(state)
    target = "course_resource_quiz_selection_node" if strategy == "select_from_course_resource" else "progress_quiz_rag_node"
    source_mode = "course_resource_selection" if strategy == "select_from_course_resource" else "generated"
    return Command(
        update={
            "quiz_strategy": strategy,
            "quiz_source_mode": source_mode,
            "quiz_strategy_result": {
                "status": "success",
                "chapter_id": str(state.get("chapter_id") or ""),
                "strategy": strategy,
                "next_node": target,
            },
        },
        goto=target,
    )


@log_node_runtime("progress_rag_planner_node")
def progress_rag_planner_node(state: OverallState) -> OverallState:
    raw = _invoke_progress_llm(state, _rag_planner_prompt(state))
    data = _load_json_object(raw)
    patch_queries = _clean_string_list(data.get("progress_patch_rag_queries"))
    quiz_queries = _clean_string_list(data.get("progress_quiz_rag_queries"))
    if not patch_queries:
        patch_queries = _fallback_patch_queries(state)
    if not quiz_queries:
        quiz_queries = _focus_queries(state, category="quiz") or _focus_queries(state)
    patch_queries = _without_query_overlap(patch_queries, quiz_queries)
    if not patch_queries:
        patch_queries = _without_query_overlap(_fallback_patch_queries(state), quiz_queries)
    return {
        "progress_patch_rag_queries": patch_queries,
        "progress_quiz_rag_queries": quiz_queries,
        "progress_rag_plan": {
            "patch_queries": patch_queries,
            "quiz_queries": quiz_queries,
            "raw_output": raw,
        },
    }


@log_node_runtime("progress_patch_rag_node")
def progress_patch_rag_node(state: OverallState) -> OverallState:
    package = _retrieve_package(state, state.get("progress_patch_rag_queries") or [])
    return {
        "patch_rag_package": package.model_dump(mode="json"),
        "patch_rag_evidence": [item.model_dump(mode="json") for item in package.evidence],
        "patch_rag_llm_raw_output": "",
    }


@log_node_runtime("progress_quiz_rag_node")
def progress_quiz_rag_node(state: OverallState) -> OverallState:
    package = _retrieve_package(state, state.get("progress_quiz_rag_queries") or [])
    return {
        "quiz_rag_package": package.model_dump(mode="json"),
        "quiz_rag_evidence": [item.model_dump(mode="json") for item in package.evidence],
        "quiz_rag_llm_raw_output": "",
    }


@log_node_runtime("progress_patch_generation_node")
def progress_patch_generation_node(state: OverallState) -> OverallState:
    raw = _invoke_progress_llm(state, _patch_generation_prompt(state))
    data = _load_json_object(raw)
    lecture_patches = _list_of_dicts(data.get("lecture_patches"))
    practice_patches = _list_of_dicts(data.get("practice_patches"))
    if not lecture_patches and not practice_patches:
        lecture_patches = _fallback_lecture_patches(state)
    lecture_patch_content = {"patches": lecture_patches}
    practice_patch_content = {"patches": practice_patches}
    materials: dict[str, Any] = {}
    if "lecture" in (state.get("required_material_types") or []) and (
        state.get("manual_lecture_content") or lecture_patches
    ):
        materials["lecture"] = {
            "meta": {"content_type": "lecture", "status": "patch_ready"},
            "title": _title_for(state, "lecture"),
            "summary": "章节基础讲义，并附带清晰可见的知识漏洞补充。",
            "payload": {
                "base_content": state.get("manual_lecture_content") or "",
                "knowledge_gap_patches": lecture_patches,
            },
        }
    if "practice" in (state.get("required_material_types") or []) and (
        state.get("manual_practice_content") or practice_patches
    ):
        materials["practice"] = {
            "meta": {"content_type": "practice", "status": "patch_ready"},
            "title": _title_for(state, "practice"),
            "summary": "章节基础实训资料，并附带清晰可见的知识漏洞补充。",
            "payload": {
                "base_content": state.get("manual_practice_content") or "",
                "knowledge_gap_patches": practice_patches,
            },
        }
    return {
        "lecture_patch_content": lecture_patch_content,
        "practice_patch_content": practice_patch_content,
        "progress_patch_materials": materials,
        "generated_materials": materials,
        "patch_generation_raw_output": raw,
    }


@log_node_runtime("progress_quiz_generation_node")
def progress_quiz_generation_node(state: OverallState) -> OverallState:
    raw = _invoke_progress_llm(state, _quiz_generation_prompt(state))
    data = _load_json_object(raw)
    questions = _normalize_progress_questions(_list_of_dicts(data.get("questions")), state)
    if not questions:
        questions = _fallback_quiz_questions(state)
    output = {
        "meta": {"content_type": "quiz", "status": "success", "source": "progress_quiz_generation_node"},
        "title": str(data.get("title") or _title_for(state, "quiz")),
        "summary": str(data.get("summary") or "根据章节重点和参考例题生成的测试题。"),
        "questions": questions,
    }
    return {
        "progress_quiz_output": output,
        "progress_quiz_generation_raw_output": raw,
    }


@log_node_runtime("course_resource_quiz_selection_node")
def course_resource_quiz_selection_node(state: OverallState) -> OverallState:
    quiz_bank = _question_bank_from_state(state)
    policy = state.get("quiz_difficulty_policy") if isinstance(state.get("quiz_difficulty_policy"), dict) else {}
    question_count = _question_count_for_selection(state, len(quiz_bank))
    selected = _select_course_resource_questions(quiz_bank, policy, question_count, state)
    output = {
        "meta": {
            "content_type": "quiz",
            "status": "success" if selected else "empty",
            "source": "course_resource_quiz_selection_node",
            "source_mode": "course_resource_selection",
        },
        "title": _title_for(state, "quiz"),
        "summary": "根据用户量化学习数据从课程题库中选择的测试题。",
        "questions": selected,
    }
    return {
        "quiz_bank": quiz_bank,
        "quiz_selection_policy": {
            **policy,
            "question_count": question_count,
            "source": "course_resources",
        },
        "selected_quiz_questions": selected,
        "quiz_selection_result": {
            "status": "success" if selected else "empty",
            "source": "course_resources",
            "available_count": len(quiz_bank),
            "selected_count": len(selected),
            "selected_question_ids": [str(item.get("question_id") or item.get("id") or "") for item in selected],
            "target_difficulty": str(policy.get("target_difficulty") or ""),
        },
        "progress_quiz_output": output,
        "progress_quiz_generation_raw_output": "",
    }


@log_node_runtime("progress_quiz_storage_node")
def progress_quiz_storage_node(state: OverallState) -> OverallState:
    output = state.get("progress_quiz_output") if isinstance(state.get("progress_quiz_output"), dict) else {}
    meta = output.get("meta") if isinstance(output.get("meta"), dict) else {}
    questions = output.get("questions") if isinstance(output.get("questions"), list) else []
    quiz_material = {
        "meta": {
            "content_type": "quiz",
            "status": str(meta.get("status") or "success"),
            "source": str(meta.get("source") or "progress_quiz_generation_node"),
            "source_mode": str(meta.get("source_mode") or state.get("quiz_source_mode") or "generated"),
        },
        "title": str(output.get("title") or _title_for(state, "quiz")),
        "summary": str(output.get("summary") or "根据章节重点生成的测试题。"),
        "payload": {"questions": [item for item in questions if isinstance(item, dict)]},
        "evidence_refs": [],
        "safety_notes": [],
        "next_actions": [],
    }
    materials = dict(state.get("progress_patch_materials")) if isinstance(state.get("progress_patch_materials"), dict) else {}
    materials["quiz"] = quiz_material
    return {
        "progress_patch_materials": materials,
        "generated_materials": materials,
        "final_materials": materials,
        "generated_question_content": quiz_material,
        "final_question_output": quiz_material,
        "personalization_locked_material_types": ["quiz"],
    }


@log_node_runtime("progress_non_quiz_personalization_node")
def progress_non_quiz_personalization_node(state: OverallState) -> OverallState:
    raw = _invoke_progress_llm(state, _progress_personalization_prompt(state))
    data = _load_json_object(raw)
    final_materials = _merge_progress_personalized_materials(state, data)
    quiz_output = state.get("progress_quiz_output") if isinstance(state.get("progress_quiz_output"), dict) else {}
    if quiz_output:
        final_materials["quiz"] = {
            "meta": {"content_type": "quiz", "status": "success", "source": "progress_quiz_storage_node"},
            "title": str(quiz_output.get("title") or _title_for(state, "quiz")),
            "summary": str(quiz_output.get("summary") or "根据章节重点生成的测试题。"),
            "payload": {"questions": quiz_output.get("questions") if isinstance(quiz_output.get("questions"), list) else []},
            "evidence_refs": [],
            "safety_notes": [],
            "next_actions": [],
        }
    update: OverallState = {
        "progress_personalized_materials": final_materials,
        "progress_personalization_raw_output": raw,
        "final_materials": final_materials,
        "personalized_output": {
            "meta": {"status": "success", "pipeline_type": "progress"},
            "learning_stage": state.get("learning_stage") or {},
            "materials": final_materials,
        },
        "final_output": {},
    }
    if isinstance(final_materials.get("lecture"), dict):
        update.update(
            {
                "progress_personalized_lecture_output": final_materials["lecture"],
                "personalized_lecture_output": final_materials["lecture"],
            }
        )
    if isinstance(final_materials.get("practice"), dict):
        update.update(
            {
                "progress_personalized_practice_output": final_materials["practice"],
                "personalized_practice_guide_output": final_materials["practice"],
            }
        )
    if isinstance(final_materials.get("quiz"), dict):
        update["personalized_question_output"] = final_materials["quiz"]
    return update


def _invoke_progress_llm(state: OverallState, prompt: str) -> str:
    model = state.get("_progress_model") or state.get("_generation_model") or state.get("_model") or _default_model()
    response = model.invoke([_human_message(prompt)])
    return str(response.content)


def _default_model() -> Any:
    global _progress_model
    if _progress_model is None:
        from langchain_deepseek import ChatDeepSeek

        _progress_model = ChatDeepSeek(
            model=RagConfig.from_env().deepseek_model,
            extra_body={"thinking": {"type": "disabled"}},
        )
    return _progress_model


def _retrieve_package(state: OverallState, questions: list[Any]) -> RagPackage:
    retriever = state.get("_rag_retriever") or SimpleResourceRetriever()
    package = retriever.retrieve([str(item) for item in questions if str(item).strip()])
    return package if isinstance(package, RagPackage) else RagPackage.model_validate(package)


def _gap_focus_prompt(state: OverallState) -> str:
    return f"""
progress task: gap_focus_analysis
Return JSON only with related_knowledge_gaps, patch_target_points, quiz_relevant_focus_points.
Match learner knowledge gaps to chapter focus. Do not invent facts.

chapter_focus:
{json.dumps(state.get("chapter_focus") or {}, ensure_ascii=False)}

knowledge_gap_documents:
{json.dumps(state.get("knowledge_gap_documents") or {}, ensure_ascii=False)}
""".strip()


def _rag_planner_prompt(state: OverallState) -> str:
    return f"""
progress task: progress_rag_planner
Return JSON only.
Generate two separated query lists:
- progress_patch_rag_queries: based on knowledge gaps + chapter focus.
- progress_quiz_rag_queries: based only on chapter focus.

chapter_focus:
{json.dumps(state.get("chapter_focus") or {}, ensure_ascii=False)}

gap_focus_analysis:
{json.dumps(state.get("gap_focus_analysis") or {}, ensure_ascii=False)}
""".strip()


def _patch_generation_prompt(state: OverallState) -> str:
    return f"""
progress task: progress_patch_generation
Return JSON only with lecture_patches and practice_patches.
Generate short patches only. Each patch should be concise, normally 120-250 Chinese characters.
Do not rewrite the full chapter. Do not add facts not supported by base material or RAG evidence.
Keep patch_id, target_section, related_gap_ids, reason, content, evidence_refs.
All learner-facing text in target_section, reason, and content must be Chinese, except necessary
technical abbreviations such as CNC, G code, and M code. Never place retrieval file names,
file paths, patch IDs, evidence IDs, or RAG metadata inside content.

chapter_focus:
{json.dumps(state.get("chapter_focus") or {}, ensure_ascii=False)}

patch_rag_package:
{json.dumps(state.get("patch_rag_package") or {}, ensure_ascii=False)}

base_materials:
{json.dumps(state.get("chapter_base_materials") or {}, ensure_ascii=False)}
""".strip()


def _quiz_generation_prompt(state: OverallState) -> str:
    return f"""
progress task: progress_quiz_generation
Return JSON only with title, summary, questions.
Generate quiz from chapter focus, quiz RAG, reference examples, and difficulty policy.
Do not personalize language here. Include knowledge_points and core_exam_points for every question.
All learner-facing text, including title, summary, stems, options, explanations, knowledge-point
names, and core exam points, must be Chinese except necessary technical abbreviations.

chapter_focus:
{json.dumps(state.get("chapter_focus") or {}, ensure_ascii=False)}

reference_quiz:
{json.dumps(state.get("reference_quiz") or {}, ensure_ascii=False)}

quiz_rag_package:
{json.dumps(state.get("quiz_rag_package") or {}, ensure_ascii=False)}

quiz_difficulty_policy:
{json.dumps(state.get("quiz_difficulty_policy") or {}, ensure_ascii=False)}
""".strip()


def _progress_personalization_prompt(state: OverallState) -> str:
    patch_materials = _student_facing_patch_materials(state.get("progress_patch_materials"))
    base_materials = _student_facing_base_materials(state.get("chapter_base_materials"))
    return f"""
progress task: progress_personalization
Return JSON only. Personalize non-quiz materials only.
Combine base chapter material and visible patches, but do not fully hide patch structure.
Use profile.md only to adjust language, order, and guidance. Do not add new facts.
Rewrite base_content as student-facing chapter material while preserving its supported facts.
All learner-facing text must be Chinese except necessary technical abbreviations such as CNC,
G code, and M code.
Remove authoring notes and implementation-facing text, including references to prompts, nodes,
files, generators, artificial reference drafts, or personalization instructions.
Do not expose internal workflow descriptions to the learner.
Do not place patch IDs, reason fields, evidence IDs, retrieval file names, or file paths inside
base_content, knowledge-gap patch content, summaries, or learning guidance.
Expected top-level keys may include lecture and practice. Each material must contain title,
summary, base_content, knowledge_gap_patches, and learning_guidance.

profile_md:
{state.get("profile_md_content") or ""}

progress_patch_materials:
{json.dumps(patch_materials, ensure_ascii=False)}

base_materials:
{json.dumps(base_materials, ensure_ascii=False)}
""".strip()


def _fallback_gap_focus_analysis(state: OverallState) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    gaps = ((state.get("knowledge_gap_documents") or {}).get("json") or {}).get("gaps") or []
    focus_items = (state.get("chapter_focus") or {}).get("focus_items") or []
    first_gap = gaps[0] if gaps and isinstance(gaps[0], dict) else {}
    lecture_focus = _first_focus(focus_items, "lecture")
    quiz_focus = _first_focus(focus_items, "quiz")
    related = [
        {
            "gap_id": str(first_gap.get("gap_id") or "gap_auto"),
            "concept": str(first_gap.get("concept") or "章节知识点"),
            "matched_focus_ids": [str(lecture_focus.get("id") or "")],
            "priority": str(first_gap.get("severity") or "medium"),
            "reason": "根据当前未掌握知识点与章节重点建立关联。",
        }
    ]
    patch_targets = [
        {
            "target_id": "patch_auto",
            "material_type": "lecture",
            "focus_id": str(lecture_focus.get("id") or ""),
            "gap_ids": [related[0]["gap_id"]],
            "query_hint": " ".join(_focus_keywords(lecture_focus)),
        }
    ]
    quiz_points = [{"focus_id": str(quiz_focus.get("id") or ""), "query_hint": " ".join(_focus_keywords(quiz_focus))}]
    return related, patch_targets, quiz_points


def _fallback_patch_queries(state: OverallState) -> list[str]:
    queries = []
    for item in state.get("patch_target_points") or []:
        if isinstance(item, dict) and str(item.get("query_hint") or "").strip():
            queries.append(str(item["query_hint"]).strip())
    return queries or _focus_queries(state, category="lecture") or _focus_queries(state)


def _focus_queries(state: OverallState, *, category: str | None = None) -> list[str]:
    focus_items = (state.get("chapter_focus") or {}).get("focus_items") or []
    queries: list[str] = []
    for item in focus_items:
        if not isinstance(item, dict):
            continue
        if category and str(item.get("category") or "") != category:
            continue
        queries.extend(_focus_keywords(item))
    return queries


def _fallback_lecture_patches(state: OverallState) -> list[dict[str, Any]]:
    evidence = (state.get("patch_rag_package") or {}).get("evidence") or []
    text = str(evidence[0].get("text") or "") if evidence and isinstance(evidence[0], dict) else ""
    return [
        {
            "patch_id": "patch_auto",
            "target_section": (state.get("chapter_focus") or {}).get("summary") or "章节重点",
            "related_gap_ids": [item.get("gap_id") for item in state.get("related_knowledge_gaps") or [] if isinstance(item, dict)],
            "reason": "根据相关知识漏洞和检索依据生成补充内容。",
            "content": text[:300] or "请结合章节基础讲义复习这一知识重点。",
            "evidence_refs": ["patch_rag:0"] if text else [],
        }
    ]


def _fallback_quiz_questions(state: OverallState) -> list[dict[str, Any]]:
    focus = (state.get("chapter_focus") or {}).get("summary") or "章节重点"
    return [
        {
            "stem": f"下列哪项表述最符合“{focus}”？",
            "options": ["符合章节重点的表述", "与本章无关的操作", "未经验证的说法", "以上均不正确"],
            "answer": "A",
            "explanation": "本题根据章节重点和已有依据生成。",
            "difficulty": (state.get("quiz_difficulty_policy") or {}).get("target_difficulty") or "easy",
            "knowledge_points": [
                {
                    "id": f"{state.get('course_id')}.{state.get('chapter_id')}.focus",
                    "name": str(focus),
                    "chapter_id": str(state.get("chapter_id") or ""),
                    "weight": 1.0,
                }
            ],
            "core_exam_points": [str(focus)],
        }
    ]


def _quiz_strategy_for_state(state: OverallState) -> str:
    policy = _chapter_quiz_policy(state)
    mode = str(policy.get("mode") or "").strip()
    if mode in {"select_from_bank", "select_from_course_resource"}:
        return "select_from_course_resource"
    if mode in {"generate", "generated"}:
        return "generate"
    major = _chapter_major(state.get("chapter_id"))
    return "select_from_course_resource" if major in {4, 5} else "generate"


def _chapter_quiz_policy(state: OverallState) -> dict[str, Any]:
    manifest = state.get("chapter_manifest") if isinstance(state.get("chapter_manifest"), dict) else {}
    policy = manifest.get("quiz_policy")
    return dict(policy) if isinstance(policy, dict) else {}


def _chapter_major(chapter_id: Any) -> int | None:
    raw = str(chapter_id or "").split(".", 1)[0]
    try:
        return int(raw)
    except ValueError:
        return None


def _question_bank_from_state(state: OverallState) -> list[dict[str, Any]]:
    bank: list[dict[str, Any]] = []
    seen: set[str] = set()
    reference_quiz = state.get("reference_quiz") if isinstance(state.get("reference_quiz"), dict) else {}
    _extend_question_bank(bank, seen, reference_quiz, source_path=reference_quiz.get("path"), state=state)

    bundle = state.get("course_resource_bundle") if isinstance(state.get("course_resource_bundle"), dict) else {}
    assets = bundle.get("assets") if isinstance(bundle.get("assets"), dict) else {}
    reference_asset = (assets.get("reference_quiz") or {}).get("questions") if isinstance(assets.get("reference_quiz"), dict) else {}
    if isinstance(reference_asset, dict):
        _extend_question_bank(
            bank,
            seen,
            _read_json_file(reference_asset.get("path")),
            source_path=reference_asset.get("path"),
            state=state,
        )

    operation_tasks = assets.get("operation_tasks") if isinstance(assets.get("operation_tasks"), list) else []
    for task in operation_tasks:
        if not isinstance(task, dict):
            continue
        reference = task.get("reference_quiz") if isinstance(task.get("reference_quiz"), dict) else {}
        if not reference:
            continue
        extra = {
            "task_id": str(task.get("task_id") or ""),
            "workpiece_id": str(task.get("workpiece_id") or ""),
        }
        _extend_question_bank(
            bank,
            seen,
            _read_json_file(reference.get("path")),
            source_path=reference.get("path"),
            state=state,
            extra=extra,
        )
    return bank


def _extend_question_bank(
    bank: list[dict[str, Any]],
    seen: set[str],
    payload: dict[str, Any],
    *,
    source_path: Any,
    state: OverallState,
    extra: dict[str, Any] | None = None,
) -> None:
    for question in _questions_from_payload(payload):
        item = dict(question)
        source_question_id = str(item.get("question_id") or item.get("id") or "")
        item.setdefault("question_id", source_question_id or f"course_resource_q_{len(bank) + 1:03d}")
        dedupe_key = str(item.get("question_id") or item.get("stem") or item.get("question_text") or "")
        if not dedupe_key or dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        item.setdefault("source_question_id", source_question_id or str(item["question_id"]))
        item["question_source"] = "course_resources"
        if source_path:
            item["source_path"] = str(source_path)
        if extra:
            item.update({key: value for key, value in extra.items() if value})
        bank.extend(_normalize_progress_questions([item], state))


def _questions_from_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("questions", "items"):
        value = payload.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
    return []


def _question_count_for_selection(state: OverallState, available_count: int) -> int:
    policy = _chapter_quiz_policy(state)
    raw_count = policy.get("question_count") or policy.get("count")
    try:
        count = int(raw_count)
    except (TypeError, ValueError):
        count = min(10, available_count)
    if available_count <= 0:
        return 0
    return min(max(count, 1), available_count)


def _select_course_resource_questions(
    questions: list[dict[str, Any]],
    policy: dict[str, Any],
    question_count: int,
    state: OverallState,
) -> list[dict[str, Any]]:
    if question_count <= 0:
        return []
    groups: dict[str, list[dict[str, Any]]] = {"easy": [], "normal": [], "hard": []}
    for question in questions:
        groups[_difficulty_key(question.get("difficulty"))].append(question)
    priority = _difficulty_priority(policy.get("target_difficulty"))
    quotas = _selection_quotas(groups, policy, question_count, priority)
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for difficulty in priority:
        for question in groups.get(difficulty, [])[: quotas.get(difficulty, 0)]:
            _append_selected_question(selected, used, question, state)
    if len(selected) < question_count:
        for difficulty in priority:
            for question in groups.get(difficulty, []):
                if len(selected) >= question_count:
                    break
                _append_selected_question(selected, used, question, state)
    return selected[:question_count]


def _selection_quotas(
    groups: dict[str, list[dict[str, Any]]],
    policy: dict[str, Any],
    question_count: int,
    priority: list[str],
) -> dict[str, int]:
    available = [key for key in priority if groups.get(key)]
    quotas = {key: 0 for key in groups}
    remaining = question_count
    if question_count >= len(available):
        for key in available:
            quotas[key] = 1
        remaining -= len(available)
    if remaining <= 0:
        return quotas
    ratios = {
        "easy": _coerce_weight(policy.get("easy_ratio"), default=0.3),
        "normal": _coerce_weight(policy.get("normal_ratio"), default=0.5),
        "hard": _coerce_weight(policy.get("hard_ratio"), default=0.2),
    }
    remainders: list[tuple[float, str]] = []
    for key in priority:
        target = ratios[key] * remaining
        add = int(target)
        quotas[key] += add
        remainders.append((target - add, key))
    assigned = sum(quotas.values())
    for _fraction, key in sorted(remainders, reverse=True):
        if assigned >= question_count:
            break
        quotas[key] += 1
        assigned += 1
    return quotas


def _append_selected_question(
    selected: list[dict[str, Any]],
    used: set[str],
    question: dict[str, Any],
    state: OverallState,
) -> None:
    key = _question_identifier(question)
    if key in used:
        return
    used.add(key)
    item = dict(question)
    item["question_source"] = "course_resources"
    selected.extend(_normalize_progress_questions([item], state))


def _question_identifier(question: dict[str, Any]) -> str:
    return str(question.get("question_id") or question.get("id") or question.get("stem") or question.get("question_text") or "")


def _difficulty_priority(value: Any) -> list[str]:
    target = _difficulty_key(value)
    if target == "hard":
        return ["hard", "normal", "easy"]
    if target == "easy":
        return ["easy", "normal", "hard"]
    return ["normal", "easy", "hard"]


def _difficulty_key(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"hard", "difficult", "advanced", "高", "困难", "较难", "提升"}:
        return "hard"
    if normalized in {"easy", "beginner", "basic", "低", "简单", "基础"}:
        return "easy"
    return "normal"


def _fallback_personalized_materials(state: OverallState) -> dict[str, Any]:
    materials = state.get("progress_patch_materials") if isinstance(state.get("progress_patch_materials"), dict) else {}
    result: dict[str, Any] = {}
    for key, material in materials.items():
        if not isinstance(material, dict):
            continue
        payload = material.get("payload") if isinstance(material.get("payload"), dict) else {}
        result[key] = {
            "title": material.get("title") or _title_for(state, key),
            "summary": material.get("summary") or "",
            "base_content": payload.get("base_content") or "",
            "knowledge_gap_patches": payload.get("knowledge_gap_patches") or [],
            "learning_guidance": "已根据学习画像调整表达方式，知识内容仍以章节基础讲义和补充内容为依据。",
        }
    return result


def _merge_progress_personalized_materials(state: OverallState, data: dict[str, Any]) -> dict[str, Any]:
    fallback = _fallback_personalized_materials(state)
    raw_materials = data.get("materials") if isinstance(data.get("materials"), dict) else data
    if not isinstance(raw_materials, dict):
        raw_materials = {}
    result = {}
    for key, fallback_material in fallback.items():
        llm_material = raw_materials.get(key) if isinstance(raw_materials.get(key), dict) else {}
        merged = dict(fallback_material)
        for field in ("title", "summary", "learning_guidance"):
            value = llm_material.get(field)
            if value:
                merged[field] = value
        if llm_material.get("base_content"):
            merged["base_content"] = llm_material["base_content"]
        if llm_material.get("knowledge_gap_patches"):
            merged["knowledge_gap_patches"] = llm_material["knowledge_gap_patches"]
        if not merged.get("base_content"):
            merged["base_content"] = fallback_material.get("base_content") or ""
        if not merged.get("knowledge_gap_patches"):
            merged["knowledge_gap_patches"] = fallback_material.get("knowledge_gap_patches") or []
        merged["title"] = _student_facing_title(str(merged.get("title") or ""), state, key)
        if not _contains_chinese(str(merged.get("summary") or "")):
            merged["summary"] = _summary_for(key)
        if not _contains_chinese(str(merged.get("learning_guidance") or "")):
            merged["learning_guidance"] = fallback_material.get("learning_guidance") or "请按照章节顺序完成学习。"
        merged["base_content"] = _student_facing_markdown(str(merged.get("base_content") or ""))
        result[key] = merged
    return result


def _student_facing_base_materials(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        result[str(key)] = _student_facing_markdown(item) if isinstance(item, str) else item
    return result


def _student_facing_patch_materials(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(item, dict):
            continue
        material = dict(item)
        payload = dict(material.get("payload")) if isinstance(material.get("payload"), dict) else {}
        payload["base_content"] = _student_facing_markdown(str(payload.get("base_content") or ""))
        material["payload"] = payload
        result[str(key)] = material
    return result


def _student_facing_markdown(content: str) -> str:
    lines = str(content or "").replace("\r\n", "\n").split("\n")
    result: list[str] = []
    skipped_heading_level: int | None = None
    for line in lines:
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if skipped_heading_level is not None:
            if not heading or len(heading.group(1)) > skipped_heading_level:
                continue
            skipped_heading_level = None
        if heading and _is_internal_authoring_heading(heading.group(2)):
            skipped_heading_level = len(heading.group(1))
            continue
        if _is_internal_authoring_line(line):
            continue
        result.append(line.rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(result)).strip()


def _is_internal_authoring_heading(value: str) -> bool:
    normalized = re.sub(r"[`*_\s]", "", str(value)).lower()
    return any(
        marker in normalized
        for marker in ("个性化融合建议", "内部说明", "编写说明", "生成说明", "authoringnotes")
    )


def _is_internal_authoring_line(value: str) -> bool:
    normalized = re.sub(r"[`*_\s]", "", str(value)).lower()
    if re.match(r"^\s*(?:[-*]\s*)?(?:patch\s*id|reason|evidence(?:_refs)?|source_file)\s*:", str(value), re.I):
        return True
    return any(
        marker in normalized
        for marker in (
            "人工参考讲义",
            "personalization_node",
            "生成节点使用本讲义",
            "提供稳定的高质量底稿",
            "implementation-facing",
            "检索文件",
            "evidencerefs",
            "sourcefile",
        )
    )


def _student_facing_title(value: str, state: OverallState, kind: str) -> str:
    title = str(value or "").strip()
    replacements = {"lecture": "讲义", "practice": "实训资料", "quiz": "测试题"}
    for source, target in replacements.items():
        title = re.sub(rf"\b{source}\b", target, title, flags=re.I)
    return title if _contains_chinese(title) else _title_for(state, kind)


def _contains_chinese(value: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", str(value)))


def _summary_for(kind: str) -> str:
    return {
        "lecture": "本讲义由章节基础内容和针对当前知识漏洞的补充内容组成。",
        "practice": "本实训资料由章节基础内容和针对当前知识漏洞的补充内容组成。",
    }.get(kind, "本资料根据当前章节内容生成。")


def _normalize_progress_questions(questions: list[dict[str, Any]], state: OverallState) -> list[dict[str, Any]]:
    normalized = []
    for index, question in enumerate(questions, start=1):
        item = dict(question)
        item.setdefault("question_id", f"q_{state.get('chapter_id')}_{index:03d}".replace(".", "_"))
        item["knowledge_points"] = _normalize_knowledge_points(item.get("knowledge_points"), state)
        item["core_exam_points"] = _clean_string_list(item.get("core_exam_points")) or [
            str((state.get("chapter_focus") or {}).get("summary") or state.get("chapter_id") or "")
        ]
        normalized.append(item)
    return normalized


def _normalize_knowledge_points(value: Any, state: OverallState) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        value = []
    result = []
    for index, item in enumerate(value, start=1):
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("id") or "").strip()
            point_id = str(item.get("id") or "").strip() or _knowledge_point_id(name, state, index)
            result.append(
                {
                    "id": point_id,
                    "name": name or point_id,
                    "chapter_id": str(item.get("chapter_id") or state.get("chapter_id") or ""),
                    "weight": _coerce_weight(item.get("weight"), default=1.0 / max(len(value), 1)),
                }
            )
        else:
            name = str(item).strip()
            if name:
                result.append(
                    {
                        "id": _knowledge_point_id(name, state, index),
                        "name": name,
                        "chapter_id": str(state.get("chapter_id") or ""),
                        "weight": 1.0 / max(len(value), 1),
                    }
                )
    if result:
        return result
    focus = str((state.get("chapter_focus") or {}).get("summary") or state.get("chapter_id") or "chapter_focus")
    return [{"id": _knowledge_point_id(focus, state, 1), "name": focus, "chapter_id": str(state.get("chapter_id") or ""), "weight": 1.0}]


def _knowledge_point_id(name: str, state: OverallState, index: int) -> str:
    base = safe_segment(str(name).lower()) or f"point_{index}"
    return f"{safe_segment(str(state.get('course_id') or 'course'))}.{safe_segment(str(state.get('chapter_id') or 'chapter'))}.{base}"


def _coerce_weight(value: Any, *, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return min(max(parsed, 0.0), 1.0)


def _save_progress_markdown(state: OverallState, output: dict[str, Any], *, content_type: str) -> dict[str, Any]:
    artifact_type = "practice_guide" if content_type == "practice" else content_type
    return save_generated_artifact(
        user_id=str(state.get("user_id") or "default_user"),
        request_id=str(state.get("request_id") or ""),
        artifact_type=artifact_type,
        title=str(output.get("title") or artifact_type),
        markdown_content=_markdown_for_progress_output(output),
        export_formats=[],
        metadata={
            "course_id": str(state.get("course_id") or ""),
            "chapter_id": str(state.get("chapter_id") or ""),
            "content_type": content_type,
            "source": "progress_non_quiz_personalization_node",
        },
        storage_root=state.get("_storage_root"),
    )


def _markdown_for_progress_output(output: dict[str, Any]) -> str:
    lines = [f"# {output.get('title') or '个性化学习资料'}", ""]
    summary = str(output.get("summary") or "")
    if summary:
        lines.extend([summary, ""])
    base = str(output.get("base_content") or "")
    if base:
        lines.extend(["## 章节基础讲义", "", base, ""])
    patches = output.get("knowledge_gap_patches")
    if isinstance(patches, list) and patches:
        lines.extend(["## 知识漏洞补充", ""])
        for index, patch in enumerate(patches, start=1):
            if not isinstance(patch, dict):
                continue
            target_section = str(patch.get("target_section") or "").strip()
            heading = target_section if _contains_chinese(target_section) else f"知识点补充 {index}"
            content = _student_facing_markdown(str(patch.get("content") or ""))
            lines.extend(
                [
                    f"### {heading}",
                    "",
                    content,
                    "",
                ]
            )
    guidance = output.get("learning_guidance")
    if guidance:
        lines.extend(["## 个性化学习建议", "", str(guidance), ""])
    return "\n".join(lines).strip() + "\n"


def _resource_paths_from_assets(assets: dict[str, Any]) -> dict[str, str]:
    paths: dict[str, str] = {}
    for group, value in assets.items():
        if isinstance(value, dict):
            for key, ref in value.items():
                if isinstance(ref, dict) and ref.get("path"):
                    paths[f"{group}.{key}"] = str(ref["path"])
        elif isinstance(value, list):
            for index, item in enumerate(value):
                if isinstance(item, dict):
                    for key, ref in item.items():
                        if isinstance(ref, dict) and ref.get("path"):
                            paths[f"{group}.{index}.{key}"] = str(ref["path"])
    return paths


def _read_asset_content(asset: Any) -> str:
    if not isinstance(asset, dict) or not asset.get("path") or not asset.get("exists", True):
        return ""
    path = Path(str(asset["path"]))
    try:
        return path.read_text(encoding="utf-8") if path.exists() and path.is_file() else ""
    except OSError:
        return ""


def _read_json_file(path_value: Any) -> dict[str, Any]:
    try:
        path = Path(str(path_value))
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read_text_file(path_value: Any) -> str:
    try:
        path = Path(str(path_value))
        return path.read_text(encoding="utf-8") if path.exists() else ""
    except OSError:
        return ""


def _read_jsonl_file(path_value: Any) -> list[dict[str, Any]]:
    path = Path(str(path_value))
    if not path.exists():
        return []
    events = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                value = json.loads(line)
                if isinstance(value, dict):
                    events.append(value)
    except (OSError, json.JSONDecodeError):
        return events
    return events


def _load_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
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


def _human_message(content: str) -> Any:
    try:
        from langchain.messages import HumanMessage
    except ModuleNotFoundError:
        from langchain_core.messages import HumanMessage
    return HumanMessage(content)


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _clean_string_list(value: Any) -> list[str]:
    return [str(item).strip() for item in value if str(item).strip()] if isinstance(value, list) else []


def _without_query_overlap(primary: list[str], excluded: list[str]) -> list[str]:
    excluded_normalized = {_normalize_query_for_compare(item) for item in excluded}
    result = []
    seen = set()
    for item in primary:
        query = str(item).strip()
        normalized = _normalize_query_for_compare(query)
        if not query or normalized in excluded_normalized or normalized in seen:
            continue
        result.append(query)
        seen.add(normalized)
    return result


def _normalize_query_for_compare(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).lower()


def _average_metric_score(metrics: Any) -> float:
    scores = []
    if isinstance(metrics, dict):
        for value in metrics.values():
            score = _normalized_metric_score(value)
            if score is not None:
                scores.append(score)
    elif isinstance(metrics, list):
        for item in metrics:
            if isinstance(item, dict):
                raw = item.get("score", item.get("value"))
            else:
                raw = item
            score = _normalized_metric_score(raw)
            if score is not None:
                scores.append(score)
    observed_scores = [score for score in scores if score > 0.0]
    if observed_scores:
        scores = observed_scores
    return round(sum(scores) / len(scores), 4) if scores else 0.5


def _normalized_metric_score(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if parsed > 1.0:
        parsed = parsed / 100.0
    return min(max(parsed, 0.0), 1.0)


def _first_focus(focus_items: list[Any], category: str) -> dict[str, Any]:
    for item in focus_items:
        if isinstance(item, dict) and str(item.get("category") or "") == category:
            return item
    return next((item for item in focus_items if isinstance(item, dict)), {})


def _focus_keywords(focus_item: dict[str, Any]) -> list[str]:
    keywords = focus_item.get("rag_keywords")
    if isinstance(keywords, list):
        return [str(item).strip() for item in keywords if str(item).strip()]
    return [str(focus_item.get("description") or focus_item.get("name") or "").strip()]


def _title_for(state: OverallState, kind: str) -> str:
    stage = state.get("learning_stage") if isinstance(state.get("learning_stage"), dict) else {}
    chapter_title = str(stage.get("chapter_title") or (state.get("chapter_manifest") or {}).get("title") or state.get("chapter_id") or "")
    kind_title = {"lecture": "讲义", "practice": "实训资料", "quiz": "测试题"}.get(kind, "学习资料")
    return f"{chapter_title}{kind_title}".strip()
