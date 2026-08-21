from __future__ import annotations

import json
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from typing import Any


STAGE_PROMPTS_PATH = Path(__file__).resolve().parent / "stage_prompts.json"


def load_course_stages(course_id: str) -> dict[str, Any]:
    course = _course(course_id)
    chapters = list(course["chapters"].values())
    chapters.sort(key=lambda item: int(item.get("chapter_order") or 0))
    return {
        "course_id": course["course_id"],
        "course_title": course["course_title"],
        "default_chapter_id": course["default_chapter_id"],
        "chapters": [deepcopy(item) for item in chapters],
    }


def load_stage_prompt(course_id: str, chapter_id: str | None = None, *, content_type: str = "lecture") -> dict[str, Any]:
    course = _course(course_id)
    selected_chapter_id = chapter_id or course["default_chapter_id"]
    chapter = course["chapters"].get(selected_chapter_id)
    if not isinstance(chapter, dict):
        raise KeyError(f"unknown chapter_id for course {course_id}: {selected_chapter_id}")
    materials = _materials_for_chapter(course_id, selected_chapter_id, chapter)
    material = materials.get(content_type)
    if not isinstance(material, dict):
        raise KeyError(f"unknown content_type for chapter {course_id}/{selected_chapter_id}: {content_type}")
    stage_generation_prompts = {
        kind: str(material["task"]).strip()
        for kind, material in materials.items()
        if kind in {"lecture", "practice", "quiz", "qa"} and str(material.get("task") or "").strip()
    }
    result = {
        "course_id": course["course_id"],
        "course_title": course["course_title"],
        "chapter_id": chapter["chapter_id"],
        "chapter_title": chapter["chapter_title"],
        "chapter_order": chapter["chapter_order"],
        "next_chapter_id": chapter["next_chapter_id"],
        "materials": deepcopy(materials),
        "stage_generation_prompts": stage_generation_prompts,
        "lecture_generation_prompt": stage_generation_prompts.get("lecture", ""),
        "practice_generation_prompt": stage_generation_prompts.get("practice", ""),
        "quiz_generation_prompt": stage_generation_prompts.get("quiz", ""),
        "qa_generation_prompt": stage_generation_prompts.get("qa", ""),
        "content_type": material["content_type"],
        "task": material["task"],
        "rag_questions": deepcopy(material["rag_questions"]),
    }
    return result


def next_stage_id(course_id: str, current_chapter_id: str) -> str | None:
    prompt = load_stage_prompt(course_id, current_chapter_id)
    value = prompt.get("next_chapter_id")
    return str(value) if value else None


def _course(course_id: str) -> dict[str, Any]:
    data = _load_config()
    courses = data.get("courses")
    if not isinstance(courses, dict):
        raise ValueError("stage_prompts.json must contain a courses object")
    course = courses.get(course_id)
    if not isinstance(course, dict):
        raise KeyError(f"unknown course_id: {course_id}")
    _validate_course(course_id, course)
    return course


@lru_cache(maxsize=1)
def _load_config() -> dict[str, Any]:
    return json.loads(STAGE_PROMPTS_PATH.read_text(encoding="utf-8"))


def _validate_course(course_id: str, course: dict[str, Any]) -> None:
    required_course_keys = {"course_id", "course_title", "default_chapter_id", "chapters"}
    missing_course_keys = required_course_keys - course.keys()
    if missing_course_keys:
        raise ValueError(f"course {course_id} missing keys: {sorted(missing_course_keys)}")
    if course["course_id"] != course_id:
        raise ValueError(f"course key {course_id} does not match course_id {course['course_id']}")
    chapters = course.get("chapters")
    if not isinstance(chapters, dict) or not chapters:
        raise ValueError(f"course {course_id} must define chapters")
    if course["default_chapter_id"] not in chapters:
        raise ValueError(f"course {course_id} default_chapter_id is not in chapters")
    for chapter_id, chapter in chapters.items():
        _validate_chapter(course_id, chapter_id, chapter)


def _validate_chapter(course_id: str, chapter_id: str, chapter: Any) -> None:
    if not isinstance(chapter, dict):
        raise ValueError(f"chapter {course_id}/{chapter_id} must be an object")
    required_chapter_keys = {
        "chapter_id",
        "chapter_title",
        "chapter_order",
        "next_chapter_id",
        "materials",
    }
    missing_chapter_keys = required_chapter_keys - chapter.keys()
    if missing_chapter_keys:
        raise ValueError(f"chapter {course_id}/{chapter_id} missing keys: {sorted(missing_chapter_keys)}")
    if chapter["chapter_id"] != chapter_id:
        raise ValueError(f"chapter key {chapter_id} does not match chapter_id {chapter['chapter_id']}")
    materials = chapter["materials"]
    if not isinstance(materials, dict):
        raise ValueError(f"chapter {course_id}/{chapter_id} materials must be an object")
    for content_type in ("lecture", "practice", "quiz"):
        material = materials.get(content_type)
        if not isinstance(material, dict):
            raise ValueError(f"chapter {course_id}/{chapter_id} missing {content_type} material")
        _validate_material(course_id, chapter_id, content_type, material)
    qa_material = materials.get("qa")
    if isinstance(qa_material, dict):
        _validate_material(course_id, chapter_id, "qa", qa_material)


def _validate_material(course_id: str, chapter_id: str, content_type: str, material: dict[str, Any]) -> None:
    required_material_keys = {"content_type", "task", "rag_questions"}
    missing_material_keys = required_material_keys - material.keys()
    if missing_material_keys:
        raise ValueError(
            f"chapter {course_id}/{chapter_id}/{content_type} missing keys: {sorted(missing_material_keys)}"
        )
    if material["content_type"] != content_type:
        raise ValueError(f"chapter {course_id}/{chapter_id}/{content_type} has mismatched content_type")
    if material["content_type"] not in {"lecture", "practice", "quiz", "qa"}:
        raise ValueError(f"chapter {course_id}/{chapter_id}/{content_type} has unsupported content_type")
    if not isinstance(material["rag_questions"], list) or not material["rag_questions"]:
        raise ValueError(f"chapter {course_id}/{chapter_id}/{content_type} must define rag_questions")


def _materials_for_chapter(course_id: str, chapter_id: str, chapter: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_materials = chapter.get("materials")
    if not isinstance(raw_materials, dict):
        raise ValueError(f"chapter {course_id}/{chapter_id} must define materials")
    return deepcopy(raw_materials)
