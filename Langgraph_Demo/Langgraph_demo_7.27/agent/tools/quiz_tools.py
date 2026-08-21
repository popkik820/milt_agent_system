from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.learning_archive.manager import LearningArchiveManager


def save_quiz_items(
    *,
    artifact_id: str,
    user_id: str,
    items: list[dict[str, Any]],
    storage_root: str | Path | None = None,
) -> dict[str, Any]:
    return LearningArchiveManager(storage_root).save_quiz_items(
        artifact_id=artifact_id,
        user_id=user_id,
        items=items,
    )


def save_quiz_attempt(
    *,
    user_id: str,
    artifact_id: str,
    answers: list[dict[str, Any]],
    storage_root: str | Path | None = None,
) -> dict[str, Any]:
    return LearningArchiveManager(storage_root).save_quiz_attempt(
        user_id=user_id,
        artifact_id=artifact_id,
        answers=answers,
    )
