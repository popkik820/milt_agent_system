from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.profile.manager import ProfileManager


def load_profile_context(
    *,
    user_id: str,
    display_name: str | None = None,
    background_type: str | None = None,
    storage_root: str | Path | None = None,
) -> dict[str, Any]:
    return ProfileManager(storage_root).load_profile_context(
        user_id,
        display_name=display_name,
        background_type=background_type,
    )


def apply_profile_update_suggestions(
    *,
    user_id: str,
    request_id: str,
    suggestions: dict[str, Any],
    storage_root: str | Path | None = None,
) -> dict[str, Any]:
    return ProfileManager(storage_root).apply_update_suggestions(user_id, request_id, suggestions)
