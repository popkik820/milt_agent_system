from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.profile.config import ProfileConfig
from agent.profile.markdown_store import ProfileMarkdownStore
from agent.profile.repository import ProfileRepository
from agent.storage_layout import migrate_legacy_storage


class ProfileManager:
    def __init__(self, storage_root: str | Path | None = None) -> None:
        self.config = ProfileConfig.from_root(storage_root)
        migrate_legacy_storage(self.config.storage_root)
        self.repository = ProfileRepository(self.config.db_path)
        self.markdown_store = ProfileMarkdownStore(self.config.profile_dir)

    def load_profile_context(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        background_type: str | None = None,
    ) -> dict[str, Any]:
        user = self.repository.get_or_create_user(
            user_id,
            display_name=display_name,
            background_type=background_type,
        )
        markdown = self.markdown_store.get_or_create(
            user_id,
            display_name=user.get("display_name"),
            background_type=user.get("background_type"),
        )
        return {
            "user_id": user_id,
            "user": user,
            "metrics": self.repository.get_metrics(user_id),
            "knowledge_gaps": self.repository.list_knowledge_gaps(user_id),
            "learning_progress": self.repository.list_learning_progress(user_id),
            "profile_md_ref": str(self.markdown_store.path_for(user_id)),
            "profile_md_content": markdown,
        }

    def apply_update_suggestions(self, user_id: str, request_id: str, suggestions: dict[str, Any]) -> dict[str, Any]:
        self.repository.get_or_create_user(user_id)
        metric_patches = _list_of_dicts(suggestions.get("metric_patches"))
        gap_patches = _list_of_dicts(suggestions.get("knowledge_gap_patches"))
        progress_patches = _list_of_dicts(suggestions.get("progress_patches"))

        applied_metrics = self.repository.update_metrics(user_id, metric_patches)
        applied_gaps = self.repository.upsert_knowledge_gaps(user_id, gap_patches)
        applied_progress = self.repository.upsert_learning_progress(user_id, progress_patches)

        markdown_patch = suggestions.get("markdown_patch")
        markdown_updated = False
        if isinstance(markdown_patch, dict):
            section = str(markdown_patch.get("section") or "").strip()
            content = str(markdown_patch.get("content") or "").strip()
            if section and content:
                self.markdown_store.apply_section_patch(user_id, section, content)
                markdown_updated = True

        event_id = self.repository.record_update_event(
            user_id,
            request_id,
            suggestions,
            accepted=True,
            reason="validated_by_profile_manager",
        )
        return {
            "accepted": True,
            "event_id": event_id,
            "applied_metrics": applied_metrics,
            "applied_knowledge_gaps": applied_gaps,
            "applied_learning_progress": applied_progress,
            "markdown_updated": markdown_updated,
        }


def _list_of_dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]
