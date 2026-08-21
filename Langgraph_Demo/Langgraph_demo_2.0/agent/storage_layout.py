from __future__ import annotations

import shutil
from pathlib import Path


DOC_DIR = "doc"
LEGACY_A_RATING_DOCS_DIR = "A_rating_docs"


def resolve_storage_root(storage_root: str | Path | None = None) -> Path:
    if storage_root is None:
        root = Path(__file__).resolve().parent / "storage" / DOC_DIR
    else:
        root = Path(storage_root)
        if root.name == LEGACY_A_RATING_DOCS_DIR:
            root = root.parent / DOC_DIR
        elif root.name != DOC_DIR:
            root = root / DOC_DIR
    return root.resolve()


def legacy_storage_root_for(storage_root: Path) -> Path:
    return storage_root.parent if storage_root.name in {DOC_DIR, LEGACY_A_RATING_DOCS_DIR} else storage_root


def safe_segment(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"_", "-"} else "_" for char in value)


def user_root(storage_root: Path, user_id: str) -> Path:
    return storage_root / "users" / safe_segment(user_id)


def ensure_within(root: Path, candidate: Path) -> Path:
    resolved_root = root.resolve()
    resolved_candidate = candidate.resolve()
    if resolved_candidate != resolved_root and resolved_root not in resolved_candidate.parents:
        raise ValueError(f"path escapes storage root: {candidate}")
    return resolved_candidate


def migrate_legacy_storage(storage_root: Path) -> None:
    legacy_root = legacy_storage_root_for(storage_root)
    if legacy_root == storage_root:
        return
    storage_root.mkdir(parents=True, exist_ok=True)
    legacy_docs_root = legacy_root / LEGACY_A_RATING_DOCS_DIR
    if legacy_docs_root != storage_root:
        _copy_tree_children_if_missing(legacy_docs_root, storage_root)
    _copy_file_if_missing(legacy_root / "app.db", storage_root / "app.db")
    _copy_profile_markdown_files(legacy_root / "profiles", storage_root)
    _copy_tree_children_if_missing(legacy_root / "artifacts", storage_root / "legacy_artifacts")


def _copy_profile_markdown_files(legacy_profile_dir: Path, storage_root: Path) -> None:
    if not legacy_profile_dir.exists():
        return
    for profile_path in legacy_profile_dir.glob("*.md"):
        user_id = profile_path.stem
        target = user_root(storage_root, user_id) / "profile" / "profile.md"
        _copy_file_if_missing(profile_path, target)


def _copy_tree_children_if_missing(source: Path, target: Path) -> None:
    if not source.exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        destination = target / child.name
        if destination.exists():
            continue
        if child.is_dir():
            shutil.copytree(child, destination)
        elif child.is_file():
            _copy_file_if_missing(child, destination)


def _copy_file_if_missing(source: Path, target: Path) -> None:
    if source.exists() and source.is_file() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
