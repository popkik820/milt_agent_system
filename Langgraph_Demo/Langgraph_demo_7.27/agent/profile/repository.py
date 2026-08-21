from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4


METRIC_FIELDS = {"theory_score", "safety_score", "operation_score", "programming_score", "confidence"}


class ProfileRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def get_or_create_user(
        self,
        user_id: str,
        *,
        display_name: str | None = None,
        background_type: str | None = None,
    ) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute("SELECT user_id, display_name, background_type FROM users WHERE user_id = ?", (user_id,)).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO users (user_id, display_name, background_type, created_at, updated_at)
                    VALUES (?, ?, ?, datetime('now'), datetime('now'))
                    """,
                    (user_id, display_name or user_id, background_type or ""),
                )
                conn.execute(
                    """
                    INSERT INTO learner_metrics (
                        user_id, theory_score, safety_score, operation_score, programming_score, confidence, updated_at
                    )
                    VALUES (?, 0, 0, 0, 0, 0, datetime('now'))
                    """,
                    (user_id,),
                )
                row = conn.execute("SELECT user_id, display_name, background_type FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row)

    def get_metrics(self, user_id: str) -> dict[str, float]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT theory_score, safety_score, operation_score, programming_score, confidence
                FROM learner_metrics WHERE user_id = ?
                """,
                (user_id,),
            ).fetchone()
        if row is None:
            return {field: 0.0 for field in METRIC_FIELDS}
        return {key: float(row[key] or 0.0) for key in row.keys()}

    def update_metrics(self, user_id: str, patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        applied = []
        metrics = self.get_metrics(user_id)
        with self._connect() as conn:
            for patch in patches:
                field = str(patch.get("field") or "")
                if field not in METRIC_FIELDS:
                    continue
                if "value" in patch:
                    new_value = _clamp_score(patch.get("value"))
                else:
                    delta = _clamp_delta(patch.get("delta", 0))
                    new_value = _clamp_score(metrics.get(field, 0.0) + delta)
                metrics[field] = new_value
                conn.execute(
                    f"UPDATE learner_metrics SET {field} = ?, updated_at = datetime('now') WHERE user_id = ?",
                    (new_value, user_id),
                )
                applied.append({"field": field, "value": new_value, "reason": str(patch.get("reason") or "")})
        return applied

    def upsert_knowledge_gaps(self, user_id: str, patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        applied = []
        with self._connect() as conn:
            for patch in patches:
                concept = str(patch.get("concept") or "").strip()
                evidence = str(patch.get("evidence") or "").strip()
                if not concept or not evidence:
                    continue
                gap_id = str(patch.get("gap_id") or f"gap_{uuid4().hex[:12]}")
                row = {
                    "gap_id": gap_id,
                    "user_id": user_id,
                    "concept": concept,
                    "severity": str(patch.get("severity") or "medium"),
                    "evidence": evidence,
                    "status": str(patch.get("status") or "open"),
                    "source": str(patch.get("source") or "llm_suggestion"),
                }
                conn.execute(
                    """
                    INSERT INTO knowledge_gaps (
                        gap_id, user_id, concept, severity, evidence, status, source, updated_at
                    )
                    VALUES (:gap_id, :user_id, :concept, :severity, :evidence, :status, :source, datetime('now'))
                    ON CONFLICT(gap_id) DO UPDATE SET
                        concept=excluded.concept,
                        severity=excluded.severity,
                        evidence=excluded.evidence,
                        status=excluded.status,
                        source=excluded.source,
                        updated_at=datetime('now')
                    """,
                    row,
                )
                applied.append(row)
        return applied

    def upsert_learning_progress(self, user_id: str, patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        applied = []
        with self._connect() as conn:
            for patch in patches:
                course_id = str(patch.get("course_id") or "").strip()
                chapter_id = str(patch.get("chapter_id") or "").strip()
                if not course_id or not chapter_id:
                    continue
                progress_id = str(patch.get("progress_id") or f"{user_id}_{course_id}_{chapter_id}")
                row = {
                    "progress_id": progress_id,
                    "user_id": user_id,
                    "course_id": course_id,
                    "chapter_id": chapter_id,
                    "status": str(patch.get("status") or "learning"),
                    "completion_rate": _clamp_unit(patch.get("completion_rate", 0.0)),
                }
                conn.execute(
                    """
                    INSERT INTO learning_progress (
                        progress_id, user_id, course_id, chapter_id, status, completion_rate, last_activity_at, updated_at
                    )
                    VALUES (:progress_id, :user_id, :course_id, :chapter_id, :status, :completion_rate, datetime('now'), datetime('now'))
                    ON CONFLICT(progress_id) DO UPDATE SET
                        status=excluded.status,
                        completion_rate=excluded.completion_rate,
                        last_activity_at=datetime('now'),
                        updated_at=datetime('now')
                    """,
                    row,
                )
                applied.append(row)
        return applied

    def list_knowledge_gaps(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT gap_id, concept, severity, evidence, status, source, updated_at
                FROM knowledge_gaps WHERE user_id = ? ORDER BY updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_learning_progress(self, user_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT progress_id, course_id, chapter_id, status, completion_rate, last_activity_at, updated_at
                FROM learning_progress WHERE user_id = ? ORDER BY updated_at DESC
                """,
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def record_update_event(self, user_id: str, request_id: str, payload: dict[str, Any], accepted: bool, reason: str) -> str:
        event_id = f"profile_evt_{uuid4().hex[:12]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO profile_update_events (
                    event_id, user_id, request_id, source_node, update_payload_json, accepted, reason, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, datetime('now'))
                """,
                (
                    event_id,
                    user_id,
                    request_id,
                    str(payload.get("source_node") or "profile_tool"),
                    json.dumps(payload, ensure_ascii=False),
                    1 if accepted else 0,
                    reason,
                ),
            )
        return event_id

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT,
                    background_type TEXT,
                    created_at TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS learner_metrics (
                    user_id TEXT PRIMARY KEY,
                    theory_score REAL,
                    safety_score REAL,
                    operation_score REAL,
                    programming_score REAL,
                    confidence REAL,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS knowledge_gaps (
                    gap_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    concept TEXT,
                    severity TEXT,
                    evidence TEXT,
                    status TEXT,
                    source TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS learning_progress (
                    progress_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    course_id TEXT,
                    chapter_id TEXT,
                    status TEXT,
                    completion_rate REAL,
                    last_activity_at TEXT,
                    updated_at TEXT
                );
                CREATE TABLE IF NOT EXISTS profile_update_events (
                    event_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    request_id TEXT,
                    source_node TEXT,
                    update_payload_json TEXT,
                    accepted INTEGER,
                    reason TEXT,
                    created_at TEXT
                );
                """
            )


def _clamp_score(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    return min(max(parsed, 0.0), 100.0)


def _clamp_delta(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    return min(max(parsed, -5.0), 5.0)


def _clamp_unit(value: Any) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = 0.0
    return min(max(parsed, 0.0), 1.0)
