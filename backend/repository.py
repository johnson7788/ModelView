from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from backend.schemas.api import ModelArtifact, ModelRecord, ParseError
from backend.schemas.model_ir import ModelSummary


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class ModelRepository:
    """Small SQLite repository for model metadata and parse state."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.db_path = data_dir / "modelview.sqlite3"

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    format TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    parse_status TEXT NOT NULL CHECK (
                        parse_status IN ('uploaded', 'parsing', 'parsed', 'failed')
                    ),
                    parse_error_json TEXT,
                    summary_json TEXT,
                    artifacts_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_models_created_at
                    ON models(created_at DESC);
                """
            )
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(models)").fetchall()}
            if "artifacts_json" not in columns:
                # Existing V0.1 data directories migrate without losing records.
                conn.execute("ALTER TABLE models ADD COLUMN artifacts_json TEXT")

    @staticmethod
    def _to_record(row: sqlite3.Row) -> ModelRecord:
        parse_error = (
            ParseError.model_validate(json.loads(row["parse_error_json"]))
            if row["parse_error_json"]
            else None
        )
        summary = (
            ModelSummary.model_validate(json.loads(row["summary_json"]))
            if row["summary_json"]
            else None
        )
        artifacts = (
            [ModelArtifact.model_validate(item) for item in json.loads(row["artifacts_json"])]
            if row["artifacts_json"]
            else []
        )
        return ModelRecord(
            id=row["id"],
            name=row["name"],
            version=row["version"],
            format=row["format"],
            original_filename=row["original_filename"],
            file_size=row["file_size"],
            sha256=row["sha256"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            parse_status=row["parse_status"],
            parse_error=parse_error,
            summary=summary,
            artifacts=artifacts,
        )

    def create(self, record: ModelRecord) -> ModelRecord:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO models (
                    id, name, version, format, original_filename, file_size, sha256,
                    created_at, updated_at, parse_status, parse_error_json, summary_json,
                    artifacts_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.name,
                    record.version,
                    record.format,
                    record.original_filename,
                    record.file_size,
                    record.sha256,
                    record.created_at,
                    record.updated_at,
                    record.parse_status,
                    record.parse_error.model_dump_json() if record.parse_error else None,
                    record.summary.model_dump_json() if record.summary else None,
                    json.dumps(
                        [artifact.model_dump() for artifact in record.artifacts],
                        ensure_ascii=False,
                    ),
                ),
            )
        return record

    def get(self, model_id: str) -> ModelRecord | None:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        return self._to_record(row) if row else None

    def list(self) -> list[ModelRecord]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM models ORDER BY created_at DESC, id DESC"
            ).fetchall()
        return [self._to_record(row) for row in rows]

    def set_parse_state(
        self,
        model_id: str,
        status: str,
        parse_error: ParseError | None = None,
        summary: ModelSummary | None = None,
    ) -> ModelRecord | None:
        with self.connection() as conn:
            result = conn.execute(
                """
                UPDATE models
                SET parse_status = ?, parse_error_json = ?, summary_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    parse_error.model_dump_json() if parse_error else None,
                    summary.model_dump_json() if summary else None,
                    utc_now(),
                    model_id,
                ),
            )
        if result.rowcount == 0:
            return None
        return self.get(model_id)

    def delete(self, model_id: str) -> bool:
        with self.connection() as conn:
            result = conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
        return result.rowcount > 0
