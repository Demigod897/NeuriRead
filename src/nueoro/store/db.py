"""SQLite storage and adaptation cache (design §4.6; R9.2, R13, R14.1).

Synchronous sqlite3 in WAL mode behind a lock: every call is short, so the async pipeline can use
it directly. Migrations are applied on open, tracked with PRAGMA user_version.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nueoro.models import SCHEMA_VERSION, Section, SectionAdaptation

MIGRATIONS = [
    """
    CREATE TABLE documents (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        filename TEXT NOT NULL,
        format TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'parsed',
        error TEXT,
        training_opt_in INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    );
    CREATE TABLE sections (
        document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        id TEXT NOT NULL,
        "order" INTEGER NOT NULL,
        heading TEXT NOT NULL,
        level INTEGER NOT NULL,
        section_json TEXT NOT NULL,
        text_hash TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        PRIMARY KEY (document_id, id)
    );
    CREATE TABLE adaptations (
        cache_key TEXT PRIMARY KEY,
        section_text_hash TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_versions TEXT NOT NULL,
        schema_version TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        validation_json TEXT NOT NULL,
        flagged INTEGER NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE section_adaptations (
        document_id TEXT NOT NULL,
        section_id TEXT NOT NULL,
        cache_key TEXT NOT NULL REFERENCES adaptations(cache_key),
        PRIMARY KEY (document_id, section_id),
        FOREIGN KEY (document_id, section_id) REFERENCES sections(document_id, id)
            ON DELETE CASCADE
    );
    CREATE TABLE llm_calls (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id TEXT,
        section_id TEXT,
        kind TEXT NOT NULL,
        model TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        attempt INTEGER NOT NULL,
        tokens_in INTEGER NOT NULL,
        tokens_out INTEGER NOT NULL,
        latency_ms INTEGER NOT NULL,
        passed INTEGER NOT NULL,
        errors_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE INDEX llm_calls_doc ON llm_calls(document_id);
    """,
]

SECTION_DONE = ("done", "done_with_flags")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def section_text_hash(section: Section) -> str:
    """Hash of everything the prompts see for a section (heading, sentences, key terms)."""
    payload = {
        "heading": section.heading,
        "sentences": [[s.id, s.text] for s in section.sentences],
        "key_terms": section.key_terms,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cache_key(
    text_hash: str,
    prompt_versions: dict[str, str],
    model: str,
    schema_version: str = SCHEMA_VERSION,
) -> str:
    """Design §4.5 / R9.2: section text hash + prompt versions + schema version + model."""
    raw = json.dumps([text_hash, sorted(prompt_versions.items()), schema_version, model])
    return hashlib.sha256(raw.encode()).hexdigest()


class Store:
    def __init__(self, db_path: Path | str, uploads_dir: Path | str):
        self.db_path = Path(db_path)
        self.uploads_dir = Path(uploads_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def close(self) -> None:
        self._db.close()

    # ------------------------------------------------------------ plumbing

    def _migrate(self) -> None:
        with self._lock:
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            for i, sql in enumerate(MIGRATIONS[version:], start=version + 1):
                self._db.executescript(f"BEGIN; {sql}; PRAGMA user_version={i}; COMMIT;")

    def _exec(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._db.execute(sql, params)

    def _all(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    # ------------------------------------------------------------ documents

    def upload_dir(self, document_id: str) -> Path:
        return self.uploads_dir / document_id

    def new_document_id(self) -> str:
        return uuid.uuid4().hex[:16]

    def create_document(
        self,
        document_id: str,
        title: str,
        filename: str,
        fmt: str,
        sections: list[Section],
        training_opt_in: bool = False,
    ) -> str:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                self._db.execute(
                    "INSERT INTO documents (id, title, filename, format, status, training_opt_in,"
                    " created_at) VALUES (?, ?, ?, ?, 'parsed', ?, ?)",
                    (document_id, title, filename, fmt, int(training_opt_in), _now()),
                )
                for s in sections:
                    self._db.execute(
                        'INSERT INTO sections (document_id, id, "order", heading, level,'
                        " section_json, text_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            document_id,
                            s.id,
                            s.order,
                            s.heading,
                            s.level,
                            s.model_dump_json(),
                            section_text_hash(s),
                        ),
                    )
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        return document_id

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        row = self._one("SELECT * FROM documents WHERE id = ?", (document_id,))
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._all("SELECT * FROM documents ORDER BY created_at DESC")]

    def set_document_status(self, document_id: str, status: str, error: str | None = None) -> None:
        self._exec(
            "UPDATE documents SET status = ?, error = ? WHERE id = ?", (status, error, document_id)
        )

    def delete_document(self, document_id: str) -> None:
        """Remove the uploaded file, its rows and any adaptation no other section uses (R13.2)."""
        with self._lock:
            keys = [
                r[0]
                for r in self._db.execute(
                    "SELECT cache_key FROM section_adaptations WHERE document_id = ?",
                    (document_id,),
                )
            ]
            self._db.execute("BEGIN")
            try:
                self._db.execute(
                    "DELETE FROM section_adaptations WHERE document_id = ?", (document_id,)
                )
                self._db.execute("DELETE FROM sections WHERE document_id = ?", (document_id,))
                self._db.execute("DELETE FROM llm_calls WHERE document_id = ?", (document_id,))
                self._db.execute("DELETE FROM documents WHERE id = ?", (document_id,))
                for k in keys:
                    self._db.execute(
                        "DELETE FROM adaptations WHERE cache_key = ? AND NOT EXISTS"
                        " (SELECT 1 FROM section_adaptations WHERE cache_key = ?)",
                        (k, k),
                    )
                self._db.execute("COMMIT")
            except Exception:
                self._db.execute("ROLLBACK")
                raise
        shutil.rmtree(self.upload_dir(document_id), ignore_errors=True)

    # ------------------------------------------------------------ sections

    def get_sections(self, document_id: str) -> list[Section]:
        rows = self._all(
            'SELECT section_json FROM sections WHERE document_id = ? ORDER BY "order"',
            (document_id,),
        )
        return [Section.model_validate_json(r[0]) for r in rows]

    def section_statuses(self, document_id: str) -> dict[str, str]:
        rows = self._all(
            'SELECT id, status FROM sections WHERE document_id = ? ORDER BY "order"', (document_id,)
        )
        return {r["id"]: r["status"] for r in rows}

    def set_section_status(self, document_id: str, section_id: str, status: str) -> None:
        self._exec(
            "UPDATE sections SET status = ? WHERE document_id = ? AND id = ?",
            (status, document_id, section_id),
        )

    def reset_interrupted(self) -> int:
        """After a restart, work that was in flight goes back to pending (NFR-3)."""
        with self._lock:
            n = self._db.execute(
                "UPDATE sections SET status = 'pending' WHERE status = 'adapting'"
            ).rowcount
            self._db.execute(
                "UPDATE documents SET status = 'interrupted' WHERE status = 'adapting'"
            )
        return n

    def progress(self, document_id: str) -> dict[str, int]:
        statuses = list(self.section_statuses(document_id).values())
        return {
            "total": len(statuses),
            "done": sum(s in SECTION_DONE for s in statuses),
            "flagged": statuses.count("done_with_flags"),
            "failed": statuses.count("failed"),
            "remaining": sum(s in ("pending", "adapting") for s in statuses),
        }

    # ------------------------------------------------------------ adaptation cache

    def get_adaptation(self, key: str) -> SectionAdaptation | None:
        row = self._one("SELECT payload_json FROM adaptations WHERE cache_key = ?", (key,))
        return SectionAdaptation.model_validate_json(row[0]) if row else None

    def put_adaptation(self, key: str, text_hash: str, adaptation: SectionAdaptation) -> None:
        self._exec(
            "INSERT OR REPLACE INTO adaptations (cache_key, section_text_hash, model,"
            " prompt_versions, schema_version, payload_json, validation_json, flagged, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                text_hash,
                adaptation.model,
                json.dumps(adaptation.prompt_versions),
                adaptation.schema_version,
                adaptation.model_dump_json(),
                adaptation.validation.model_dump_json(),
                int(adaptation.flagged),
                _now(),
            ),
        )

    def link_adaptation(self, document_id: str, section_id: str, key: str) -> None:
        self._exec(
            "INSERT OR REPLACE INTO section_adaptations (document_id, section_id, cache_key)"
            " VALUES (?, ?, ?)",
            (document_id, section_id, key),
        )

    def section_adaptation(self, document_id: str, section_id: str) -> SectionAdaptation | None:
        row = self._one(
            "SELECT a.payload_json FROM section_adaptations sa JOIN adaptations a"
            " ON a.cache_key = sa.cache_key WHERE sa.document_id = ? AND sa.section_id = ?",
            (document_id, section_id),
        )
        return SectionAdaptation.model_validate_json(row[0]) if row else None

    # ------------------------------------------------------------ call log (R14.1)

    def log_call(
        self,
        *,
        document_id: str | None,
        section_id: str | None,
        kind: str,
        model: str,
        prompt_version: str,
        attempt: int,
        tokens_in: int,
        tokens_out: int,
        latency_ms: int,
        passed: bool,
        errors: list[str],
    ) -> None:
        self._exec(
            "INSERT INTO llm_calls (document_id, section_id, kind, model, prompt_version, attempt,"
            " tokens_in, tokens_out, latency_ms, passed, errors_json, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                document_id,
                section_id,
                kind,
                model,
                prompt_version,
                attempt,
                tokens_in,
                tokens_out,
                latency_ms,
                int(passed),
                json.dumps(errors),
                _now(),
            ),
        )

    def calls(self, document_id: str) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._all(
                "SELECT * FROM llm_calls WHERE document_id = ? ORDER BY id", (document_id,)
            )
        ]

    def token_totals(self, document_id: str) -> tuple[int, int]:
        row = self._one(
            "SELECT COALESCE(SUM(tokens_in), 0), COALESCE(SUM(tokens_out), 0) FROM llm_calls"
            " WHERE document_id = ?",
            (document_id,),
        )
        return int(row[0]), int(row[1])
