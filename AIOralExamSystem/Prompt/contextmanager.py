"""Run-scoped context storage with a bounded in-memory cache."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


class ContextManager:
    """Store JSON context by prompt ID and spill the whole cache at 10 MiB."""

    DEFAULT_MAX_MEMORY_BYTES = 10 * 1024 * 1024

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        run_id: str | None = None,
        max_memory_bytes: int = DEFAULT_MAX_MEMORY_BYTES,
    ) -> None:
        if isinstance(max_memory_bytes, bool) or not isinstance(max_memory_bytes, int) or max_memory_bytes < 1:
            raise ValueError("max_memory_bytes must be a positive integer")
        self.run_id = run_id or uuid4().hex
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError("run_id must be nonempty text")
        self.max_memory_bytes = max_memory_bytes
        directory = Path(storage_dir) if storage_dir is not None else Path(tempfile.gettempdir()) / "ai_oral_exam_contexts"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db_path = directory / "contexts.sqlite3"
        self._lock = threading.RLock()
        self._memory: dict[str, tuple[bytes, int | None, str | None]] = {}
        self._memory_bytes = 0
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._closed = False
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS contexts (
                run_id TEXT NOT NULL,
                prompt_id TEXT NOT NULL,
                agent_id INTEGER,
                task_id TEXT,
                payload BLOB NOT NULL,
                size_bytes INTEGER NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (run_id, prompt_id)
            )
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS contexts_by_task
            ON contexts (run_id, agent_id, task_id)
        """)
        self._db.commit()
        if os.name == "posix":
            self.db_path.chmod(0o600)
        self._spilled = self._db.execute(
            "SELECT 1 FROM contexts WHERE run_id = ? LIMIT 1", (self.run_id,)
        ).fetchone() is not None

    @property
    def memory_bytes(self) -> int:
        with self._lock:
            return self._memory_bytes

    @property
    def spilled(self) -> bool:
        with self._lock:
            return self._spilled

    def put(
        self,
        prompt_id: str,
        context: Mapping[str, Any],
        *,
        agent_id: int | None = None,
        task_id: str | None = None,
    ) -> None:
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ValueError("prompt_id must be nonempty text")
        if not isinstance(context, Mapping):
            raise TypeError("context must be a mapping")
        if agent_id is not None and (isinstance(agent_id, bool) or not isinstance(agent_id, int)):
            raise ValueError("agent_id must be an integer")
        payload = json.dumps(dict(context), ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        with self._lock:
            if self._spilled:
                self._write_rows([(prompt_id, payload, agent_id, task_id)])
                return
            previous = self._memory.get(prompt_id)
            projected = self._memory_bytes - (len(previous[0]) if previous else 0) + len(payload)
            if projected > self.max_memory_bytes:
                rows = [
                    (key, stored, owner, task)
                    for key, (stored, owner, task) in self._memory.items()
                    if key != prompt_id
                ]
                rows.append((prompt_id, payload, agent_id, task_id))
                self._write_rows(rows)
                self._memory.clear()
                self._memory_bytes = 0
                self._spilled = True
            else:
                self._memory[prompt_id] = (payload, agent_id, task_id)
                self._memory_bytes = projected

    def get(self, prompt_id: str) -> dict[str, Any]:
        with self._lock:
            if prompt_id in self._memory:
                payload = self._memory[prompt_id][0]
            else:
                row = self._db.execute(
                    "SELECT payload FROM contexts WHERE run_id = ? AND prompt_id = ?",
                    (self.run_id, prompt_id),
                ).fetchone()
                if row is None:
                    raise KeyError(prompt_id)
                payload = row[0]
        return json.loads(payload)

    def index(self) -> list[dict[str, Any]]:
        with self._lock:
            if not self._spilled:
                return [
                    {"prompt_id": key, "agent_id": owner, "task_id": task, "size_bytes": len(payload)}
                    for key, (payload, owner, task) in self._memory.items()
                ]
            rows = self._db.execute(
                "SELECT prompt_id, agent_id, task_id, size_bytes FROM contexts WHERE run_id = ? ORDER BY prompt_id",
                (self.run_id,),
            ).fetchall()
            return [
                {"prompt_id": key, "agent_id": owner, "task_id": task, "size_bytes": size}
                for key, owner, task, size in rows
            ]

    def delete(self, prompt_id: str) -> None:
        with self._lock:
            previous = self._memory.pop(prompt_id, None)
            if previous is not None:
                self._memory_bytes -= len(previous[0])
            with self._db:
                self._db.execute(
                    "DELETE FROM contexts WHERE run_id = ? AND prompt_id = ?",
                    (self.run_id, prompt_id),
                )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.flush()
            self._db.close()
            self._closed = True

    def flush(self) -> None:
        """Persist remaining cache entries so a completed run can be reopened."""
        with self._lock:
            if not self._memory:
                return
            rows = [
                (key, payload, owner, task)
                for key, (payload, owner, task) in self._memory.items()
            ]
            self._write_rows(rows)
            self._memory.clear()
            self._memory_bytes = 0
            self._spilled = True

    def _write_rows(self, rows: list[tuple[str, bytes, int | None, str | None]]) -> None:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._db:
            self._db.executemany("""
                INSERT INTO contexts (run_id, prompt_id, agent_id, task_id, payload, size_bytes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, prompt_id) DO UPDATE SET
                    agent_id = excluded.agent_id,
                    task_id = excluded.task_id,
                    payload = excluded.payload,
                    size_bytes = excluded.size_bytes,
                    updated_at = excluded.updated_at
            """, [
                (self.run_id, key, owner, task, payload, len(payload), timestamp)
                for key, payload, owner, task in rows
            ])
