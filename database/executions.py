"""Generation execution state (reliability follow-up: execution lifecycle).

Every assistant generation gets a durable execution record:

    execution_id  UUID (one per submitted message)
    thread_id      the LangGraph thread / conversation id
    status        running | completed | failed | cancelled
    phase         the last REAL application phase reported by the graph
    provider/model the active provider chain head when the run started
    started_at / finished_at timestamps
    error         user-safe failure text (failed runs only)

Why a TABLE and not just session state (the stuck-"Generating response..."
fix): model execution is owned by a background worker thread that must
finish and persist its result independently of any browser session. The
execution row is written by the worker BEFORE the model runs and closed
AFTER the assistant message is in the LangGraph checkpoint, so ANY UI
session (the same tab after a silent websocket hiccup, a reloaded page,
or another tab) can discover the true status by reading SQLite:

- RUNNING   -> render the generating state and keep polling;
- COMPLETED -> refresh the transcript from the checkpoint;
- FAILED    -> surface the outcome and re-enable the composer;
- CANCELLED -> show the stopped marker.

Startup reconciliation marks rows left RUNNING by a dead process as
failed ("interrupted by application restart") so no conversation can
stay permanently stuck after a crash or a kill.

Thread-safety: every method goes through the shared application
``Database`` (RLock-serialized) the same way the worker already uses the
other repositories; statements are parameterized and short.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

#: Execution lifecycle statuses (reliability task, section 3).
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"
CANCELLED = "cancelled"

#: Error text recorded for executions orphaned by a process restart.
INTERRUPTED_ERROR = (
    "The application restarted while this response was being generated, "
    "so it could not finish. Your message is preserved - please send it "
    "again."
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ExecutionRecord:
    execution_id: str
    thread_id: str
    status: str
    phase: str | None
    user_text: str | None
    provider: str | None
    model: str | None
    started_at: str
    finished_at: str | None
    error: str | None

    @property
    def running(self) -> bool:
        return self.status == RUNNING

    @property
    def terminal(self) -> bool:
        return self.status in (COMPLETED, FAILED, CANCELLED)


class ExecutionStore:
    """Durable generation-state bookkeeping (one SQLite table)."""

    def __init__(self, db) -> None:
        self._db = db

    # -- schema ------------------------------------------------------------
    def init_schema(self) -> None:
        with self._db.lock:
            self._db.connection.execute(
                """
                CREATE TABLE IF NOT EXISTS generation_executions (
                    execution_id  TEXT PRIMARY KEY,
                    thread_id     TEXT NOT NULL,
                    status        TEXT NOT NULL
                                  CHECK (status IN ('running','completed',
                                                   'failed','cancelled')),
                    phase         TEXT,
                    user_text     TEXT,
                    provider      TEXT,
                    model         TEXT,
                    started_at    TEXT NOT NULL,
                    finished_at   TEXT,
                    error         TEXT
                )
                """
            )
            self._db.connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_exec_thread "
                "ON generation_executions(thread_id, started_at)"
            )
            self._db.connection.commit()

    # -- writes ------------------------------------------------------------
    def start_execution(
        self,
        thread_id: str,
        *,
        execution_id: str | None = None,
        user_text: str | None = None,
        provider: str | None = None,
        model: str | None = None,
    ) -> ExecutionRecord:
        """Insert a RUNNING row BEFORE the worker begins any model call."""
        execution_id = execution_id or uuid.uuid4().hex
        record = ExecutionRecord(
            execution_id=execution_id,
            thread_id=thread_id,
            status=RUNNING,
            phase="Thinking…",
            user_text=user_text,
            provider=provider,
            model=model,
            started_at=_now(),
            finished_at=None,
            error=None,
        )
        with self._db.lock:
            self._db.connection.execute(
                "INSERT INTO generation_executions "
                "(execution_id, thread_id, status, phase, user_text, "
                " provider, model, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    record.execution_id,
                    record.thread_id,
                    record.status,
                    record.phase,
                    record.user_text,
                    record.provider,
                    record.model,
                    record.started_at,
                ),
            )
            self._db.connection.commit()
        return record

    def report_phase(self, execution_id: str, phase: str) -> None:
        """Persist the latest REAL application phase (UI recovery aid)."""
        with self._db.lock:
            self._db.connection.execute(
                "UPDATE generation_executions SET phase = ? "
                "WHERE execution_id = ? AND status = 'running'",
                (phase[:120], execution_id),
            )
            self._db.connection.commit()

    def finish_execution(
        self,
        execution_id: str,
        status: str,
        *,
        error: str | None = None,
    ) -> None:
        """Close the execution (completed / failed / cancelled only)."""
        if status not in (COMPLETED, FAILED, CANCELLED):
            raise ValueError(f"invalid terminal status: {status}")
        with self._db.lock:
            self._db.connection.execute(
                "UPDATE generation_executions "
                "SET status = ?, finished_at = ?, error = ? "
                "WHERE execution_id = ? AND status = 'running'",
                (status, _now(), error, execution_id),
            )
            self._db.connection.commit()

    def reconcile_stale_running(self) -> int:
        """Close RUNNING rows orphaned by a previous process (startup only).

        Called once per process from ``build_container``: at that moment no
        worker of THIS process exists yet, so any RUNNING row belongs to a
        dead process. The user message itself is preserved in the
        conversation/checkpoint stores; only the execution status is
        honestly closed as failed.
        """
        with self._db.lock:
            cursor = self._db.connection.execute(
                "SELECT execution_id FROM generation_executions "
                "WHERE status = 'running'"
            )
            ids = [row[0] for row in cursor.fetchall()]
            for execution_id in ids:
                self._db.connection.execute(
                    "UPDATE generation_executions "
                    "SET status = 'failed', finished_at = ?, error = ? "
                    "WHERE execution_id = ? AND status = 'running'",
                    (_now(), INTERRUPTED_ERROR, execution_id),
                )
            self._db.connection.commit()
        return len(ids)

    # -- reads -------------------------------------------------------------
    def get_execution(self, execution_id: str) -> ExecutionRecord | None:
        return self._fetch("SELECT * FROM generation_executions "
                           "WHERE execution_id = ?", (execution_id,))

    def latest_for_thread(self, thread_id: str) -> ExecutionRecord | None:
        """The most recent execution row of a conversation thread."""
        if not thread_id:
            return None
        return self._fetch(
            "SELECT * FROM generation_executions "
            "WHERE thread_id = ? ORDER BY started_at DESC, "
            "execution_id DESC LIMIT 1",
            (thread_id,),
        )

    def _fetch(self, query: str, params: tuple) -> ExecutionRecord | None:
        try:
            with self._db.lock:
                cursor = self._db.connection.execute(query, params)
                row = cursor.fetchone()
        except sqlite3.Error:  # noqa: BLE001 - read-only helpers
            return None
        if row is None:
            return None
        return ExecutionRecord(
            execution_id=row[0],
            thread_id=row[1],
            status=row[2],
            phase=row[3],
            user_text=row[4],
            provider=row[5],
            model=row[6],
            started_at=row[7],
            finished_at=row[8],
            error=row[9],
        )
