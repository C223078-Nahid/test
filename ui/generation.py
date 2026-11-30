"""Background generation jobs for the chat page (reliability follow-up).

Why a worker thread: Streamlit runs one script per browser session and
processes widget clicks only BETWEEN script runs.  With the previous design
(the script blocking inside ``graph.invoke``) a Stop button click could
never be delivered - there was no way to cancel a running request.  Moving
generation into a background thread returns the script to the Streamlit
event loop immediately, so:

- the composer stays interactive and the Stop button works,
- a fragment (``ui.chat._generation_monitor``) polls the job and refreshes
  the page when it finishes,
- Stop sets the job's ``threading.Event``; graph nodes check it at safe
  points (see ``core/cancellation.py``) and wind the run down cleanly.

Reliability follow-up (execution lifecycle):

- Every request gets a unique EXECUTION ID and a durable row in
  ``generation_executions`` (``database/executions.py``) written BEFORE the
  model runs and closed AFTER the assistant message is in the LangGraph
  checkpoint.  The row is written even when no UI session is connected, so
  any session (reloaded page, new tab, recovered websocket) can discover
  the true status from SQLite instead of trusting in-memory UI state.
- The worker NEVER calls Streamlit APIs (those are main-thread only); it
  reports through the in-memory registry + the durable execution row.
- Jobs are keyed by a unique token stored in ``st.session_state``; the
  registry itself is guarded by a module lock.  Terminal jobs are pruned so
  a long-lived process does not accumulate them.

Thread-safety notes:
- The worker only touches thread-safe collaborators: the application
  ``Database`` (RLock-serialized), the LangGraph ``SqliteSaver`` checkpointer
  (its own internal lock serializes every operation), and Qdrant local mode.
- The optional execution store is only used when the container provides one
  (tests with minimal fake containers run without it).
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from core import lifecycle

# Job lifecycle statuses (kept identical to the durable row statuses).
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"

#: Terminal jobs older than this are pruned on the next registry access.
_PRUNE_AFTER_SECONDS = 600.0

#: Error text for the (rare) case where the worker thread itself could not
#: start; recorded so the durable row never stays RUNNING forever.
_INTERNAL_START_ERROR = (
    "The assistant could not start generating this response. Your message "
    "is preserved - please send it again."
)

#: In-memory job status -> durable execution row status.
_DURABLE_STATUS = {RUNNING: "running", DONE: "completed",
                   FAILED: "failed", CANCELLED: "cancelled"}


@dataclass
class GenerationJob:
    """One generation request executing (or executed) in a worker thread."""

    token: str
    thread_id: str
    text: str
    started: float
    cancel_event: threading.Event = field(default_factory=threading.Event)
    status: str = RUNNING
    phase: str = "Thinking…"
    result: dict[str, Any] | None = None
    error: str | None = None
    finished: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    #: Durable execution identity (empty when no execution store is wired).
    execution_id: str = ""
    provider: str | None = None
    model: str | None = None

    # -- worker-side updates (called from the worker thread) ------------------
    def report_phase(self, phase: str) -> None:
        with self.lock:
            self.phase = phase

    @property
    def current_phase(self) -> str:
        with self.lock:
            return self.phase

    @property
    def terminal(self) -> bool:
        return self.status in (DONE, FAILED, CANCELLED)


_REGISTRY: dict[str, GenerationJob] = {}
_REGISTRY_LOCK = threading.Lock()


def _provider_names(container) -> tuple[str | None, str | None]:
    """(provider, model) of the active primary provider, best-effort."""
    gateway = getattr(container, "gateway", None)
    describe = getattr(gateway, "describe", None)
    if callable(describe):
        try:
            info = describe()
            chain = info.get("chain") or []
            if chain:
                entry = chain[0]
                return entry.get("provider"), entry.get("model") or entry.get("name")
            primary = info.get("primary_model") or info.get("primary")
            return info.get("primary_provider"), getattr(primary, "name", None)
        except Exception:  # noqa: BLE001 - diagnostics only
            pass
    return None, None


def start_generation(container, thread_id: str, text: str) -> str:
    """Spawn a worker that runs the workflow for ``text`` on ``thread_id``.

    Returns the unique job token; the UI keeps it in session state and the
    monitor fragment polls the job through it.

    Execution state (reliability follow-up): a durable RUNNING row is
    inserted BEFORE the worker starts, so the status of this request can be
    read from SQLite by any UI session even if the originating session's
    websocket dies, the page is reloaded, or another tab is opened.
    """
    from core import lifecycle

    token = uuid.uuid4().hex
    store = getattr(container, "execution_store", None)
    provider, model = _provider_names(container)
    execution_id = ""
    if store is not None:
        try:
            record = store.start_execution(
                thread_id,
                user_text=text,
                provider=provider,
                model=model,
            )
            execution_id = record.execution_id
        except Exception:  # noqa: BLE001 - durability is best-effort
            execution_id = ""
    job = GenerationJob(
        token=token,
        thread_id=thread_id,
        text=text,
        started=time.time(),
        execution_id=execution_id,
        provider=provider,
        model=model,
    )
    with _REGISTRY_LOCK:
        _prune_old_locked()
        _REGISTRY[token] = job

    lifecycle.log_execution_started(
        execution_id or token, thread_id, provider, model
    )
    worker = threading.Thread(
        target=_run_job, args=(container, job), daemon=True,
        name=f"pkta-generation-{token[:8]}",
    )
    try:
        worker.start()
    except Exception:
        # The worker never started: close both registries immediately so no
        # thread can stay "running" forever (the queue guard would block
        # every later message on this thread).
        with _REGISTRY_LOCK:
            _REGISTRY.pop(token, None)
        if store is not None and execution_id:
            try:
                store.finish_execution(
                    execution_id, FAILED, error=_INTERNAL_START_ERROR
                )
            except Exception:  # noqa: BLE001
                pass
        raise
    return token


def get_job(token: str | None) -> GenerationJob | None:
    if not token:
        return None
    with _REGISTRY_LOCK:
        return _REGISTRY.get(token)


def active_job_for_thread(thread_id: str | None) -> GenerationJob | None:
    """The RUNNING job for a thread from ANY session of this process.

    Used when a session recovers (page reload, new tab) while a worker it
    did not start is still executing on that thread - the reloaded UI can
    show the true generating state, live phase and Stop control.
    """
    if not thread_id:
        return None
    with _REGISTRY_LOCK:
        for job in _REGISTRY.values():
            if job.thread_id == thread_id and not job.terminal:
                return job
    return None


def thread_is_generating(container, thread_id: str | None) -> bool:
    """True while ANY execution for the thread is still running - the
    idempotency guard that keeps a second graph execution from being
    started on a thread that already has one (double-submit, rerun, or a
    second tab)."""
    if not thread_id:
        return False
    if active_job_for_thread(thread_id) is not None:
        return True
    store = getattr(container, "execution_store", None)
    if store is not None:
        try:
            record = store.latest_for_thread(thread_id)
        except Exception:  # noqa: BLE001 - guard is best-effort
            record = None
        return bool(record and record.running)
    return False


def dispose_job(token: str) -> None:
    """Remove a terminal job from the registry (after the UI consumed it)."""
    with _REGISTRY_LOCK:
        _REGISTRY.pop(token, None)


def request_stop(token: str) -> bool:
    """Signal cancellation to a running job.  Returns True if the job exists
    and had not been stopped yet."""
    job = get_job(token)
    if job is None or job.terminal:
        return False
    job.cancel_event.set()
    return True


def _prune_old_locked() -> None:
    """Drop terminal jobs older than the prune window (registry lock held)."""
    now = time.time()
    stale = [
        token
        for token, job in _REGISTRY.items()
        if job.terminal and job.finished is not None
        and now - job.finished > _PRUNE_AFTER_SECONDS
    ]
    for token in stale:
        _REGISTRY.pop(token, None)


def _run_job(container, job: GenerationJob) -> None:
    """Worker body: run the workflow, honouring the cancellation event.

    Uses ``send_message`` (the same entry point the synchronous flow used),
    so conversation bookkeeping, interrupts, and pending-operation recording
    behave exactly as before.  The only difference: it runs off the Streamlit
    script thread and honours Stop.

    Execution-state ordering (reliability follow-up): the durable row is
    closed BEFORE the in-memory job turns terminal, so any observer that
    sees a terminal job also sees the terminal row.  The assistant message
    itself is persisted by ``final_response`` inside ``send_message`` -
    BEFORE any status becomes COMPLETED - so a COMPLETED execution always
    has its answer durably in the checkpoint.
    """
    from core import cancellation, error_reporting, lifecycle
    from ui.graph_service import send_message

    store = getattr(container, "execution_store", None)
    last_phase: list[str] = [""]

    def _report(phase: str) -> None:
        job.report_phase(phase)
        if store is not None and job.execution_id and phase != last_phase[0]:
            try:
                store.report_phase(job.execution_id, phase)
            except Exception:  # noqa: BLE001 - durability is best-effort
                pass
        if phase != last_phase[0]:
            last_phase[0] = phase
            lifecycle.log_phase(job.execution_id or job.token, job.thread_id, phase)

    def _close_execution(status: str, error: str | None) -> None:
        durable = _DURABLE_STATUS.get(status, status)
        if store is not None and job.execution_id:
            try:
                store.finish_execution(job.execution_id, durable, error=error)
            except Exception:  # noqa: BLE001 - durability is best-effort
                pass
        lifecycle.log_generation_state(
            job.execution_id or job.token, job.thread_id, durable, error
        )

    cancellation.begin_generation(job.cancel_event, _report)
    try:
        result = send_message(container, job.thread_id, job.text)
        # The assistant message is in the LangGraph checkpoint now.
        lifecycle.log_response_persisted(
            job.execution_id or job.token, job.thread_id
        )
        status = CANCELLED if job.cancel_event.is_set() else DONE
        _close_execution(status, None)
        with job.lock:
            job.result = result
            job.status = status
            job.finished = time.time()
    except Exception as exc:  # noqa: BLE001 - surfaced by the UI monitor
        # Follow-up fix, section 8: the user-facing outcome message is calm
        # and actionable (friendly_exception_message); the raw exception
        # type/text is recorded as a structured diagnostics line instead.
        try:
            error_reporting.log_model_failure(
                "generation_worker", job.thread_id, exc,
                extra={"worker": "pkta-generation"},
            )
        except Exception:  # noqa: BLE001 - diagnostics must never break the job
            pass
        message = error_reporting.friendly_exception_message(exc)
        status = CANCELLED if job.cancel_event.is_set() else FAILED
        _close_execution(status, message)
        with job.lock:
            job.error = message
            job.status = status
            job.finished = time.time()
    finally:
        cancellation.end_generation()
