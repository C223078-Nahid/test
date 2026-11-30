"""Durable generation-execution state tests (reliability follow-up).

Covers the fixes behind the stuck-"Generating response..." report:

1. the ``generation_executions`` store (start/phase/finish/latest/reconcile);
2. the background worker closing rows in the RIGHT ORDER (the assistant
   message is persisted before anything is marked COMPLETED);
3. failed and cancelled executions closing their rows honestly;
4. the idempotency guard (``thread_is_generating``) that prevents a second
   graph execution on a thread that already has one running;
5. recovery: a session that lost its state resolves the TRUE status of a
   conversation from the in-memory registry or the durable row
   (``ui.chat._execution_view``).
"""

from __future__ import annotations

import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from database.executions import (
    CANCELLED,
    COMPLETED,
    FAILED,
    INTERRUPTED_ERROR,
    RUNNING,
    ExecutionStore,
)
from tests.fakes import FakeGateway
from tests.test_cancellation import _SlowGateway, _build_graph  # noqa: F401


# ---------------------------------------------------------------------------
# 1. The durable execution store
# ---------------------------------------------------------------------------
@pytest.fixture
def execution_store(db) -> ExecutionStore:
    store = ExecutionStore(db)
    store.init_schema()
    return store


def test_start_creates_running_row(execution_store):
    record = execution_store.start_execution(
        "thread-1", user_text="hi", provider="openrouter", model="m"
    )
    assert record.status == RUNNING
    fetched = execution_store.get_execution(record.execution_id)
    assert fetched is not None
    assert fetched.thread_id == "thread-1"
    assert fetched.user_text == "hi"
    assert fetched.provider == "openrouter"
    assert fetched.model == "m"
    assert fetched.running is True
    assert fetched.terminal is False


def test_report_phase_updates_running_row_only(execution_store):
    record = execution_store.start_execution("thread-1")
    execution_store.report_phase(record.execution_id, "Retrieving…")
    assert execution_store.get_execution(record.execution_id).phase == (
        "Retrieving…"
    )
    # Phase updates after the row closed are ignored (late callbacks).
    execution_store.finish_execution(record.execution_id, COMPLETED)
    execution_store.report_phase(record.execution_id, "Stale phase")
    assert execution_store.get_execution(record.execution_id).phase == (
        "Retrieving…"
    )


def test_finish_execution_is_terminal_and_once(execution_store):
    record = execution_store.start_execution("thread-1")
    execution_store.finish_execution(
        record.execution_id, FAILED, error="boom"
    )
    closed = execution_store.get_execution(record.execution_id)
    assert closed.status == FAILED
    assert closed.error == "boom"
    assert closed.finished_at is not None
    assert closed.terminal is True
    # A second close (race duplicate) is a no-op: the row stays as-is.
    execution_store.finish_execution(record.execution_id, COMPLETED)
    assert execution_store.get_execution(record.execution_id).status == FAILED


def test_finish_execution_rejects_non_terminal_status(execution_store):
    record = execution_store.start_execution("thread-1")
    with pytest.raises(ValueError):
        execution_store.finish_execution(record.execution_id, RUNNING)


def test_latest_for_thread_orders_by_recency(execution_store):
    first = execution_store.start_execution("thread-1")
    time.sleep(1.1)  # started_at has second granularity
    second = execution_store.start_execution("thread-1")
    latest = execution_store.latest_for_thread("thread-1")
    assert latest.execution_id == second.execution_id
    assert execution_store.latest_for_thread("thread-2") is None
    assert execution_store.latest_for_thread("") is None
    execution_store.finish_execution(first.execution_id, COMPLETED)


def test_reconcile_stale_running_closes_orphans(execution_store):
    stale = execution_store.start_execution("thread-old")
    done = execution_store.start_execution("thread-done")
    execution_store.finish_execution(done.execution_id, COMPLETED)

    count = execution_store.reconcile_stale_running()
    assert count == 1
    orphan = execution_store.get_execution(stale.execution_id)
    assert orphan.status == FAILED
    assert orphan.error == INTERRUPTED_ERROR
    assert orphan.terminal is True
    # Terminal rows are untouched by reconciliation.
    assert execution_store.get_execution(done.execution_id).status == (
        COMPLETED
    )
    # A second reconciliation pass is a no-op.
    assert execution_store.reconcile_stale_running() == 0


# ---------------------------------------------------------------------------
# 2. The worker closes rows in the right order, with real graph runs
# ---------------------------------------------------------------------------
class _Container:
    """Minimal container: graph + conversation repo + execution store."""

    def __init__(self, graph, conv_repo, execution_store, gateway):
        self.graph = graph
        self.conversation_repo = conv_repo
        self.execution_store = execution_store
        self.gateway = gateway
        self.describe = lambda: {"chain": [{
            "provider": "test", "model": "fake-model",
        }]}


def _wait_terminal(job, timeout=15.0):
    deadline = time.time() + timeout
    while not job.terminal and time.time() < deadline:
        time.sleep(0.05)
    assert job.terminal, "generation job did not finish in time"
    return job


def _thread_messages(container, thread_id):
    from ui.graph_service import get_thread_messages

    return get_thread_messages(container, thread_id)


@pytest.fixture
def store_container(services, settings, conv_repo, execution_store):
    from core.models import Intent, IntentResult

    fake = FakeGateway()
    fake.intent = IntentResult(
        intent=Intent.GENERAL_CONVERSATION, confidence=0.9
    )
    services.gateway = fake
    graph = _build_graph(services, settings)
    return _Container(graph, conv_repo, execution_store, fake)


def test_worker_completes_row_after_message_persisted(store_container):
    """COMPLETED is only recorded AFTER the assistant message is durable.

    This is the ordering guarantee the acceptance table demands: a
    completed execution always has its answer in the checkpoint."""
    from ui import generation

    token = generation.start_generation(store_container, "t-a", "hello")
    job = generation.get_job(token)
    _wait_terminal(job)

    record = store_container.execution_store.get_execution(job.execution_id)
    assert record.status == COMPLETED
    assert record.error is None
    assert record.finished_at is not None
    # And the assistant answer really is persisted in the thread.
    messages = _thread_messages(store_container, "t-a")
    assert any(m.__class__.__name__ == "HumanMessage"
               and str(m.content) == "hello" for m in messages)
    assert any(isinstance(m, AIMessage) for m in messages)
    generation.dispose_job(token)


def test_worker_reports_phases_to_the_durable_row(store_container):
    from ui import generation

    token = generation.start_generation(store_container, "t-b", "hi")
    job = generation.get_job(token)
    _wait_terminal(job)
    record = store_container.execution_store.get_execution(job.execution_id)
    assert record.phase is not None and record.phase != ""
    generation.dispose_job(token)


def test_failed_execution_closes_row_and_preserves_user_message(
    services, settings, conv_repo, execution_store
):
    """Every provider failed: the graph's designed failure path returns an
    error-payload assistant message (job DONE, row completed) - the user
    sees a proper error, the loading indicator disappears, and the user's
    message stays in the conversation."""
    from core.llm_gateway import ModelGatewayError, ErrorCategory

    class _Exploding(FakeGateway):
        def chat(self, *a, **k):
            raise ModelGatewayError(
                "all providers failed",
                category=ErrorCategory.TRANSIENT,
                attempts=[{"attempt": "primary", "provider": "test",
                           "model": "fake", "outcome": "failed",
                           "error": "connection"}],
            )

        def structured(self, *a, **k):
            raise self.chat()

    services.gateway = _Exploding()
    graph = _build_graph(services, settings)
    container = _Container(graph, conv_repo, execution_store, services.gateway)

    from ui import generation

    token = generation.start_generation(container, "t-f", "please answer")
    job = generation.get_job(token)
    _wait_terminal(job, timeout=30)
    assert job.status == generation.DONE

    record = execution_store.get_execution(job.execution_id)
    assert record.status == COMPLETED
    # The user-facing failure message is persisted in the transcript.
    messages = _thread_messages(container, "t-f")
    ai = [m for m in messages if isinstance(m, AIMessage)]
    assert ai, "no assistant message after a failed provider run"
    assert "could not generate a reliable response" in str(ai[-1].content)
    generation.dispose_job(token)


def test_worker_exception_closes_row_as_failed(
    services, settings, conv_repo, execution_store
):
    """A raw exception ESCAPING the graph (not a provider failure) marks
    the execution FAILED with the user-safe message - the composer can
    recover and the row never stays RUNNING."""
    from core.llm_gateway import ModelGatewayError, ErrorCategory

    class _Crashing(FakeGateway):
        def chat(self, *a, **k):
            raise RuntimeError("worker exploded")

        def structured(self, *a, **k):
            # A provider-shaped failure for intent classification (the
            # deterministic fallback absorbs it), then the general_response
            # node crashes with a raw RuntimeError.
            raise ModelGatewayError(
                "down",
                category=ErrorCategory.TRANSIENT,
                attempts=[{"attempt": "primary", "provider": "test",
                           "model": "fake", "outcome": "failed",
                           "error": "connection"}],
            )

    services.gateway = _Crashing()
    graph = _build_graph(services, settings)
    container = _Container(graph, conv_repo, execution_store, services.gateway)

    from ui import generation

    token = generation.start_generation(container, "t-x", "please answer")
    job = generation.get_job(token)
    _wait_terminal(job, timeout=30)
    assert job.status == generation.FAILED
    assert job.error  # friendly, user-safe text

    record = execution_store.get_execution(job.execution_id)
    assert record.status == FAILED
    assert record.error == job.error
    assert record.terminal
    generation.dispose_job(token)


def test_cancelled_execution_closes_row_as_cancelled(services, settings,
                                                     conv_repo,
                                                     execution_store):
    """Stop pressed mid-model-call: the row is CANCELLED (not FAILED)."""
    slow = _SlowGateway()
    services.gateway = slow
    graph = _build_graph(services, settings)
    container = _Container(graph, conv_repo, execution_store, slow)

    from ui import generation

    token = generation.start_generation(container, "t-c", "hello")
    job = generation.get_job(token)
    assert slow.entered.wait(timeout=5)
    assert generation.request_stop(token)
    slow.release.set()
    _wait_terminal(job)
    assert job.status == generation.CANCELLED

    record = execution_store.get_execution(job.execution_id)
    assert record.status == CANCELLED
    assert record.terminal
    generation.dispose_job(token)


# ---------------------------------------------------------------------------
# 3. Idempotency guard: no second graph execution on a running thread
# ---------------------------------------------------------------------------
def test_thread_is_generating_covers_registry_and_durable_rows(
    store_container,
):
    from ui import generation

    assert generation.thread_is_generating(store_container, "t-g") is False

    token = generation.start_generation(store_container, "t-g", "hello")
    # In-memory running job counts (even for a session that lost its token).
    assert generation.thread_is_generating(store_container, "t-g") is True
    # The job is discoverable by thread (recovery path).
    assert generation.active_job_for_thread("t-g") is generation.get_job(
        token
    )
    job = generation.get_job(token)
    _wait_terminal(job)

    # Terminal job: no longer generating (in-memory).
    assert generation.thread_is_generating(store_container, "t-g") is False
    # The durable row is completed too - the guard consults it.
    record = store_container.execution_store.latest_for_thread("t-g")
    assert record.status == COMPLETED
    assert generation.thread_is_generating(store_container, "t-g") is False
    generation.dispose_job(token)


def test_thread_is_generating_reads_durable_row_without_job(
    execution_store,
):
    """The defence-in-depth path: a RUNNING row with no in-memory job (as a
    foreign-session session or a recovered execution would see it) still
    blocks starting a second graph execution on that thread."""
    from ui import generation

    container = _Container(None, None, execution_store, None)
    record = execution_store.start_execution("t-d")
    assert generation.thread_is_generating(container, "t-d") is True
    execution_store.finish_execution(record.execution_id, COMPLETED)
    assert generation.thread_is_generating(container, "t-d") is False


def test_container_without_store_falls_back_to_memory_only(graph):
    """Backwards compatibility: containers without an execution store (the
    minimal fakes used across the older test suite) still work; the guard
    then trusts the in-memory registry only."""
    from ui import generation

    class _Bare:
        graph = None

    assert generation.thread_is_generating(_Bare(), "t-x") is False


# ---------------------------------------------------------------------------
# 4. Recovery: resolving the true state for a reloaded session
# ---------------------------------------------------------------------------
def test_execution_view_prefers_own_then_recovered_then_durable(
    store_container, execution_store
):
    from ui import generation
    from ui.chat import _ExecutionView, _execution_view

    # Nothing anywhere: idle view.
    view = _execution_view(store_container, "t-v", None)
    assert view.running is False and view.text is None

    # Durable RUNNING row with no in-memory job (foreign session/reload):
    record = execution_store.start_execution(
        "t-v", user_text="recover me"
    )
    view = _execution_view(store_container, "t-v", None)
    assert view.running is True
    assert view.text == "recover me"
    assert view.phase == "Thinking…"
    execution_store.finish_execution(record.execution_id, COMPLETED)

    # A live in-memory job for the thread beats the durable row.
    token = generation.start_generation(store_container, "t-v", "own job")
    view = _execution_view(store_container, "t-v", None)  # no session token
    assert view.job is generation.get_job(token)
    assert view.token is None  # foreign session cannot consume it
    job = generation.get_job(token)
    _wait_terminal(job)
    generation.dispose_job(token)

    # The session's own token wins even if it targets a different thread.
    token2 = generation.start_generation(store_container, "t-w", "other")
    view = _execution_view(store_container, "t-v", token2)
    assert view.running is False  # t-v itself is idle now
    job2 = generation.get_job(token2)
    _wait_terminal(job2)
    generation.dispose_job(token2)


def test_view_stopping_state_reflects_cancel_signal(store_container):
    from ui import generation
    from ui.chat import _execution_view

    token = generation.start_generation(store_container, "t-s", "stop me")
    view = _execution_view(store_container, "t-s", token)
    assert view.stopping is False
    generation.request_stop(token)
    view = _execution_view(store_container, "t-s", token)
    assert view.stopping is True
    job = generation.get_job(token)
    _wait_terminal(job)
    generation.dispose_job(token)
