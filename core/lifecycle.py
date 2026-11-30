"""Generation lifecycle logging (reliability task, section 9).

One structured line per lifecycle event of every chat execution, visible
in the ``streamlit run`` console (the same place the user already watches
for provider diagnostics):

    pkta.lifecycle: [chat] execution started | execution: <id> |
    thread: <id> | provider: cloudflare | model: <name>

Logged events (the full set requested by the task):
    execution started / provider+model / phase reached / model invocation
    completed (node level) / assistant response persisted / generation
    state (COMPLETED | FAILED | CANCELLED) / UI session notified /
    recovered execution detected / stale execution reconciled /
    browser session disconnected is NOT an app-level event (the worker
    never talks to the UI), but completion while no session is connected
    IS logged as "no active session required a notification".

Redaction rules identical to core.error_reporting: no credentials, no
document content, no full user prompts - only identifiers, statuses and
timestamps. The user text is never logged; the execution/thread ids are
short prefixes.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("pkta.lifecycle")


def attach_stderr_handler() -> None:
    """Make [chat] lifecycle records visible in the streamlit console."""
    if getattr(logger, "_pkta_stderr_attached", False):
        return
    raw = (os.environ.get("PKTA_LIFECYCLE_LOG") or "").strip().upper()
    level = int(raw) if raw.isdigit() else getattr(logging, raw, None)
    logger.setLevel(level if level is not None else logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    logger._pkta_stderr_attached = True  # type: ignore[attr-defined]


def _short(value: str | None) -> str:
    return (value or "")[:8]


def log_execution_started(
    execution_id: str,
    thread_id: str,
    provider: str | None,
    model: str | None,
) -> None:
    logger.info(
        "[chat] execution started | execution: %s | thread: %s | "
        "provider: %s | model: %s",
        _short(execution_id),
        _short(thread_id),
        provider or "n/a",
        model or "n/a",
    )


def log_phase(execution_id: str, thread_id: str, phase: str) -> None:
    logger.info(
        "[chat] phase reached | execution: %s | thread: %s | phase: %s",
        _short(execution_id),
        _short(thread_id),
        phase,
    )


def log_response_persisted(execution_id: str, thread_id: str) -> None:
    """The assistant message is durably in the LangGraph checkpoint."""
    logger.info(
        "[chat] assistant response persisted | execution: %s | thread: %s",
        _short(execution_id),
        _short(thread_id),
    )


def log_generation_state(
    execution_id: str, thread_id: str, status: str, error: str | None = None
) -> None:
    line = (
        "[chat] generation state: %s | execution: %s | thread: %s"
        % (status.upper(), _short(execution_id), _short(thread_id))
    )
    if error:
        line += f" | error: {(error or '')[:160]}"
    logger.info("%s", line)


def log_ui_notified(execution_id: str, how: str) -> None:
    """The active UI session was refreshed with the completed result."""
    logger.info(
        "[ui] active session notified | execution: %s | via: %s",
        _short(execution_id),
        how,
    )


def log_ui_no_session(execution_id: str) -> None:
    """Completion while no connected UI session needed an update - the
    persisted result is simply waiting in storage."""
    logger.info(
        "[ui] no update sent (no connected session) | execution: %s",
        _short(execution_id),
    )


def log_recovery(execution_id: str, thread_id: str, detail: str) -> None:
    """A UI session picked up an execution it did not start itself
    (reloaded page, new tab, websocket hiccup)."""
    logger.info(
        "[ui] execution recovered | execution: %s | thread: %s | %s",
        _short(execution_id),
        _short(thread_id),
        detail,
    )


def log_reconciliation(count: int) -> None:
    if count:
        logger.info(
            "[chat] startup reconciliation | stale running executions "
            "closed as failed: %d", count,
        )
