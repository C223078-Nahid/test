"""User-safe error presentation + developer failure diagnostics (follow-up
fix, section 8).

Two audiences, two channels:

- The USER gets one of a small set of calm, actionable messages. Raw
  Pydantic tracebacks, provider response bodies, internal exception text,
  and credentials never reach the UI.
- The DEVELOPER gets one structured diagnostics record per failed model
  execution (in the application log, and in LangSmith traces via the
  gateway's existing metadata): execution id, thread id, graph node,
  provider, model, error category, attempt number, retry count, response
  parsing status, schema validation errors, and the fallback outcome.
  Values are redacted: no document content, no query text, no credentials.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover - typing only
    from core.llm_gateway import ErrorCategory, ModelGatewayError

logger = logging.getLogger("pkta.error")


# ---------------------------------------------------------------------------
# 1. User-facing messages (follow-up fix, section 8)
# ---------------------------------------------------------------------------
#: Message when every configured provider failed on transient/network
#: grounds (timeouts, rate limits, capacity): honest, safe, actionable.
PROVIDERS_UNAVAILABLE = (
    "The assistant could not generate a reliable response because the "
    "configured AI providers were temporarily unavailable. Your "
    "conversation has been preserved. Please try again."
)

#: Message when a provider responded but the structured answer could not
#: be validated: the response exists but is NOT presented as verified.
INCOMPLETE_RESPONSE = (
    "The model returned an incomplete response. The application could not "
    "validate the answer, so it has not presented it as a verified result."
)

#: Message for configuration-level failures (credentials, model ids).
PROVIDER_MISCONFIGURED = (
    "The configured model provider could not be reached. Check the "
    "provider configuration and API credentials."
)

#: Message for unexpected internal failures (app-level validation etc.).
INTERNAL_ERROR = (
    "The assistant encountered an unexpected internal error while handling "
    "that request. Your conversation has been preserved."
)

#: Map from ModelGatewayError.category to the user-facing message.
_CATEGORY_MESSAGES = {
    "transient": PROVIDERS_UNAVAILABLE,
    "rate_limit": PROVIDERS_UNAVAILABLE,
    "unknown": PROVIDERS_UNAVAILABLE,
    "model_output": INCOMPLETE_RESPONSE,
    "authentication": PROVIDER_MISCONFIGURED,
    "invalid_request": PROVIDER_MISCONFIGURED,
    "app_validation": INTERNAL_ERROR,
}


def friendly_gateway_message(exc: "ModelGatewayError") -> str:
    """Map a ModelGatewayError to its user-facing message.

    The raw exception text (provider attempt details, validation
    internals) stays in the diagnostics log - never in the UI message.
    """
    category = getattr(getattr(exc, "category", None), "value", None)
    return _CATEGORY_MESSAGES.get(category or "unknown", INTERNAL_ERROR)


def friendly_exception_message(exc: BaseException) -> str:
    """Best-effort user-facing message for ANY error raised during a run.

    Used by the generation worker for exceptions that escaped the graph
    nodes: known gateway errors map to their message; anything else gets
    the generic internal-error text (the exception type name is safe and
    useful for support; the raw message text is not shown).
    """
    from core.llm_gateway import ModelGatewayError

    if isinstance(exc, ModelGatewayError):
        return friendly_gateway_message(exc)
    return f"{INTERNAL_ERROR} (error type: {type(exc).__name__})"


# ---------------------------------------------------------------------------
# 2. Developer diagnostics (follow-up fix, section 8)
# ---------------------------------------------------------------------------
def _level_from_env() -> int | None:
    raw = (os.environ.get("PKTA_ERROR_LOG") or "").strip().upper()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    return getattr(logging, raw, None)


def attach_stderr_handler() -> None:
    """Make the [error-diag] records visible in the ``streamlit run``
    terminal (idempotent, mirrors rag.diagnostics.attach_stderr_handler)."""
    if getattr(logger, "_pkta_stderr_attached", False):
        return
    level = _level_from_env()
    logger.setLevel(level if level is not None else logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    logger._pkta_stderr_attached = True  # type: ignore[attr-defined]


def _redact(text: Any, limit: int = 300) -> str:
    """Truncate and neutralize a diagnostic string.

    Gateway event errors already exclude credentials and document content
    by construction; this is the second line of defence: a hard length
    cap and the removal of anything that looks like a Bearer token.
    """
    import re

    value = str(text or "")
    value = re.sub(r"(?i)(bearer|basic)\s+[A-Za-z0-9._-]+", r"\1 [REDACTED]", value)
    value = re.sub(r"(sk|cf|api)[-_][A-Za-z0-9]{16,}", "[REDACTED]", value)
    return value[:limit]


def log_model_failure(
    node: str,
    thread_id: str | None,
    exc: "ModelGatewayError",
    *,
    run_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Log one structured failure record for a failed model execution.

    The record covers the full failover picture (task section 8): the
    execution id, the chat thread, the graph node, and - for EVERY provider
    attempt - provider, model, attempt role, error category, timeout kind,
    retry count, and outcome. Parsing/validation details ride inside the
    (redacted) per-attempt error text.

    Returns the execution id (also usable as a LangSmith metadata value).
    """
    execution_id = run_id or uuid.uuid4().hex[:12]
    attempts = getattr(exc, "attempts", None) or []
    retry_count = sum(1 for a in attempts if a.get("outcome") == "retrying")

    details = [f"execution: {execution_id}"]
    if thread_id:
        details.append(f"thread: {thread_id[:8]}")
    details.append(f"node: {node}")
    category = getattr(getattr(exc, "category", None), "value", "unknown")
    details.append(f"category: {category}")
    details.append(f"attempts: {len(attempts)}")
    if retry_count:
        details.append(f"retries: {retry_count}")
    for attempt in attempts:
        role = attempt.get("attempt", "?")
        provider = attempt.get("provider", "?")
        model = attempt.get("model", "?")
        outcome = attempt.get("outcome", "?")
        attempt_category = attempt.get("category", "")
        timeout_kind = attempt.get("timeout_kind", "")
        detail = _redact(attempt.get("error", ""))
        parts = [f"provider: {provider}", f"model: {model}",
                 f"attempt: {role}", f"outcome: {outcome}"]
        if attempt_category:
            parts.append(f"category: {attempt_category}")
        if timeout_kind:
            parts.append(f"timeout: {timeout_kind}")
        if attempt.get("retry"):
            parts.append(f"retry: {attempt['retry']}")
        logger.info(
            "[error-diag] %s | %s | %s", " | ".join(details), " | ".join(parts),
            detail,
        )
    if not attempts:
        logger.info(
            "[error-diag] %s | error: %s", " | ".join(details), _redact(exc)
        )
    if extra:
        logger.info(
            "[error-diag] %s | context: %s", " | ".join(details),
            _redact(extra, limit=500),
        )
    return execution_id


def note_recovered(node: str, detail: str) -> None:
    """Diagnostics for a failure that was recovered in-app (never silent)."""
    logger.info("[error-diag] node: %s | recovered: %s", node, _redact(detail))
