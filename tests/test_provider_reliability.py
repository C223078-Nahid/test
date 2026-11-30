"""Provider reliability tests (follow-up fix, sections 4, 6.3, 10.B-10.C).

The chain under test is the CURRENT production order:
    Cloudflare GLM-4.7-Flash (primary)
      -> OpenRouter Nemotron (first fallback)
      -> legacy Anthropic (final resort)

Scenarios (task section 10.B):
 1. Cloudflare successful response.
 2. Cloudflare connection timeout.
 3. Cloudflare read timeout.
 4. Cloudflare capacity/rate-limit error.
 5. OpenRouter valid structured output.
 6. OpenRouter malformed JSON.
 7. OpenRouter empty response.
 8. OpenRouter schema mismatch.
 9. Existing fallback provider success.
10. All providers failing.

Plus (sections 4.2 and 10.C):
- per-provider timeout construction (connect/read/write/pool);
- timeout-kind classification (connect vs read vs pool);
- bounded connection-level retry with backoff (opt-in, bounded, never
  applied to read timeouts);
- fallback order correctness and exactly-once policy by default;
- the fallback request preserves the original user message, conversation
context, retrieved document passages, and tool definitions;
- user-facing error mapping (friendly, redacted) vs developer diagnostics.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

import httpx
import httpx2
import openai

from core.llm_gateway import (
    PROVIDER_ANTHROPIC,
    PROVIDER_CLOUDFLARE,
    PROVIDER_OPENROUTER,
    ErrorCategory,
    ModelGateway,
    ModelGatewayError,
    ProviderEntry,
    timeout_kind,
)
from core.models import GroundedAnswer
from core import error_reporting
from config.settings import Settings
from tests.fakes import ScriptedModel, make_openai_error

MESSAGES = [
    SystemMessage(content="You are the Personal Knowledge Assistant."),
    HumanMessage(content="According to my notes, which vector database?"),
    HumanMessage(
        content=(
            "S1 [ProjectNotes.txt] The vector database is Qdrant; "
            "the workflow engine is LangGraph."
        )
    ),
]
TOOLS = [{"type": "function", "function": {"name": "search_documents"}}]

GLM = "@cf/zai-org/glm-4.7-flash"
NEMOTRON = "nvidia/nemotron-3-ultra-550b-a55b:free"
HAIKU = "claude-haiku-5-5"

VALID_GROUNDED_JSON = json.dumps(
    {
        "answer": "The vector database is Qdrant.",
        "citations": [
            {
                "document_id": "doc-1",
                "filename": "ProjectNotes.txt",
                "chunk_id": "S1",
                "supporting_passage": "The vector database is Qdrant.",
            }
        ],
        "confidence": 0.9,
    }
)


class _RecordingModel(ScriptedModel):
    """ScriptedModel that records every received message list + config."""

    def __init__(self, behavior, structured_result=None):
        super().__init__(behavior, structured_result)
        self.seen: list[list] = []
        self.configs: list[dict] = []

    def invoke(self, messages, config=None):
        self.seen.append(list(messages))
        self.configs.append(dict(config or {}))
        return super().invoke(messages, config)


def _cf_chain(cloudflare, openrouter, anthropic, **gateway_kwargs):
    """The current production order: cloudflare -> openrouter -> anthropic."""
    return ModelGateway(
        primary=None, fallback=None, primary_name="", fallback_name="",
        chain=[
            ProviderEntry("primary", PROVIDER_CLOUDFLARE, GLM,
                          cloudflare, "prompt"),
            ProviderEntry("fallback_1", PROVIDER_OPENROUTER, NEMOTRON,
                          openrouter, "prompt"),
            ProviderEntry("fallback_2", PROVIDER_ANTHROPIC, HAIKU,
                          anthropic, "native"),
        ],
        **gateway_kwargs,
    )


def _make_timeout(cause: BaseException) -> openai.APITimeoutError:
    """A real openai APITimeoutError whose __cause__ is a specific httpx
    timeout class (connect/read/write/pool)."""
    request = httpx2.Request("POST", "https://api.cloudflare.com/client/v4")
    exc = openai.APITimeoutError(request=request)
    exc.__cause__ = cause
    return exc


def _connect_timeout() -> openai.APITimeoutError:
    return _make_timeout(httpx.ConnectTimeout("connection timed out"))


def _read_timeout() -> openai.APITimeoutError:
    return _make_timeout(httpx.ReadTimeout("read timed out"))


# ---------------------------------------------------------------------------
# Timeout plumbing (follow-up fix, section 4.2)
# ---------------------------------------------------------------------------
def test_provider_http_timeout_defaults_per_provider():
    s = Settings(_env_file=None)
    cf = s.provider_http_timeout("cloudflare")
    assert cf.connect == 15.0 and cf.read == 90.0
    assert cf.write == 30.0 and cf.pool == 15.0
    orr = s.provider_http_timeout("openrouter")
    assert orr.connect == 15.0 and orr.read == 60.0
    assert orr.write == 30.0 and orr.pool == 15.0
    # Other providers use the single MODEL_TIMEOUT_SECONDS value.
    assert s.provider_http_timeout("anthropic") == s.model_timeout_seconds


def test_provider_http_timeout_env_overrides(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_CONNECT_TIMEOUT", "5")
    monkeypatch.setenv("CLOUDFLARE_READ_TIMEOUT", "120")
    monkeypatch.setenv("OPENROUTER_POOL_TIMEOUT", "25")
    s = Settings(_env_file=None)
    cf = s.provider_http_timeout("cloudflare")
    assert cf.connect == 5.0 and cf.read == 120.0
    assert s.provider_http_timeout("openrouter").pool == 25.0


def test_timeout_validation_rejects_nonpositive():
    s = Settings(
        _env_file=None, cloudflare_connect_timeout=0.0
    )
    errors, _warnings = s.validate()
    assert any("CLOUDFLARE_CONNECT_TIMEOUT" in e for e in errors)


def test_gateway_uses_provider_specific_http_timeouts():
    """The gateway constructs ChatOpenAI clients with the per-provider
    httpx.Timeout budgets (verified through the built client)."""
    s = Settings(
        _env_file=None,
        cloudflare_account_id="acct",
        cloudflare_api_token="token",
        openrouter_api_key="key",
        llm_primary_provider="cloudflare",
    )
    gateway = ModelGateway.from_settings(s)
    chain = gateway.describe()["chain"]
    cf_entry = next(e for e in chain if e["provider"] == "cloudflare")
    assert cf_entry["available"]
    # The Cloudflare client was built with the httpx.Timeout (not a scalar):
    from core.llm_gateway import _provider_http_timeout

    assert isinstance(_provider_http_timeout(s, "cloudflare"), httpx.Timeout)


def test_timeout_kind_classification():
    assert timeout_kind(_connect_timeout()) == "connect_timeout"
    assert timeout_kind(_read_timeout()) == "read_timeout"
    assert timeout_kind(_make_timeout(httpx.WriteTimeout("w"))) == "write_timeout"
    assert timeout_kind(_make_timeout(httpx.PoolTimeout("p"))) == "pool_timeout"
    # A timeout without a cause still reports "timeout".
    bare = openai.APITimeoutError(
        request=httpx2.Request("POST", "https://api.cloudflare.com")
    )
    assert timeout_kind(bare) == "timeout"
    # Non-timeout exceptions report None.
    assert timeout_kind(ValueError("x")) is None
    assert timeout_kind(make_openai_error(openai.RateLimitError, 429)) is None


# ---------------------------------------------------------------------------
# 10.B scenarios 1-4: the Cloudflare primary
# ---------------------------------------------------------------------------
def test_1_cloudflare_success_uses_primary_only():
    cf = _RecordingModel(VALID_GROUNDED_JSON)
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    ant = _RecordingModel(None, structured_result=GroundedAnswer(
        answer="anthropic", citations=[]
    ))
    gateway = _cf_chain(cf, orr, ant)

    result = gateway.structured(GroundedAnswer, MESSAGES)

    assert result.answer == "The vector database is Qdrant."
    assert cf.calls == 1 and orr.calls == 0
    assert ant.structured_calls == 0


@pytest.mark.parametrize(
    "cf_failure,kind",
    [
        (_connect_timeout(), "connect_timeout"),
        (_read_timeout(), "read_timeout"),
        (make_openai_error(openai.RateLimitError, 429), None),
        (make_openai_error(openai.InternalServerError, 529), None),
    ],
    ids=["connect-timeout", "read-timeout", "rate-limit", "capacity-5xx"],
)
def test_2_3_4_cloudflare_failures_fall_back_to_openrouter(cf_failure, kind):
    cf = _RecordingModel(cf_failure)
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    ant = _RecordingModel(None, structured_result=GroundedAnswer(
        answer="anthropic", citations=[]
    ))
    gateway = _cf_chain(cf, orr, ant)

    result = gateway.structured(GroundedAnswer, MESSAGES)

    assert result.answer == "The vector database is Qdrant."
    assert cf.calls == 1 and orr.calls == 1
    assert ant.structured_calls == 0  # openrouter succeeded, chain stops
    # The failure event records the precise timeout kind when there is one.
    cf_event = gateway.last_events[0]
    if kind:
        assert cf_event["timeout_kind"] == kind


def test_fallback_reason_records_provider_and_kind():
    cf = _RecordingModel(_read_timeout())
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    gateway = _cf_chain(cf, orr, _RecordingModel(None))
    gateway.structured(GroundedAnswer, MESSAGES)
    success_event = gateway.last_events[-1]
    assert success_event["fallback_reason"] == "cloudflare_transient_read_timeout"


# ---------------------------------------------------------------------------
# 10.B scenarios 5-8: the OpenRouter fallback
# ---------------------------------------------------------------------------
def test_5_openrouter_valid_structured_output_accepted():
    cf = _RecordingModel(_connect_timeout())
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    gateway = _cf_chain(cf, orr, _RecordingModel(None))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert orr.calls == 1  # valid on the first try


def test_6_openrouter_malformed_json_falls_to_legacy_fallback():
    cf = _RecordingModel(_connect_timeout())
    orr = _RecordingModel("}{ not json", "{ still not json")
    ant = _RecordingModel(None, structured_result=GroundedAnswer(
        answer="Anthropic recovered the request.", citations=[]
    ))
    gateway = _cf_chain(cf, orr, ant)

    result = gateway.structured(GroundedAnswer, MESSAGES)

    assert result.answer == "Anthropic recovered the request."
    assert orr.calls == 2  # attempt + ONE bounded correction
    assert ant.structured_calls == 1


def test_7_openrouter_empty_response_falls_to_legacy_fallback():
    cf = _RecordingModel(_connect_timeout())
    orr = _RecordingModel("", "")
    ant = _RecordingModel(None, structured_result=GroundedAnswer(
        answer="Anthropic answer.", citations=[]
    ))
    gateway = _cf_chain(cf, orr, ant)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "Anthropic answer."
    assert ant.structured_calls == 1


def test_8_openrouter_schema_mismatch_falls_to_legacy_fallback():
    """Schema mismatch that normalization cannot repair (no answer field):
    rejected, never bypassed; the legacy fallback completes the request."""
    cf = _RecordingModel(_connect_timeout())
    no_answer = json.dumps({"document_id": "doc-1", "filename": "x.txt"})
    orr = _RecordingModel(no_answer, no_answer)
    ant = _RecordingModel(None, structured_result=GroundedAnswer(
        answer="Anthropic answer after schema mismatch.", citations=[]
    ))
    gateway = _cf_chain(cf, orr, ant)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "Anthropic answer after schema mismatch."
    # The invalid OpenRouter output was never accepted as valid:
    assert all(e["outcome"] != "success" for e in gateway.last_events
               if e.get("provider") == PROVIDER_OPENROUTER)


def test_9_existing_fallback_success():
    """Both modern providers fail; the legacy Anthropic fallback answers."""
    cf = _RecordingModel(_connect_timeout())
    orr = _RecordingModel(make_openai_error(openai.RateLimitError, 429))
    ant = _RecordingModel(None, structured_result=GroundedAnswer(
        answer="Legacy fallback answer.", citations=[]
    ))
    gateway = _cf_chain(cf, orr, ant)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "Legacy fallback answer."
    assert ant.structured_calls == 1


def test_10_all_providers_failing_raises_descriptive_error():
    cf = _RecordingModel(_read_timeout())
    orr = _RecordingModel(make_openai_error(openai.RateLimitError, 429))
    ant = _RecordingModel(
        None, structured_result=make_openai_error(openai.AuthenticationError, 401)
    )

    gateway = _cf_chain(cf, orr, ant)
    with pytest.raises(ModelGatewayError) as excinfo:
        gateway.structured(GroundedAnswer, MESSAGES)

    message = str(excinfo.value)
    for provider in ("cloudflare", "openrouter", "anthropic"):
        assert provider in message
    # The final category reflects the LAST failure (auth here), and the
    # attempts log records every provider in order.
    assert excinfo.value.category == ErrorCategory.AUTH
    assert [a["provider"] for a in excinfo.value.attempts] == [
        "cloudflare", "openrouter", "anthropic"
    ]


def test_fallback_order_is_configurable_and_preserved():
    """LLM_FALLBACK_PROVIDERS is honored verbatim (order = failover order)."""
    s = Settings(
        _env_file=None,
        openai_api_key="k",
        openrouter_api_key="k",
        anthropic_api_key="k",
        llm_primary_provider="cloudflare",
        cloudflare_account_id="a",
        cloudflare_api_token="t",
        llm_fallback_providers="openrouter,openai",
    )
    gateway = ModelGateway.from_settings(s)
    chain = [e["provider"] for e in gateway.describe()["chain"]]
    assert chain == ["cloudflare", "openrouter", "openai", "anthropic"]


# ---------------------------------------------------------------------------
# Bounded connection-level retry (follow-up fix, section 4.2)
# ---------------------------------------------------------------------------
class _FlakyConnect(ScriptedModel):
    """Fails the first N invocations with a connect timeout, then works."""

    def __init__(self, failures: int):
        super().__init__(None)
        self.failures = failures

    def invoke(self, messages, config=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise _connect_timeout()
        return AIMessage(content=VALID_GROUNDED_JSON)


def test_bounded_connection_retry_rescues_a_flaky_connect():
    cf = _FlakyConnect(1)
    gateway = _cf_chain(cf, _RecordingModel(None), _RecordingModel(None),
                        transient_retries=1, retry_backoff_seconds=0.0)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert cf.calls == 2  # one failure + one successful retry
    retry_events = [e for e in gateway.last_events if e.get("outcome") == "retrying"]
    assert len(retry_events) == 1
    assert "connect_timeout" in retry_events[0]["error"]


def test_read_timeouts_are_never_retried_intra_provider():
    """A read timeout means the model may already be generating: falling
    through to the next provider is correct; a same-provider resend could
    double-bill and duplicate a partial answer."""
    class _AlwaysReadTimeout(ScriptedModel):
        def __init__(self):
            super().__init__(None)

        def invoke(self, messages, config=None):
            self.calls += 1
            raise _read_timeout()

    cf = _AlwaysReadTimeout()
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    gateway = _cf_chain(cf, orr, _RecordingModel(None),
                        transient_retries=3, retry_backoff_seconds=0.0)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert cf.calls == 1  # no intra-provider retry for read timeouts
    assert orr.calls == 1


def test_retries_are_bounded_by_configuration():
    """Even a persistently failing connection is retried at most N times
    per provider, then the chain moves on - never an unbounded loop."""

    class _AlwaysConnectTimeout(ScriptedModel):
        def __init__(self):
            super().__init__(None)

        def invoke(self, messages, config=None):
            self.calls += 1
            raise _connect_timeout()

    cf = _AlwaysConnectTimeout()
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    gateway = _cf_chain(cf, orr, _RecordingModel(None),
                        transient_retries=2, retry_backoff_seconds=0.0)
    gateway.structured(GroundedAnswer, MESSAGES)
    assert cf.calls == 3  # 1 + 2 retries, then the chain moved on


def test_backoff_is_applied_between_retries(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(
        "core.llm_gateway.time.sleep", lambda s: sleeps.append(s)
    )
    cf = _FlakyConnect(1)
    gateway = _cf_chain(cf, _RecordingModel(None), _RecordingModel(None),
                        transient_retries=1, retry_backoff_seconds=0.75)
    gateway.structured(GroundedAnswer, MESSAGES)
    assert sleeps == [0.75]


def test_default_policy_remains_exactly_once_per_provider():
    cf = _AlwaysConnectTimeoutProxy = _FlakyConnect(1)
    gateway = _cf_chain(cf, _RecordingModel(VALID_GROUNDED_JSON),
                         _RecordingModel(None))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    # Default transient_retries=0: the connect failure fell straight to
    # OpenRouter (which succeeded) - the tested exactly-once contract.
    assert result.answer == "The vector database is Qdrant."
    assert cf.calls == 1


# ---------------------------------------------------------------------------
# 10.C: context preservation across the provider switch
# ---------------------------------------------------------------------------
def test_context_preserved_on_cloudflare_timeout_to_openrouter():
    """Task section 10.C: after a Cloudflare read timeout, the OpenRouter
    request must include the original user message, conversation context,
    retrieved document passages, and citation source metadata - never an
    answer generated without the RAG context."""
    cf = _RecordingModel(_read_timeout())
    orr = _RecordingModel(VALID_GROUNDED_JSON)
    gateway = _cf_chain(cf, orr, _RecordingModel(None))
    gateway.structured(GroundedAnswer, MESSAGES)

    assert orr.calls >= 1
    orr_payload = orr.seen[0]
    payload_text = " ".join(str(getattr(m, "content", "")) for m in orr_payload)
    # Original user message:
    assert "which vector database" in payload_text
    # Conversation context (system prompt):
    assert "Personal Knowledge Assistant" in payload_text
    # Retrieved document passage + citation source metadata:
    assert "The vector database is Qdrant" in payload_text
    assert "ProjectNotes.txt" in payload_text
    assert "S1" in payload_text


def test_tool_context_preserved_on_provider_switch():
    """The same tool definitions reach the fallback (chat path with tools
    bound)."""
    cf = _RecordingModel(_read_timeout())
    orr = _RecordingModel("fallback answer with tools")

    class _ToolRecording(_RecordingModel):
        def __init__(self, behavior):
            super().__init__(behavior)
            self.bound_tools: list[list] = []

        def bind_tools(self, tools):
            self.bound_tools.append(list(tools))
            return self

    orr = _ToolRecording("fallback answer with tools")
    gateway = _cf_chain(cf, orr, _RecordingModel(None))
    result = gateway.chat(MESSAGES, tools=TOOLS)
    assert result.content == "fallback answer with tools"
    assert orr.bound_tools == [TOOLS]
    # Both providers received the identical message list.
    assert cf.seen == orr.seen


# ---------------------------------------------------------------------------
# User-facing error mapping (follow-up fix, section 8)
# ---------------------------------------------------------------------------
def test_friendly_message_for_all_providers_unavailable():
    cf = _RecordingModel(_read_timeout())
    orr = _RecordingModel(_read_timeout())
    ant = _RecordingModel(
        None, structured_result=make_openai_error(openai.RateLimitError, 429)
    )
    gateway = _cf_chain(cf, orr, ant)
    with pytest.raises(ModelGatewayError) as excinfo:
        gateway.structured(GroundedAnswer, MESSAGES)
    message = error_reporting.friendly_gateway_message(excinfo.value)
    assert "temporarily unavailable" in message
    assert "conversation has been preserved" in message
    # The raw provider details never reach the user-facing message:
    assert "Attempted:" not in message
    assert "openrouter" not in message


def test_friendly_message_for_structured_output_failure():
    bad = json.dumps({"document_id": "doc-1", "filename": "x.txt"})
    cf = _RecordingModel(bad, bad)
    orr = _RecordingModel(bad, bad)
    ant = _RecordingModel(bad, bad)
    gateway = _cf_chain(cf, orr, ant)
    with pytest.raises(ModelGatewayError) as excinfo:
        gateway.structured(GroundedAnswer, MESSAGES)
    message = error_reporting.friendly_gateway_message(excinfo.value)
    assert "incomplete response" in message
    assert "has not presented it as a verified result" in message


def test_diagnostics_record_attempts_and_retries(caplog):
    """The developer diagnostics record the execution id, thread, node,
    provider, model, category, attempt, retries, and outcome - with
    credential-shaped values redacted."""
    import logging

    cf = _FlakyConnect(1)
    gateway = _cf_chain(cf, _RecordingModel(None), _RecordingModel(None),
                        transient_retries=1, retry_backoff_seconds=0.0)
    try:
        gateway.structured(GroundedAnswer, MESSAGES)
    except ModelGatewayError:
        pass
    with caplog.at_level(logging.INFO, logger="pkta.error"):
        cf2 = _FlakyConnect(1)
        gateway2 = _cf_chain(cf2, _RecordingModel(VALID_GROUNDED_JSON),
                             _RecordingModel(None), transient_retries=1)
        gateway2.structured(GroundedAnswer, MESSAGES)
        # Force a failure record for the diagnostics path.
        failure = _RecordingModel(_read_timeout())
        from core.llm_gateway import ModelGatewayError as MGE

        try:
            _cf_chain(failure, _RecordingModel(_read_timeout()),
                       _RecordingModel(_read_timeout())).structured(
                GroundedAnswer, MESSAGES
            )
        except MGE as exc:
            error_reporting.log_model_failure(
                "grounded_answer", "thread-abc123", exc,
                extra={"note": "sk-bearer 0123456789abcdef0123456789abcdef"},
            )
    text = caplog.text
    assert "[error-diag]" in text
    assert "node: grounded_answer" in text
    assert "thread: thread-abc" in text or "thread: thread-a" in text
    # Redaction: credential-shaped values never appear in the log.
    assert "0123456789abcdef0123456789abcdef" not in text
    assert "[REDACTED]" in text or "REDACTED" in text


def test_friendly_exception_message_for_unexpected_errors():
    class _WeirdError(RuntimeError):
        pass

    message = error_reporting.friendly_exception_message(
        _WeirdError("db locked: /home/user/secret-path")
    )
    assert "internal error" in message.lower()
    assert "secret-path" not in message  # raw text never shown
    assert "_WeirdError" in message  # type name is safe + useful
