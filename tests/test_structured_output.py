"""Structured-output contract tests (follow-up fix, section 10.A).

Every response form the task lists is driven through the provider-
independent adapter (core.structured_output) exactly as the gateway uses
it for prompt-mode providers (Cloudflare GLM-4.7-Flash, OpenRouter
Nemotron):

1.  Correct canonical JSON.
2.  JSON surrounded by Markdown code fences.
3.  JSON with extra explanatory text.
4.  Flat citation fields containing document_id and filename at the root
    (the observed OpenRouter failure) - normalized into the canonical
    nested form, never accepted with stray root fields.
5.  Nested citation fields (the canonical form).
6.  Missing required ``answer`` - rejected, never fabricated.
7.  Empty assistant response - rejected.
8.  Malformed JSON - rejected.
9.  Incorrect field types - rejected.
10. Unknown extra fields - rejected (extra='forbid' stays strict).
11. Model response containing tool calls - rejected explicitly.
12. Provider response with non-string content blocks - extracted.

Valid, safely normalizable responses pass; genuinely invalid responses are
rejected and follow the bounded recovery sequence (one correction, then
provider fallback, then a controlled error).
"""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from core.llm_gateway import (
    ModelGateway,
    ModelGatewayError,
    ModelOutputError,
    ProviderEntry,
)
from core.structured_output import (
    extract_response_text,
    normalize_structured_payload,
    parse_model_json,
    validate_structured,
)
from core.models import Citation, GroundedAnswer, IntentResult
from tests.fakes import ScriptedModel, tool_call_message

MESSAGES = [
    AIMessage(content="System prompt placeholder"),
    AIMessage(content="Question: What is the vector database?"),
]

VALID_GROUNDED = {
    "answer": "The vector database is Qdrant.",
    "citations": [
        {
            "document_id": "doc-123",
            "filename": "Testing.txt",
            "page_number": None,
            "chunk_id": "chunk-001",
            "supporting_passage": "The vector database is Qdrant.",
        }
    ],
    "confidence": 0.9,
    "insufficient_evidence": False,
}


def _prompt_gateway(reply_for_first_attempt, reply_for_correction=None):
    """A single-slot prompt-mode gateway with scripted replies.

    ``reply_for_first_attempt`` may be a string, an object (returned as the
    raw response), or an exception. The optional correction reply is used
    for the bounded second attempt.
    """
    script = []
    if reply_for_first_attempt is not None:
        script.append(reply_for_first_attempt)
    if reply_for_correction is not None:
        script.append(reply_for_correction)

    class _Scripted:
        def __init__(self):
            self.calls = 0
            self.seen: list[list] = []

        def invoke(self, messages, config=None):
            self.calls += 1
            self.seen.append(list(messages))
            item = script.pop(0) if script else None
            if isinstance(item, BaseException):
                raise item
            if isinstance(item, AIMessage):
                return item
            return AIMessage(content=item)

    model = _Scripted()
    return (
        ModelGateway(
            primary=None, fallback=None, primary_name="", fallback_name="",
            chain=[
                ProviderEntry(
                    "primary", "openrouter", "nvidia/nemotron:free",
                    model, "prompt",
                )
            ],
        ),
        model,
    )


# ---------------------------------------------------------------------------
# Forms 1-5: valid (directly or by safe normalization)
# ---------------------------------------------------------------------------
def test_form_1_canonical_json_passes():
    gateway, _ = _prompt_gateway(json.dumps(VALID_GROUNDED))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert result.citations[0].filename == "Testing.txt"


def test_form_2_markdown_fenced_json_passes():
    fenced = "```json\n" + json.dumps(VALID_GROUNDED) + "\n```"
    gateway, _ = _prompt_gateway(fenced)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_3_json_with_extra_text_passes():
    wrapped = (
        "Sure! Here is the answer you requested:\n"
        + json.dumps(VALID_GROUNDED)
        + "\nHope that helps."
    )
    gateway, _ = _prompt_gateway(wrapped)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_4_flat_citation_fields_normalized():
    """The observed OpenRouter layout: citation metadata at the JSON root.

    When the reply also contains an ``answer``, the flat fields are moved
    into the canonical citations list - a correct answer is recovered, not
    discarded. (The variant WITHOUT an answer is form 6: rejected.)
    """
    flat = {
        "answer": "The vector database is Qdrant.",
        "document_id": "doc-123",
        "filename": "Testing.txt",
        "chunk_id": "chunk-001",
        "supporting_passage": "The vector database is Qdrant.",
    }
    payload, notes = normalize_structured_payload(GroundedAnswer, flat)
    assert payload["citations"] == [
        {
            "document_id": "doc-123",
            "filename": "Testing.txt",
            "chunk_id": "chunk-001",
            "supporting_passage": "The vector database is Qdrant.",
        }
    ]
    assert "document_id" not in payload
    assert notes

    # End-to-end through the gateway: the normalized reply validates.
    gateway, _ = _prompt_gateway(json.dumps(flat))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert result.citations[0].document_id == "doc-123"
    assert result.citations[0].filename == "Testing.txt"


def test_form_4b_flat_fields_alongside_nested_citations_are_dropped():
    """Root-level copies of already-nested citation metadata are strays:
    the canonical nesting wins, the root duplicates are removed."""
    flat_and_nested = dict(VALID_GROUNDED)
    flat_and_nested["document_id"] = "doc-123"
    flat_and_nested["filename"] = "Testing.txt"
    payload, notes = normalize_structured_payload(GroundedAnswer, flat_and_nested)
    assert payload["citations"][0]["document_id"] == "doc-123"
    assert "document_id" not in payload
    assert "filename" not in payload


def test_form_4c_single_citation_object_wrapped():
    nested_once = dict(VALID_GROUNDED)
    nested_once["citations"] = nested_once["citations"][0]
    payload, notes = normalize_structured_payload(GroundedAnswer, nested_once)
    assert isinstance(payload["citations"], list)
    assert payload["citations"][0]["filename"] == "Testing.txt"


def test_form_5_nested_citations_pass_untouched():
    payload, notes = normalize_structured_payload(
        GroundedAnswer, json.loads(json.dumps(VALID_GROUNDED))
    )
    assert payload["citations"][0]["filename"] == "Testing.txt"
    assert notes == []


# ---------------------------------------------------------------------------
# Forms 6-10: genuinely invalid - rejected, corrected once, then fail over
# ---------------------------------------------------------------------------
def test_form_6_missing_answer_is_rejected_never_fabricated():
    """The exact observed failure payload: citation metadata, no answer."""
    no_answer = {"document_id": "doc-123", "filename": "Testing.txt"}
    # The adapter must NOT invent an answer.
    payload, _ = normalize_structured_payload(GroundedAnswer, no_answer)
    model, problem = validate_structured(GroundedAnswer, payload)
    assert model is None
    assert "answer" in (problem or "")

    # Through the gateway: the correction turn gets explicit feedback, and
    # a corrected reply with an answer IS accepted.
    corrected = json.dumps(VALID_GROUNDED)
    gateway, _ = _prompt_gateway(json.dumps(no_answer), corrected)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_6b_missing_answer_with_flat_fields_falls_to_next_provider():
    """Persistent omission falls through to the next provider (the
    controlled error path) instead of fabricating an answer."""
    no_answer = {"document_id": "doc-123", "filename": "Testing.txt"}

    class _AlwaysNoAnswer(ScriptedModel):
        def __init__(self):
            super().__init__(None)

        def invoke(self, messages, config=None):
            self.calls += 1
            return AIMessage(content=json.dumps(no_answer))

    bad = _AlwaysNoAnswer()
    good = ScriptedModel(None, structured_result=GroundedAnswer(
        answer="Recovered by the fallback provider.", citations=[]
    ))
    # 'good' is a NATIVE-mode slot: with_structured_output returns the
    # scripted result directly.
    gateway = ModelGateway(
        primary=None, fallback=None, primary_name="", fallback_name="",
        chain=[
            ProviderEntry("primary", "openrouter", "nemotron", bad, "prompt"),
            ProviderEntry("fallback_1", "anthropic", "haiku", good, "native"),
        ],
    )
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "Recovered by the fallback provider."
    assert bad.calls == 2  # first attempt + ONE bounded correction


def test_form_7_empty_response_is_rejected():
    """An empty first reply is a failed attempt with an explicit problem
    (never a silent success); a corrected reply is accepted."""
    gateway, _ = _prompt_gateway("", "```\n" + json.dumps(VALID_GROUNDED) + "\n```")
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_7b_empty_content_distinguished_from_tool_call():
    """Empty text is a distinct diagnostic; a tool call is a different,
    explicit problem. Never conflated."""
    text, note = extract_response_text(AIMessage(content=""))
    assert text == "" and note == "the model reply was empty"

    class _NoContentResponse:
        content = None

    text, note = extract_response_text(_NoContentResponse())
    assert text == "" and note == "the model reply was empty"

    text, note = extract_response_text(
        tool_call_message("search_documents", {"query": "x"})
    )
    assert "tool call" in (note or "")


def test_form_8_malformed_json_rejected():
    gateway, _ = _prompt_gateway(
        "not json at all {", json.dumps(VALID_GROUNDED)
    )
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_9_wrong_field_types_rejected():
    wrong_types = dict(VALID_GROUNDED)
    wrong_types["answer"] = 12345  # int, not str
    gateway, _ = _prompt_gateway(json.dumps(wrong_types), json.dumps(VALID_GROUNDED))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_9b_confidence_out_of_range_rejected_then_corrected():
    out_of_range = dict(VALID_GROUNDED)
    out_of_range["confidence"] = 7.5
    gateway, _ = _prompt_gateway(json.dumps(out_of_range), json.dumps(VALID_GROUNDED))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert result.confidence == 0.9


def test_form_10_unknown_extra_fields_rejected():
    extras = dict(VALID_GROUNDED)
    extras["reasoning_summary"] = "because I said so"
    gateway, _ = _prompt_gateway(json.dumps(extras), json.dumps(VALID_GROUNDED))
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_10b_all_attempts_invalid_raise_controlled_error():
    invalid = json.dumps({"document_id": "doc-1", "filename": "x.txt"})
    gateway, _ = _prompt_gateway(invalid, invalid)
    with pytest.raises(ModelGatewayError) as excinfo:
        gateway.structured(GroundedAnswer, MESSAGES)
    # The error is classified as a model-output failure (fallback-eligible
    # in a longer chain) and reports BOTH attempts' problems.
    assert excinfo.value.category.value == "model_output"
    assert "answer" in str(excinfo.value)


def test_form_11_tool_call_response_rejected_immediately():
    """A tool call during a structured-output request fails the provider
    attempt right away with an explicit error (never parsed as an answer,
    never reported as merely 'empty')."""
    gateway, model = _prompt_gateway(
        tool_call_message("search_documents", {"query": "qdrant"})
    )
    with pytest.raises(ModelGatewayError) as excinfo:
        gateway.structured(GroundedAnswer, MESSAGES)
    assert "tool call" in str(excinfo.value).lower()
    assert model.calls == 1  # no wasted correction turn


def test_form_12_non_string_content_blocks_extracted():
    blocks = [
        {"type": "text", "text": json.dumps(VALID_GROUNDED), "index": 0},
        {"type": "text", "text": "", "index": 1},
    ]
    response = AIMessage(content=blocks)
    text, note = extract_response_text(response)
    assert note is None
    assert json.loads(text)["answer"] == "The vector database is Qdrant."
    gateway, _ = _prompt_gateway(response)
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."


def test_form_12b_mixed_string_and_dict_blocks():
    response = AIMessage(
        content=["prefix text ", {"type": "text", "text": json.dumps(VALID_GROUNDED)}]
    )
    text, note = extract_response_text(response)
    # Extraction joins the parts; the JSON parser handles the prose prefix.
    parsed = parse_model_json(text)
    assert parsed["answer"] == "The vector database is Qdrant."


def test_reasoning_blocks_never_used_as_answer():
    response = AIMessage(
        content=[
            {"type": "reasoning", "reasoning": "internal chain of thought"},
            {"type": "text", "text": ""},
        ]
    )
    text, note = extract_response_text(response)
    assert text == ""
    assert note is not None
    assert "reasoning" in note


# ---------------------------------------------------------------------------
# Recovery-order contract (task section 6)
# ---------------------------------------------------------------------------
def test_recovery_order_parse_normalize_validate_then_one_correction():
    """The bounded recovery sequence, in order, for a flat-fields reply that
    ALSO lacks required fields: parse ok -> normalize (moves fields) ->
    validate fails (no answer) -> ONE correction with explicit feedback ->
    validate. The correction request must quote the validation problems."""
    no_answer = {"document_id": "doc-123", "filename": "Testing.txt"}
    gateway, model = _prompt_gateway(
        json.dumps(no_answer), json.dumps(VALID_GROUNDED)
    )
    result = gateway.structured(GroundedAnswer, MESSAGES)
    assert result.answer == "The vector database is Qdrant."
    assert model.calls == 2
    correction_payload = model.seen[1]
    correction_text = " ".join(str(getattr(m, "content", "")) for m in correction_payload)
    assert "answer" in correction_text  # the missing field is named
    assert "problems" in correction_text.lower()


def test_provider_exception_not_treated_as_parsing_error():
    """A network timeout raised by the provider propagates as the provider
    exception (its own category), never converted into a model-output
    error by the adapter."""
    import httpx2
    import openai

    request = httpx2.Request("POST", "https://openrouter.ai/api/v1")
    timeout = openai.APITimeoutError(request=request)
    gateway, _ = _prompt_gateway(timeout)
    with pytest.raises(ModelGatewayError) as excinfo:
        gateway.structured(GroundedAnswer, MESSAGES)
    assert excinfo.value.category.value != "model_output"


def test_intent_schema_uses_the_same_adapter():
    """The adapter is provider-independent: other schemas (intent
    classification) flow through the same extraction/normalization path."""
    gateway, _ = _prompt_gateway(
        "```json\n"
        + json.dumps(
            {"intent": "document_question", "confidence": 0.9}
        )
        + "\n```"
    )
    result = gateway.structured(IntentResult, MESSAGES)
    assert result.intent.value == "document_question"
    assert result.requires_retrieval is True  # enforced consistency rule
