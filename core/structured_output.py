"""Provider-independent structured-output adapter (follow-up fix, sections 5-6).

One canonical response contract for every provider (follow-up fix 5.3):
all providers - Cloudflare GLM-4.7-Flash, OpenRouter Nemotron, OpenAI,
Anthropic - produce data validated against the SAME application-level
Pydantic schemas (core.models). This module owns everything between a raw
provider response and a validated model instance:

    raw provider response
        |
        extract the actual response content      (extract_response_text)
        |
        parse the JSON payload                    (parse_model_json)
        |
        normalize known legacy field layouts     (normalize_structured_payload)
        |
        validate with the canonical Pydantic schema (validate_structured)
        |
        return the canonical model instance

Design rules (task sections 5.4-5.6):
- Response extraction must handle string content, list content blocks,
  tool-call responses, and provider-specific metadata; an empty text field
  is never silently treated as a complete answer, and internal reasoning
  text is NEVER used as a substitute for the final answer.
- JSON parsing handles plain JSON, Markdown code fences, and JSON embedded
  in surrounding prose, using a proper scanner (balanced candidates), not
  fragile regular expressions.
- Legacy normalization converts KNOWN, unambiguous layouts (flat citation
  fields at the JSON root) into the canonical nested form. It never
  invents missing required fields: a reply without "answer" is rejected,
  corrected once, and then falls through to the next provider - never
  fabricated into an answer.
- Validation is strict (extra="forbid" schemas stay strict); invalid output
  is never accepted. One bounded correction attempt feeds the exact
  problems back to the model; persistent failure raises ModelOutputError,
  which the gateway treats as a fallback-eligible model-output failure.
- Provider/network errors stay provider errors: this module never
  classifies, retries, or swallows them.
"""

from __future__ import annotations

import json
import re
from typing import Any, Sequence

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError


class ModelOutputError(Exception):
    """The model returned a malformed or incomplete response."""


# ---------------------------------------------------------------------------
# 1. Response-content extraction (follow-up fix, section 5.4)
# ---------------------------------------------------------------------------
#: Content-block "type" values that carry reasoning rather than the final
#: answer. Reasoning text is deliberately NEVER used as the answer.
_REASONING_BLOCK_TYPES = {
    "reasoning", "reasoning_content", "thinking", "thought",
}

#: Keys a content-block dict may carry its text in, beyond the standard
#: OpenAI-compatible "text" key.
_BLOCK_TEXT_KEYS = ("text", "output_text", "content")


def response_has_tool_calls(response: Any) -> bool:
    """True when the response carries tool/function calls instead of text."""
    if getattr(response, "tool_calls", None):
        return True
    kwargs = getattr(response, "additional_kwargs", None)
    return isinstance(kwargs, dict) and bool(kwargs.get("function_call"))


def extract_response_text(response: Any) -> tuple[str, str | None]:
    """Extract the final-answer text of a provider response.

    Returns ``(text, note)``: ``text`` is everything in the response that
    counts as answer content ("" when there is none), and ``note`` is a
    short diagnostic when the response carried no answer text at all (or
    carried something that is not an answer, such as a tool call or only
    reasoning blocks).

    Handles:
    - plain string ``content``;
    - list content blocks: bare strings, ``{"type": "text", "text": ...}``
      and provider variants with other text keys; reasoning blocks are
      skipped and never used as the answer;
    - responses containing tool calls / function calls: reported as an
      explicit problem (never parsed as an answer);
    - objects without a ``content`` attribute (e.g. a raw string) - used
      directly, so a string returned by a scripted test model still works.
    """
    tool_calls = getattr(response, "tool_calls", None)
    function_call = getattr(response, "additional_kwargs", {}).get(
        "function_call"
    ) if isinstance(getattr(response, "additional_kwargs", None), dict) else None
    content = getattr(response, "content", None)

    if tool_calls or function_call:
        return (
            "",
            "the model returned a tool call instead of the required JSON "
            "reply (tool calls are not a valid structured-output response)",
        )

    if isinstance(content, str):
        return (content, None if content.strip() else "the model reply was empty")

    if isinstance(content, list):
        parts: list[str] = []
        saw_reasoning = False
        for part in content:
            if isinstance(part, str):
                parts.append(part)
                continue
            if isinstance(part, dict):
                part_type = str(part.get("type") or "").lower()
                if part_type in _REASONING_BLOCK_TYPES or any(
                    part.get(key) is not None
                    for key in ("reasoning", "reasoning_content")
                ):
                    saw_reasoning = True
                    continue
                for key in _BLOCK_TEXT_KEYS:
                    value = part.get(key)
                    if isinstance(value, str):
                        parts.append(value)
                        break
                else:
                    if isinstance(part.get("text"), list):
                        for sub in part["text"]:
                            if isinstance(sub, str):
                                parts.append(sub)
                            elif isinstance(sub, dict) and isinstance(
                                sub.get("text"), str
                            ):
                                parts.append(sub["text"])
        text = "".join(parts)
        if not text.strip() and saw_reasoning:
            return (
                "",
                "the model reply contained only reasoning text, no final "
                "answer (internal reasoning is never used as the answer)",
            )
        return (text, None if text.strip() else "the model reply was empty")

    if content is None:
        # No text field at all: an explicit, distinct diagnostic (never
        # silently treated as a successful empty answer).
        return ("", "the model reply was empty")
    if isinstance(response, str):
        return (response, None if response.strip() else "the model reply was empty")
    return (str(content), None)


def _message_text(response: Any) -> str:
    """Backward-compatible text extraction (text only, no diagnostics)."""
    return extract_response_text(response)[0]


# ---------------------------------------------------------------------------
# 2. JSON parsing (follow-up fix, section 5.4)
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\r?\n?(.*?)```", re.DOTALL)
_MAX_BALANCED_CANDIDATES = 20


def _balanced_json_candidates(text: str) -> list[str]:
    """Return balanced ``{...}`` / ``[...]`` substrings, outermost first.

    Used to recover a JSON object that the model embedded in surrounding
    prose despite the instructions. A proper scanner (string-aware,
    brace-balanced) - not a fragile regular expression.
    """
    candidates: list[str] = []
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = text.find(start_char)
        while start != -1 and len(candidates) < _MAX_BALANCED_CANDIDATES:
            depth = 0
            in_string = False
            escaped = False
            for index in range(start, len(text)):
                char = text[index]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    continue
                if char == '"':
                    in_string = True
                elif char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1
                    if depth == 0:
                        candidates.append(text[start : index + 1])
                        break
            start = text.find(start_char, start + 1)
    return candidates


def parse_model_json(text: str) -> Any:
    """Parse the JSON payload out of a raw model reply.

    Tries, in order: the whole reply, every Markdown code-fence body
    (```` ```json ... ``` ```` or plain fences), then balanced JSON objects
    found inside the text. Raises ``ValueError`` when nothing parses, so
    callers can treat it as a model-output failure.
    """
    if text is None:
        raise ValueError("the model reply was empty")
    stripped = text.strip()
    if not stripped:
        raise ValueError("the model reply was empty")

    candidates: list[str] = [stripped]
    for match in _FENCE_RE.finditer(stripped):
        candidates.append(match.group(1).strip())
    candidates.extend(_balanced_json_candidates(stripped))

    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    raise ValueError("no valid JSON found in the model reply")


# ---------------------------------------------------------------------------
# 3. Legacy-layout normalization (follow-up fix, section 5.4)
# ---------------------------------------------------------------------------
#: Fields that belong INSIDE a citation object. Their appearance at the JSON
#: root is the observed legacy/provider layout ("document_id"/"filename at
#: the top level"), and moving them into the citations list is unambiguous.
_FLAT_CITATION_FIELDS = (
    "document_id", "filename", "page_number", "section",
    "chunk_id", "supporting_passage", "score",
)


def normalize_structured_payload(
    schema: type[BaseModel], payload: Any
) -> tuple[Any, list[str]]:
    """Normalize KNOWN legacy response layouts into the canonical form.

    Returns ``(payload, notes)``. Rules (only unambiguous, tested cases):

    1. Flat citation fields at the JSON root (document_id, filename, ...)
       with no citations list -> moved into ``citations: [ {...} ]``.
       With an existing citations list, the stray root copies are dropped
       (the nested form is the canonical one).
    2. ``citations`` given as a single object instead of a list -> wrapped.

    Everything else passes through untouched for strict validation. A
    payload missing required fields (e.g. no ``answer``) is NOT repaired
    here: no required value is ever fabricated.
    """
    notes: list[str] = []
    if not isinstance(payload, dict):
        return payload, notes
    has_citations_field = "citations" in getattr(schema, "model_fields", {})

    data = dict(payload)
    if has_citations_field:
        flat = {
            key: data[key]
            for key in _FLAT_CITATION_FIELDS
            if key in data
        }
        if flat:
            citations = data.get("citations")
            if citations is None or (
                isinstance(citations, list) and not citations
            ):
                for key in flat:
                    data.pop(key)
                data["citations"] = [dict(flat)]
                notes.append(
                    "moved flat citation fields "
                    f"({', '.join(sorted(flat))}) into the citations list"
                )
            elif isinstance(citations, list):
                # Root-level copies of fields that already exist nested:
                # drop the strays, keep the canonical nesting.
                for key in flat:
                    data.pop(key)
                notes.append(
                    "dropped citation metadata duplicated at the JSON root"
                )
        if isinstance(data.get("citations"), dict):
            data["citations"] = [data["citations"]]
            notes.append("wrapped a single citation object into the list")
    return data, notes


# ---------------------------------------------------------------------------
# 4. Validation (the canonical contract, unchanged and strict)
# ---------------------------------------------------------------------------
def _summarize_validation_error(exc: ValidationError) -> str:
    """A compact, non-sensitive summary of a Pydantic validation error."""
    parts: list[str] = []
    for error in exc.errors()[:5]:
        location = ".".join(str(piece) for piece in error.get("loc", ()))
        parts.append(f"{location or '(root)'}: {error.get('msg', 'invalid value')}")
    return "; ".join(parts)


def validate_structured(
    schema: type[BaseModel], payload: Any
) -> tuple[BaseModel | None, str | None]:
    """Validate ``payload`` against the canonical schema.

    Returns ``(model, problem)``: exactly one is non-None.
    """
    try:
        return schema.model_validate(payload), None
    except ValidationError as exc:
        return None, "schema validation failed (" + _summarize_validation_error(exc) + ")"


# ---------------------------------------------------------------------------
# 5. The shared JSON contract appended for prompt-mode providers
# ---------------------------------------------------------------------------
def json_contract(schema: type[BaseModel]) -> str:
    """The strict JSON output instruction appended for prompt-mode providers.

    One shared contract for every provider: the instruction block is
    derived from the SAME Pydantic schema the app validates with, so the
    prompt and the validator can never drift apart (follow-up fix 5.5).
    """
    schema_json = json.dumps(
        schema.model_json_schema(), indent=2, ensure_ascii=False
    )
    return (
        "OUTPUT FORMAT REQUIREMENTS (strict):\n"
        "1. Your entire reply must be a single JSON object. No explanations, "
        "no Markdown code fences, and no text before or after the JSON. "
        "An empty reply is not a valid answer.\n"
        "2. The JSON object must conform to this JSON Schema:\n"
        f"{schema_json}\n"
        "3. Use the exact enum values listed in the schema. Format dates as "
        "YYYY-MM-DD strings. Use null for optional values you omit. Do not "
        "invent fields that are not in the schema.\n"
        "4. Fields that the schema lists inside a nested object (for "
        "example, each element of a citations array) must appear INSIDE "
        "that nested object, never duplicated at the top level of the JSON.\n"
        "5. Do not call tools or functions in this reply - reply with the "
        "JSON object only."
    )


# ---------------------------------------------------------------------------
# 6. The prompt-mode structured-output runnable (the recovery pipeline)
# ---------------------------------------------------------------------------
class PromptStructuredRunnable:
    """Structured output for models without native schema enforcement.

    Strategy (compatible with endpoints that reject ``response_format``):
    1. Append an explicit JSON contract (the Pydantic-derived JSON Schema)
       to the conversation.
    2. Extract the response content (string / content blocks / tool calls
       are all handled explicitly; reasoning text is never used).
    3. Parse the reply with a robust JSON extractor (handles Markdown code
       fences and JSON embedded in prose).
    4. Normalize known legacy layouts (flat citation fields at the root)
       into the canonical nested form - never fabricating any required
       field the model omitted.
    5. Validate with the existing canonical Pydantic schema - invalid
       output is never accepted.
    6. On any failure, make ONE bounded correction attempt, feeding the
       exact problem back to the model.
    7. If the correction also fails, raise ``ModelOutputError`` (a
       fallback-eligible category) with a clear description of both
       attempts.

    Provider/network exceptions raised by the underlying model are NOT
    intercepted here: they propagate untouched so the gateway classifies
    them separately from parsing failures.

    When ``PKTA_DEV_CAPTURE_DIR`` is set, the exact final payload (messages
    + JSON contract, including correction turns) is captured immediately
    before each provider call - the development-time proof that retrieved
    passages reach the real model request.
    """

    def __init__(
        self,
        model: Any,
        schema: type[BaseModel],
        *,
        max_corrections: int = 1,
        provider: str = "unknown",
        model_name: str = "unknown",
    ) -> None:
        self._model = model
        self._schema = schema
        self._max_corrections = max_corrections
        self._contract = json_contract(schema)
        self._provider = provider
        self._model_name = model_name

    # -- public API -----------------------------------------------------------
    def invoke(
        self, messages: Sequence[Any], config: dict[str, Any] | None = None
    ) -> BaseModel:
        from core.llm_gateway import capture_model_messages

        conversation = list(messages)
        problems: list[str] = []
        last_reply = ""

        for attempt in range(self._max_corrections + 1):
            payload = conversation + [SystemMessage(content=self._contract)]
            if attempt > 0:
                payload = payload + [
                    AIMessage(content=last_reply),
                    HumanMessage(
                        content=(
                            "Your previous reply was not valid. Problems:\n"
                            + "\n".join(f"- {p}" for p in problems[-2:])
                            + "\nRespond again with a single JSON object that "
                            "satisfies the schema - no Markdown code fences, "
                            "no text outside the JSON, no tool calls. If the "
                            "reply must contain a required field (for example "
                            "'answer'), include it."
                        )
                    ),
                ]
            capture_model_messages(
                "structured",
                self._schema.__name__ + ("_correction" if attempt else ""),
                self._provider,
                self._model_name,
                payload,
            )
            response = self._model.invoke(
                payload, config=self._config_for(config, attempt)
            )

            # A tool call during a structured-output request fails this
            # provider attempt immediately (fallback-eligible) - an extra
            # correction turn is not worth a wasted provider call, and the
            # next provider receives the same messages anyway.
            if response_has_tool_calls(response):
                raise ModelOutputError(
                    "Model attempted a tool call during a structured-output "
                    "request; expected a JSON object."
                )

            # 1. Extract the actual response content.
            text, note = extract_response_text(response)
            last_reply = text
            if note:
                problems.append(f"reply was not usable ({note})")
                continue

            # 2. Parse the JSON payload.
            try:
                parsed = parse_model_json(text)
            except ValueError as exc:
                problems.append(f"reply was not parseable JSON ({exc})")
                continue

            # 3. Normalize known legacy layouts into the canonical form.
            normalized, notes = normalize_structured_payload(self._schema, parsed)

            # 4. Validate against the canonical schema.
            validated, problem = validate_structured(self._schema, normalized)
            if problem is None:
                return validated
            problems.append(
                problem
                + ("; normalized legacy layout: " + "; ".join(notes) if notes else "")
            )
            continue

        raise ModelOutputError(
            f"Model did not produce valid {self._schema.__name__} JSON after "
            f"{self._max_corrections + 1} attempt(s): "
            + "; ".join(problems)
        )

    # -- internals --------------------------------------------------------------
    def _config_for(
        self, config: dict[str, Any] | None, attempt: int
    ) -> dict[str, Any] | None:
        """Label the correction attempt in the tracing config."""
        if attempt == 0 or not config:
            return config
        adjusted = dict(config)
        if adjusted.get("run_name"):
            adjusted["run_name"] = f"{adjusted['run_name']}_correction"
        metadata = dict(adjusted.get("metadata") or {})
        metadata["correction_attempt"] = attempt
        adjusted["metadata"] = metadata
        return adjusted
