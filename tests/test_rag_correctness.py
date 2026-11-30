"""RAG correctness through the real provider chain (follow-up fix, 10.D).

The task's exact synthetic document and question, executed through the
REAL LangGraph workflow with a REAL ModelGateway in the production chain
order (Cloudflare primary -> OpenRouter fallback), where the Cloudflare
slot fails with a READ TIMEOUT and the OpenRouter fallback must:

- receive the retrieved document passage in its request,
- produce a schema-valid GroundedAnswer,
- cite a real retrieved chunk (citation validation passes),
- pass evidence validation,
- and answer correctly.

The unanswerable question (payment gateway) must abstain honestly.
"""

from __future__ import annotations

import json

import httpx
import httpx2
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from core.llm_gateway import (
    PROVIDER_CLOUDFLARE,
    PROVIDER_OPENROUTER,
    ModelGateway,
    ProviderEntry,
)
from core import guardrails
from core.models import RetrievedChunk
from graph.persistence import create_checkpointer
from graph.workflow import build_workflow

GLM = "@cf/zai-org/glm-4.7-flash"
NEMOTRON = "nvidia/nemotron-3-ultra-550b-a55b:free"

SYNTHETIC_DOC = (
    "Project Name: Personal Knowledge Assistant\n\n"
    "The vector database is Qdrant.\n\n"
    "The project uses LangGraph.\n\n"
    "The primary LLM provider is Cloudflare Workers AI.\n"
)


def _read_timeout() -> openai.APITimeoutError:
    request = httpx2.Request("POST", "https://api.cloudflare.com/client/v4")
    exc = openai.APITimeoutError(request=request)
    exc.__cause__ = httpx.ReadTimeout("read timed out")
    return exc


class _CloudflareDown:
    """The Cloudflare primary: every call times out on the read budget."""

    def __init__(self):
        self.calls = 0

    def invoke(self, messages, config=None):
        self.calls += 1
        raise _read_timeout()

    def bind_tools(self, tools):
        return self


class _OpenRouterScripted:
    """The OpenRouter fallback: answers every prompt-mode structured call.

    Replies per schema (identified by the JSON contract's schema text),
    with the model receiving and RECORDING the exact message lists, so the
    tests can assert what actually reached the provider request.
    """

    def __init__(self):
        self.calls = 0
        self.seen: list[list] = []

    def invoke(self, messages, config=None):
        self.calls += 1
        self.seen.append(list(messages))
        contract = " ".join(str(getattr(m, "content", "")) for m in messages)
        if "GroundedAnswer" in contract:
            if "payment gateway" in contract.lower():
                reply = {
                    "answer": (
                        "I could not find sufficient information about this "
                        "in the documents currently indexed."
                    ),
                    "citations": [],
                    "confidence": 0.4,
                    "insufficient_evidence": True,
                }
            else:
                reply = {
                    "answer": "The vector database is Qdrant.",
                    "citations": [
                        {
                            "document_id": "placeholder",
                            "filename": "ProjectNotes.txt",
                            "chunk_id": "S1",
                            "supporting_passage": (
                                "The vector database is Qdrant."
                            ),
                        }
                    ],
                    "confidence": 0.95,
                }
        else:
            reply = {
                "intent": "document_question",
                "confidence": 0.93,
                "requires_retrieval": True,
            }
        return AIMessage(content=json.dumps(reply))

    def bind_tools(self, tools):
        return self


def _chain_gateway(cloudflare, openrouter):
    return ModelGateway(
        primary=None, fallback=None, primary_name="", fallback_name="",
        chain=[
            ProviderEntry("primary", PROVIDER_CLOUDFLARE, GLM,
                          cloudflare, "prompt"),
            ProviderEntry("fallback_1", PROVIDER_OPENROUTER, NEMOTRON,
                          openrouter, "prompt"),
        ],
    )


@pytest.fixture
def rag_chain():
    cloudflare = _CloudflareDown()
    openrouter = _OpenRouterScripted()
    gateway = _chain_gateway(cloudflare, openrouter)
    return gateway, cloudflare, openrouter


def _run_graph(services, settings, question, thread_id):
    graph = build_workflow(
        services, create_checkpointer(settings.checkpoint_db_path)
    )
    graph.invoke(
        {
            "user_request": question,
            "thread_id": thread_id,
            "messages": [HumanMessage(content=question)],
        },
        {"configurable": {"thread_id": thread_id}},
    )
    return graph.get_state({"configurable": {"thread_id": thread_id}})


def test_rag_correctness_through_provider_fallback(
    services, settings, ingestion, rag_chain
):
    """Section 10.D: retrieval -> the text reaches the model -> correct
    answer -> valid citation -> evidence validation passes - all through
    the Cloudflare-timeout -> OpenRouter-success path."""
    gateway, cloudflare, openrouter = rag_chain
    result = ingestion.ingest_file("ProjectNotes.txt", SYNTHETIC_DOC.encode())
    assert result.status == "indexed"

    services.gateway = gateway
    state = _run_graph(
        services, settings,
        "What vector database does the project use?",
        "rag-correctness-fallback",
    )
    final = state.values["final_response"]

    # 1. The correct document chunk was retrieved (and it reached the
    #    OpenRouter request - the fallback that actually answered).
    assert cloudflare.calls >= 1  # the primary really was attempted
    provider_texts = [
        " ".join(str(getattr(m, "content", "")) for m in seen)
        for seen in openrouter.seen
    ]
    grounded_request = next(
        t for t in provider_texts if "GroundedAnswer" in t
    )
    assert "The vector database is Qdrant." in grounded_request
    assert "ProjectNotes.txt" in grounded_request  # citation source metadata
    assert "What vector database" in grounded_request  # the question

    # 2. The answer is correct.
    assert final["kind"] == "answer"
    assert "Qdrant" in final["text"]

    # 3. The citation is valid: every citation traces to a retrieved chunk
    #    (reconstructed from the state's retrieved_documents).
    chunks = [RetrievedChunk(**d) for d in state.values["retrieved_documents"]]
    assert chunks and any("Qdrant" in c.text for c in chunks)
    from core.models import Citation, GroundedAnswer

    reconstructed = GroundedAnswer(
        answer=final["text"],
        citations=[Citation(**c) for c in final["citations"]],
        confidence=final.get("confidence") or 0.5,
        insufficient_evidence=False,
    )
    validated = guardrails.validate_citations(reconstructed, chunks)
    assert validated.problem is None
    assert validated.citations, "citation survived validation"
    assert validated.citations[0].filename == "ProjectNotes.txt"


def test_unanswerable_question_abstains(
    services, settings, ingestion, rag_chain
):
    """A question whose answer is not in the document produces the honest
    abstention - never an invented answer, never an error."""
    gateway, _cloudflare, _openrouter = rag_chain
    ingestion.ingest_file("ProjectNotes.txt", SYNTHETIC_DOC.encode())
    services.gateway = gateway

    state = _run_graph(
        services, settings,
        "How do I configure the payment gateway?",
        "rag-abstention-fallback",
    )
    final = state.values["final_response"]
    assert final["kind"] == "answer"
    assert final["insufficient_evidence"] is True
    assert "could not find sufficient information" in final["text"]
    assert final["citations"] == []
