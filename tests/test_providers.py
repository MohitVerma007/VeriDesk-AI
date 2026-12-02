import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.agent.support_agent import SupportAgent
from app.config import Settings
from app.llm.base import ChatMessage
from app.llm.cloudflare import CloudflareLLM, cloudflare_chat_model_class
from app.llm.factory import create_embedding_model, create_llm
from app.rag.chunker import split_documents
from app.rag.embeddings import GeminiEmbedder
from app.rag.models import MarkdownDocument, RetrievedChunk
from app.rag.store import VectorStore
from app.reliability.execution import is_transient_error
from app.observability.tracing import Trace


def test_missing_gemini_key_names_required_variable() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY is not set"):
        GeminiEmbedder(config=Settings(gemini_api_key=None)).embed_query("query")


def test_missing_cloudflare_keys_name_required_variables() -> None:
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID is not set"):
        create_llm(
            Settings(
                cloudflare_account_id=None,
                cloudflare_api_token=None,
            )
        )
    with pytest.raises(ValueError, match="CLOUDFLARE_API_TOKEN is not set"):
        create_llm(
            Settings(
                cloudflare_account_id="account",
                cloudflare_api_token=None,
            )
        )


def test_allowed_origins_come_only_from_environment(monkeypatch) -> None:
    from app.config import Settings

    monkeypatch.setenv("ALLOWED_ORIGINS", "https://one.example, https://two.example")
    assert Settings.from_environment().allowed_origins == [
        "https://one.example", "https://two.example"
    ]
    monkeypatch.setenv("ALLOWED_ORIGINS", "")
    assert Settings.from_environment().allowed_origins == []


def test_cloudflare_factory_uses_account_scoped_openai_url(monkeypatch) -> None:
    calls = {}

    class FakeChatOpenAI:
        def __init__(self, **kwargs):
            calls.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "langchain_openai",
        SimpleNamespace(ChatOpenAI=FakeChatOpenAI),
    )
    config = Settings(
        cloudflare_account_id="account-id",
        cloudflare_api_token="token-value",
    )
    create_llm(config)
    assert calls["base_url"] == (
        "https://api.cloudflare.com/client/v4/accounts/account-id/ai/v1"
    )
    assert calls["api_key"] == "token-value"
    assert calls["model"] == "@cf/google/gemma-4-26b-a4b-it"
    assert calls["temperature"] == 0
    assert calls["max_retries"] == 0


def test_cloudflare_adapter_preserves_tool_calls_and_openai_usage() -> None:
    class FakeModel:
        def bind_tools(self, tools):
            assert tools[0]["name"] == "lookup"
            return self

        def invoke(self, messages):
            return SimpleNamespace(
                content="",
                tool_calls=[{"name": "lookup", "args": {"id": "1"}, "id": "call-1"}],
                invalid_tool_calls=[],
                response_metadata={
                    "usage": {"prompt_tokens": 31, "completion_tokens": 7}
                },
            )

    result = CloudflareLLM(FakeModel()).generate_with_tools(
        [ChatMessage(role="user", content="lookup")],
        [{"name": "lookup", "description": "lookup", "parameters": {"type": "object"}}],
    )
    assert result.tool_calls[0].name == "lookup"
    assert result.tool_calls[0].arguments == {"id": "1"}
    assert result.prompt_eval_count == 31
    assert result.eval_count == 7


def test_cloudflare_tool_followup_payload_uses_accepted_wire_shape() -> None:
    from langchain_openai import ChatOpenAI

    model_type = cloudflare_chat_model_class(ChatOpenAI)
    model = model_type(
        model="@cf/google/gemma-4-26b-a4b-it",
        api_key="offline-test-key",
        base_url="https://example.invalid/ai/v1",
    )
    internal_messages = [
        ChatMessage(role="system", content="system"),
        ChatMessage(role="user", content="check ORD-1001"),
        ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "name": "get_order_status",
                    "args": {"order_id": "ORD-1001"},
                    "id": "call-123",
                    "type": "tool_call",
                }
            ],
        ),
        ChatMessage(
            role="tool",
            name="get_order_status",
            tool_call_id="call-123",
            content='{"status":"delivered","delivered_days_ago":10}',
        ),
    ]

    payload = model._get_request_payload(CloudflareLLM._convert_messages(internal_messages))
    assistant_message = payload["messages"][2]
    tool_message = payload["messages"][3]
    tool_call = assistant_message["tool_calls"][0]

    assert assistant_message["content"] == ""
    assert isinstance(tool_call["function"]["arguments"], str)
    assert json.loads(tool_call["function"]["arguments"]) == {"order_id": "ORD-1001"}
    assert tool_message["tool_call_id"] == tool_call["id"] == "call-123"
    assert isinstance(tool_message["content"], str)


def test_cloudflare_error_status_and_sanitized_message_are_traced_and_logged(
    tmp_path, caplog
) -> None:
    class BadRequest(Exception):
        status_code = 400
        body = {"errors": [{"code": 5006, "message": "Invalid token=secret-value"}]}

    class FakeModel:
        def invoke(self, messages):
            raise BadRequest()

    class StaticRetriever:
        def search(self, query, k=None, budget=None):
            return [
                RetrievedChunk(
                    "Returns are accepted within 30 days.",
                    "returns_policy.md",
                    "Returns",
                    "chunk-1",
                    0.9,
                )
            ]

    trace = Trace("a" * 32, tmp_path)
    agent = SupportAgent(
        CloudflareLLM(FakeModel()),
        StaticRetriever(),
        config=Settings(max_retries=1),
    )
    with caplog.at_level("ERROR", logger="app.agent.support_agent"):
        agent.respond("What is the return policy?", trace=trace)

    llm_call = next(step for step in trace.steps if step["step"] == "llm_call")
    assert llm_call["http_status"] == 400
    assert "Invalid token=[REDACTED]" == llm_call["error_message"]
    record = next(record for record in caplog.records if record.name == "app.agent.support_agent")
    event = json.loads(record.getMessage())
    assert event["event"] == "llm_call_failed"
    assert event["http_status"] == 400
    assert "secret-value" not in record.getMessage()


def test_gemini_factory_uses_requested_task_type_and_dimension(monkeypatch) -> None:
    captured = {}

    class FakeGoogleEmbeddings:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "langchain_google_genai",
        SimpleNamespace(GoogleGenerativeAIEmbeddings=FakeGoogleEmbeddings),
    )
    config = Settings(gemini_api_key="test-key", embedding_dimension=768)
    create_embedding_model(config, task_type="RETRIEVAL_QUERY")
    assert captured["model"] == "gemini-embedding-001"
    assert captured["task_type"] == "RETRIEVAL_QUERY"
    assert captured["output_dimensionality"] == 768
    assert captured["google_api_key"] == "test-key"


def test_gemini_query_document_tasks_normalize_and_batch(monkeypatch) -> None:
    tasks = []
    batch_sizes = []

    class FakeEmbeddings:
        def embed_documents(self, texts):
            batch_sizes.append(len(texts))
            return [[3.0, 4.0] for _ in texts]

        def embed_query(self, text):
            return [0.0, 5.0]

    def fake_factory(config, *, task_type):
        tasks.append(task_type)
        return FakeEmbeddings()

    monkeypatch.setattr("app.rag.embeddings.create_embedding_model", fake_factory)
    config = Settings(
        gemini_api_key="test-key",
        embedding_dimension=2,
        max_retries=1,
    )
    embedder = GeminiEmbedder(config=config)
    vectors = embedder.embed_documents(["chunk"] * 101)
    query = embedder.embed_query("question")
    assert batch_sizes == [100, 1]
    assert tasks == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
    assert vectors.shape == (101, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(query, [0.0, 1.0])


def test_vector_index_metadata_mismatch_requires_reingest(tmp_path) -> None:
    chunks = split_documents(
        [MarkdownDocument("returns_policy.md", "Returns within 30 days.")]
    )
    path = tmp_path / "index.json"
    VectorStore(path).rebuild(
        chunks,
        np.ones((1, 384), dtype=np.float32),
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    )
    with pytest.raises(ValueError, match="python -m app.rag.ingest"):
        VectorStore(
            path,
            embedding_model="gemini-embedding-001",
            dimension=3072,
        )


def test_rate_limit_429_is_transient() -> None:
    class RateLimitedError(Exception):
        status_code = 429

    assert is_transient_error(RateLimitedError("rate limited"))


def test_env_file_remains_ignored() -> None:
    assert ".env" in open(".gitignore", encoding="utf-8").read().splitlines()
