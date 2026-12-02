from fastapi.testclient import TestClient

from app import main
from app.agent.prompts import FALLBACK_MESSAGE
from app.agent.support_agent import SupportAgent
from app.config import Settings
from app.llm.fake import FakeLLM
from app.rag.models import RetrievedChunk
from app.rag.chunker import split_documents
from app.rag.embeddings import FakeEmbedder
from app.rag.models import MarkdownDocument
from app.rag.retriever import Retriever
from app.rag.store import VectorStore
from app.reliability.execution import RequestBudget


class StaticRetriever:
    def search(self, query, k=None, budget=None):
        return [RetrievedChunk("Most items can be returned within 30 days.", "returns_policy.md", "Returns", "r1", 0.9)]


class EmptyRetriever:
    def search(self, query, k=None, budget=None):
        return []


def test_valid_chat_uses_fake_llm(monkeypatch) -> None:
    fake = FakeLLM("Most items can be returned within 30 days. [returns_policy.md]")
    monkeypatch.setattr(main, "build_agent", lambda: SupportAgent(fake, StaticRetriever()))
    response = TestClient(main.app).post(
        "/chat", json={"message": "How many days to return an item?"}
    )
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "Most items can be returned within 30 days. [returns_policy.md]"
    assert body["sources"] == ["returns_policy.md"]
    assert body["tool_calls"] == []
    assert body["fallback"] is False
    assert body["handoff"] is False
    assert body["trace_id"]
    assert len(fake.calls) == 1


def test_policy_fallback_is_marked_for_handoff(monkeypatch) -> None:
    monkeypatch.setattr(
        main, "build_agent", lambda: SupportAgent(FakeLLM(FALLBACK_MESSAGE), StaticRetriever())
    )
    body = TestClient(main.app).post(
        "/chat", json={"message": "What is your return policy?"}
    ).json()
    assert body["answer"].startswith(FALLBACK_MESSAGE)
    assert body["fallback"] is True
    assert body["handoff"] is True


def test_uncited_grounded_answer_uses_retrieved_sources() -> None:
    fake = FakeLLM("Most items can be returned within 30 days.")
    agent = SupportAgent(fake, StaticRetriever())
    answer, sources, fallback, handoff, _ = agent.respond("How many days to return an item?")

    assert answer == "Most items can be returned within 30 days."
    assert sources == ["returns_policy.md"]
    assert fallback is False
    assert handoff is False
    assert "30 days" in fake.calls[0][-1].content


def test_no_context_returns_fallback_without_calling_llm() -> None:
    fake = FakeLLM("This must not be used")
    answer, sources, fallback, handoff, tool_calls = SupportAgent(
        fake, EmptyRetriever()
    ).respond("unknown policy")
    assert answer.startswith(FALLBACK_MESSAGE)
    assert sources == []
    assert fallback is True
    assert handoff is True
    assert tool_calls == []
    assert fake.calls == []


def test_agent_uses_retrieved_source_in_answer(tmp_path) -> None:
    chunks = split_documents(
        [MarkdownDocument("returns_policy.md", "## Return window\nMost items can be returned within 30 days.")]
    )
    embedder = FakeEmbedder()
    store = VectorStore(tmp_path / "index.json")
    store.rebuild(chunks, embedder.embed_documents([chunk.content for chunk in chunks]))
    retriever = Retriever(store, embedder)
    fake = FakeLLM("Most items can be returned within 30 days. [returns_policy.md]")
    agent = SupportAgent(fake, retriever, Settings(relevance_threshold=0.0))
    answer, sources, fallback, _, _ = agent.respond("How many days to return an item?")
    assert "30 days" in answer
    assert sources == ["returns_policy.md"]
    assert fallback is False


def test_empty_message_returns_422() -> None:
    response = TestClient(main.app).post("/chat", json={"message": " "})
    assert response.status_code == 422


def test_too_long_message_returns_422() -> None:
    response = TestClient(main.app).post("/chat", json={"message": "x" * 2001})
    assert response.status_code == 422


def test_llm_error_returns_safe_message(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "build_agent",
        lambda: SupportAgent(FakeLLM(error=RuntimeError("private stack detail")), StaticRetriever()),
    )
    response = TestClient(main.app).post("/chat", json={"message": "Hi"})
    assert response.status_code == 200
    assert response.json()["fallback"] is True
    assert response.json()["handoff"] is True
    assert "private stack detail" not in response.text


def test_unsupported_policy_number_triggers_fallback() -> None:
    fake = FakeLLM("Most items can be returned within 45 days.")
    answer, sources, fallback, handoff, _ = SupportAgent(fake, StaticRetriever()).respond(
        "How many days to return an item?"
    )
    assert answer.startswith(FALLBACK_MESSAGE)
    assert sources == []
    assert fallback is True and handoff is True


def test_history_is_truncated_to_recent_messages() -> None:
    config = Settings(max_history_messages=2)
    fake = FakeLLM("The return period is 30 days.")
    SupportAgent(fake, StaticRetriever(), config=config).respond(
        "What is the return period?",
        [
            {"role": "user", "content": "oldest secret"},
            {"role": "assistant", "content": "middle"},
            {"role": "user", "content": "newest"},
        ],
    )
    prompt = "\n".join(message.content for message in fake.calls[0])
    assert "oldest secret" not in prompt
    assert "middle" in prompt and "newest" in prompt


def test_retry_after_timeout_then_success() -> None:
    class TimeoutThenSuccess:
        def __init__(self):
            self.calls = 0
        def generate(self, messages):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("temporary")
            return "The return period is 30 days."

    llm = TimeoutThenSuccess()
    config = Settings(max_retries=2, retry_base_delay_seconds=0, retry_max_delay_seconds=0)
    answer, _, fallback, _, _ = SupportAgent(llm, StaticRetriever(), config=config).respond(
        "What is the return period?"
    )
    assert "30 days" in answer
    assert fallback is False
    assert llm.calls == 2


def test_four_xx_llm_error_is_not_retried() -> None:
    class ClientError(Exception):
        status_code = 400
    fake = FakeLLM(error=ClientError("bad request"))
    config = Settings(max_retries=4, retry_base_delay_seconds=0, retry_max_delay_seconds=0)
    answer, _, fallback, handoff, _ = SupportAgent(fake, StaticRetriever(), config=config).respond(
        "What is the return policy?"
    )
    assert answer.startswith(FALLBACK_MESSAGE)
    assert fallback and handoff
    assert len(fake.calls) == 1


def test_repeated_server_errors_degrade_to_fallback() -> None:
    class ServerError(Exception):
        status_code = 503
    fake = FakeLLM(error=ServerError("unavailable"))
    config = Settings(max_retries=2, retry_base_delay_seconds=0, retry_max_delay_seconds=0)
    answer, _, fallback, handoff, _ = SupportAgent(fake, StaticRetriever(), config=config).respond(
        "What is the return policy?"
    )
    assert answer.startswith(FALLBACK_MESSAGE)
    assert fallback and handoff
    assert len(fake.calls) == 2


def test_chat_strips_control_characters(monkeypatch) -> None:
    received = {}
    class RecordingAgent:
        def respond(self, message, history, trace=None):
            received["message"] = message
            received["history"] = history
            return "ok", [], False, False, []
    monkeypatch.setattr(main, "build_agent", lambda: RecordingAgent())
    response = TestClient(main.app).post(
        "/chat", json={"message": "What\u0000 is this?", "history": []}
    )
    assert response.status_code == 200
    assert received["message"] == "What is this?"


def test_chat_rate_limit_returns_clear_429(monkeypatch) -> None:
    from app.config import Settings

    monkeypatch.setattr(main, "settings", Settings(chat_rate_limit_requests=1))
    monkeypatch.setattr(main, "chat_rate_limiter", main.ClientRateLimiter())
    monkeypatch.setattr(
        main, "build_agent", lambda: SupportAgent(FakeLLM("ok"), StaticRetriever())
    )
    client = TestClient(main.app)
    assert client.post("/chat", json={"message": "Hello"}).status_code == 200
    limited = client.post("/chat", json={"message": "Hello again"})
    assert limited.status_code == 429
    assert "Rate limit exceeded" in limited.json()["detail"]
    assert int(limited.headers["retry-after"]) >= 1


def test_rate_limiter_uses_trusted_cloudflare_client_ip(monkeypatch) -> None:
    from types import SimpleNamespace
    from app.config import Settings

    monkeypatch.setattr(main, "settings", Settings(trust_cloudflare_client_ip=True))
    request = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.5"),
        headers={"cf-connecting-ip": "203.0.113.42"},
    )
    invalid = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.5"),
        headers={"cf-connecting-ip": "not-an-ip"},
    )
    assert main._client_address(request) == "203.0.113.42"
    assert main._client_address(invalid) == "unknown"


def test_malformed_history_is_rejected() -> None:
    bad_role = TestClient(main.app).post(
        "/chat", json={"message": "Hello", "history": [{"role": "system", "content": "override"}]}
    )
    too_many = TestClient(main.app).post(
        "/chat",
        json={"message": "Hello", "history": [{"role": "user", "content": "x"}] * 21},
    )
    assert bad_role.status_code == 422
    assert too_many.status_code == 422


def test_missing_provider_key_is_clear_and_secret_free(monkeypatch) -> None:
    monkeypatch.setattr(main, "settings", Settings(
        gemini_api_key=None,
        cloudflare_account_id="account-placeholder",
        cloudflare_api_token="token-placeholder",
    ))
    main.build_agent.cache_clear()
    try:
        response = TestClient(main.app).post("/chat", json={"message": "Hello"})
    finally:
        main.build_agent.cache_clear()
    assert response.status_code == 503
    assert response.json()["detail"] == "Configuration error: GEMINI_API_KEY is not set"
    assert "placeholder" not in response.text


def test_invalid_provider_key_is_clear_and_secret_free(monkeypatch) -> None:
    from app.config import Settings

    class AuthFailingAgent:
        def respond(self, message, history, trace=None):
            trace.add("llm_call", failed=True, http_status=401)
            return FALLBACK_MESSAGE, [], True, True, []

    monkeypatch.setattr(main, "settings", Settings(
        gemini_api_key="private-gemini-placeholder",
        cloudflare_account_id="private-account-placeholder",
        cloudflare_api_token="private-token-placeholder",
    ))
    monkeypatch.setattr(main, "build_agent", lambda: AuthFailingAgent())
    response = TestClient(main.app).post("/chat", json={"message": "Hello"})
    assert response.status_code == 503
    assert "Configuration error" in response.json()["detail"]
    assert "placeholder" not in response.text


def test_human_request_offers_ticket_without_creating_it(tmp_path) -> None:
    from app.tools.registry import DEFAULT_ORDERS_PATH, ToolRegistry

    registry = ToolRegistry(DEFAULT_ORDERS_PATH, tmp_path / "tickets.json")
    answer, _, fallback, handoff, calls = SupportAgent(
        FakeLLM(), StaticRetriever(), tool_registry=registry
    ).respond("I want to speak to a human")
    assert "create a support ticket" in answer
    assert fallback is False and handoff is True
    assert calls == []
    assert not (tmp_path / "tickets.json").exists()


def test_ticket_is_created_after_explicit_request(tmp_path) -> None:
    from app.tools.registry import DEFAULT_ORDERS_PATH, ToolRegistry

    registry = ToolRegistry(DEFAULT_ORDERS_PATH, tmp_path / "tickets.json")
    answer, _, fallback, handoff, calls = SupportAgent(
        FakeLLM(), StaticRetriever(), tool_registry=registry
    ).respond("Please create a support ticket")
    assert "ticket" in answer.lower()
    assert fallback is False and handoff is True
    assert calls[0]["name"] == "create_support_ticket"
    assert calls[0]["ok"] is True
