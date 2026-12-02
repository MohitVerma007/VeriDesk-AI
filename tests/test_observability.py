import json
import logging
from types import SimpleNamespace

from fastapi.testclient import TestClient

from app import main
from app.agent.support_agent import SupportAgent
from app.llm.base import LLMResult, ModelToolCall
from app.llm.fake import FakeLLM
from app.llm.cloudflare import CloudflareLLM
from app.llm.base import ChatMessage
from app.rag.models import RetrievedChunk
from app.tools.registry import DEFAULT_ORDERS_PATH, ToolRegistry
from app.observability.tracing import Trace, redact


class StaticRetriever:
    def search(self, query, k=None, budget=None):
        return [RetrievedChunk("Returns are accepted within 30 days.", "returns_policy.md", "Returns", "r1", 0.9)]


class EmptyRetriever:
    def search(self, query, k=None, budget=None):
        return []


def test_trace_redacts_pii_before_storage(tmp_path) -> None:
    trace = Trace("a" * 32, tmp_path)
    trace.add(
        "input",
        timestamp="2026-12-02T09:04:07.123456+00:00",
        message="Email alice@example.com or call +1 (415) 555-0123; card 4111111111111111",
    )
    saved = trace.path.read_text(encoding="utf-8")
    assert "alice@example.com" not in saved
    assert "415) 555" not in saved
    assert "4111111111111111" not in saved
    assert "[REDACTED_EMAIL]" in saved
    assert "[REDACTED_PHONE]" in saved
    assert "[REDACTED_CARD]" in saved
    assert "2026-12-02T09:04:07.123456+00:00" in saved
    assert redact({"nested": ["bob@example.org"]})["nested"][0] == "[REDACTED_EMAIL]"


def test_happy_path_trace_has_ordered_steps_and_get_endpoint(monkeypatch, tmp_path, caplog) -> None:
    monkeypatch.setattr(main, "TRACE_DIR", tmp_path)
    agent = SupportAgent(
        FakeLLM("Returns are accepted within 30 days. [returns_policy.md]"),
        StaticRetriever(),
    )
    monkeypatch.setattr(main, "build_agent", lambda: agent)
    client = TestClient(main.app)
    caplog.set_level(logging.INFO, logger="app.observability")
    response = client.post(
        "/chat",
        json={
            "message": "What is the return policy? alice@example.com 4111111111111111",
        },
    )
    assert response.status_code == 200
    trace_id = response.json()["trace_id"]
    stored = client.get(f"/traces/{trace_id}")
    assert stored.status_code == 200
    steps = stored.json()["steps"]
    assert [step["step"] for step in steps] == [
        "input", "retrieval", "llm_call", "grounding_check", "decision", "output"
    ]
    assert steps[1]["sources"] == ["returns_policy.md"]
    assert steps[2]["attempt"] == 1
    serialized = json.dumps(steps)
    assert "alice@example.com" not in serialized
    assert "4111111111111111" not in serialized
    log_event = json.loads(next(record.getMessage() for record in caplog.records if record.name == "app.observability"))
    assert log_event["trace_id"] == trace_id
    assert {"level", "event", "duration_ms"} <= log_event.keys()
    assert client.get(
        "/traces/00000000000000000000000000000000",
    ).status_code == 404


def test_cloudflare_usage_metadata_is_preserved() -> None:
    class FakeModel:
        def bind_tools(self, tools):
            return self
        def invoke(self, messages):
            return SimpleNamespace(
                content="ok",
                tool_calls=[],
                invalid_tool_calls=[],
                response_metadata={"prompt_eval_count": 17, "eval_count": 4},
            )

    result = CloudflareLLM(FakeModel()).generate_with_tools(
        [ChatMessage(role="user", content="hello")], []
    )
    assert result.prompt_eval_count == 17
    assert result.eval_count == 4


def test_tool_failure_and_no_context_fallback_are_traced(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(main, "TRACE_DIR", tmp_path)
    registry = ToolRegistry(DEFAULT_ORDERS_PATH, tmp_path / "tickets.json")
    tool_agent = SupportAgent(
        FakeLLM(
            scripted_responses=[
                LLMResult(
                    content="",
                    tool_calls=[ModelToolCall("get_order_status", {"order_id": "ORD-9999"}, "call-1")],
                )
            ]
        ),
        StaticRetriever(),
        tool_registry=registry,
    )
    monkeypatch.setattr(main, "build_agent", lambda: tool_agent)
    client = TestClient(main.app)
    tool_response = client.post("/chat", json={"message": "What is the status of ORD-9999?"})
    tool_steps = client.get(f"/traces/{tool_response.json()['trace_id']}").json()["steps"]
    failed_tool = next(step for step in tool_steps if step["step"] == "tool_call")
    assert failed_tool["failed"] is True
    assert failed_tool["name"] == "get_order_status"
    assert any(step["step"] == "decision" for step in tool_steps)

    no_context_agent = SupportAgent(FakeLLM("unused"), EmptyRetriever())
    monkeypatch.setattr(main, "build_agent", lambda: no_context_agent)
    before = client.get("/metrics").json()["request_count"]
    fallback_response = client.post("/chat", json={"message": "What is the return policy?"})
    fallback_body = fallback_response.json()
    fallback_steps = client.get(f"/traces/{fallback_body['trace_id']}").json()["steps"]
    assert fallback_body["fallback"] is True
    assert [step["step"] for step in fallback_steps][-3:] == [
        "grounding_check", "decision", "output"
    ]
    assert next(step for step in fallback_steps if step["step"] == "decision")["reason"] == "no_relevant_context"
    metrics = client.get("/metrics").json()
    assert metrics["request_count"] == before + 1
    assert metrics["fallback_rate"] > 0
    assert metrics["tool_error_rate"] > 0


def test_metrics_are_public_without_authentication() -> None:
    client = TestClient(main.app)
    assert client.get("/metrics").status_code == 200


def test_openapi_has_no_admin_auth_scheme_or_header_parameter() -> None:
    schema = main.app.openapi()
    assert "securitySchemes" not in schema.get("components", {})
    for path in ("/traces/{trace_id}", "/metrics"):
        operation = schema["paths"][path]["get"]
        assert "security" not in operation


def test_cors_settings_reject_wildcard() -> None:
    import pytest
    from pydantic import ValidationError
    from app.config import Settings

    with pytest.raises(ValidationError, match="must not contain a wildcard"):
        Settings(allowed_origins=["*"])
