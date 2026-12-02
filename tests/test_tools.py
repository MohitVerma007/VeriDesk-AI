import json

from fastapi.testclient import TestClient

from app import main
from app.agent.support_agent import SupportAgent
from app.llm.base import LLMResult, ModelToolCall
from app.llm.fake import FakeLLM
from app.rag.models import RetrievedChunk
from app.tools.registry import DEFAULT_ORDERS_PATH, ToolRegistry


class StaticRetriever:
    def search(self, query, k=None, budget=None):
        return [RetrievedChunk("Order support context.", "orders_faq.md", "Orders", "o1", 0.9)]


def make_registry(tmp_path) -> ToolRegistry:
    return ToolRegistry(DEFAULT_ORDERS_PATH, tmp_path / "tickets.json")


def test_get_order_status_and_unknown_order(tmp_path) -> None:
    registry = make_registry(tmp_path)
    result = registry.execute("get_order_status", {"order_id": "ORD-1002"})
    assert result.ok is True
    assert result.result["status"] == "shipped"
    assert result.result["expected_delivery"] == "in 2 days"

    missing = registry.execute("get_order_status", {"order_id": "ORD-9999"})
    assert missing.ok is False
    assert missing.result == {"ok": False, "error": "Order not found."}


def test_return_eligibility_rules(tmp_path) -> None:
    registry = make_registry(tmp_path)
    eligible = registry.execute("check_return_eligibility", {"order_id": "ORD-1001"})
    too_old = registry.execute("check_return_eligibility", {"order_id": "ORD-1003"})
    cancelled = registry.execute("check_return_eligibility", {"order_id": "ORD-1004"})
    assert eligible.result["eligible"] is True
    assert eligible.result["days_since_delivery"] == 10
    assert too_old.result["eligible"] is False
    assert too_old.result["days_since_delivery"] == 45
    assert cancelled.result["eligible"] is False


def test_invalid_order_id_and_missing_arguments_are_structured(tmp_path) -> None:
    registry = make_registry(tmp_path)
    bad_id = registry.execute("get_order_status", {"order_id": "not-an-order"})
    missing_arg = registry.execute("get_order_status", {})
    assert bad_id.ok is False and bad_id.retryable is True
    assert missing_arg.ok is False and missing_arg.retryable is True
    assert registry.execute("unknown_tool", {}).ok is False


def test_create_ticket_persists_under_data_path(tmp_path) -> None:
    ticket_path = tmp_path / "tickets.json"
    registry = ToolRegistry(DEFAULT_ORDERS_PATH, ticket_path)
    result = registry.execute(
        "create_support_ticket", {"summary": "Package arrived damaged", "order_id": "ORD-1001"}
    )
    assert result.ok is True
    ticket = json.loads(ticket_path.read_text(encoding="utf-8"))[0]
    assert ticket["ticket_id"] == result.result["ticket_id"]
    assert ticket["order_id"] == "ORD-1001"


def test_agent_executes_tool_and_returns_tool_call_record(tmp_path) -> None:
    registry = make_registry(tmp_path)
    fake = FakeLLM(
        scripted_responses=[
            LLMResult(
                content="",
                tool_calls=[
                    ModelToolCall("get_order_status", {"order_id": "ORD-1001"}, "call-1")
                ],
            ),
            LLMResult(content="Order ORD-1001 was delivered 10 days ago."),
        ]
    )
    agent = SupportAgent(fake, StaticRetriever(), tool_registry=registry)
    answer, sources, fallback, handoff, tool_calls = agent.respond(
        "Where is order ORD-1001?"
    )
    assert "delivered 10 days ago" in answer
    assert sources == ["orders_faq.md"]
    assert fallback is False and handoff is False
    assert tool_calls == [
        {"name": "get_order_status", "args": {"order_id": "ORD-1001"}, "ok": True}
    ]
    assert '"delivered_days_ago": 10' in fake.tool_calls[1][-1].content


def test_missing_order_is_reported_without_generic_fallback(tmp_path) -> None:
    fake = FakeLLM(
        scripted_responses=[
            LLMResult(
                content="",
                tool_calls=[
                    ModelToolCall("get_order_status", {"order_id": "ORD-9999"}, "call-1")
                ],
            )
        ]
    )
    answer, _, fallback, handoff, calls = SupportAgent(
        fake, StaticRetriever(), tool_registry=make_registry(tmp_path)
    ).respond("What is the status of ORD-9999?")
    assert "order ord-9999 was not found" in answer.lower()
    assert fallback is False and handoff is False
    assert calls == [
        {"name": "get_order_status", "args": {"order_id": "ORD-9999"}, "ok": False}
    ]


def test_missing_order_id_prompts_without_calling_llm_or_registry(tmp_path) -> None:
    registry = make_registry(tmp_path)
    fake = FakeLLM(
        scripted_responses=[
            LLMResult(
                content="",
                tool_calls=[ModelToolCall("get_order_status", {}, "call-1")],
            )
        ]
    )
    agent = SupportAgent(fake, StaticRetriever(), tool_registry=registry)
    answer, _, fallback, _, tool_calls = agent.respond("Where is my order?")
    assert "order ID" in answer
    assert fallback is False
    assert tool_calls == []
    assert fake.tool_calls == []


def test_malformed_tool_call_gets_one_corrective_retry(tmp_path) -> None:
    fake = FakeLLM(
        scripted_responses=[
            LLMResult(
                content="",
                tool_calls=[ModelToolCall("get_order_status", "bad-json", "bad", "Malformed")],
            ),
            LLMResult(
                content="",
                tool_calls=[
                    ModelToolCall("get_order_status", {"order_id": "ORD-1002"}, "call-2")
                ],
            ),
            LLMResult(content="Order ORD-1002 is shipped and due in 2 days."),
        ]
    )
    agent = SupportAgent(fake, StaticRetriever(), tool_registry=make_registry(tmp_path))
    answer, _, fallback, _, tool_calls = agent.respond("Track ORD-1002")
    assert "shipped" in answer
    assert fallback is False
    assert len(fake.tool_calls) == 3
    assert [call["ok"] for call in tool_calls] == [False, True]


def test_agent_stops_after_three_tool_calls(tmp_path) -> None:
    calls = [
        LLMResult(
            content="",
            tool_calls=[
                ModelToolCall("get_order_status", {"order_id": "ORD-1001"}, f"call-{i}")
            ],
        )
        for i in range(1, 5)
    ]
    fake = FakeLLM(scripted_responses=calls)
    agent = SupportAgent(fake, StaticRetriever(), tool_registry=make_registry(tmp_path))
    answer, _, fallback, handoff, tool_calls = agent.respond("Track ORD-1001")
    assert answer
    assert fallback is True and handoff is True
    assert len(tool_calls) == 3
    assert sum(call["ok"] for call in tool_calls) == 3


def test_chat_api_includes_tool_call(monkeypatch, tmp_path) -> None:
    fake = FakeLLM(
        scripted_responses=[
            LLMResult(
                content="",
                tool_calls=[
                    ModelToolCall("get_order_status", {"order_id": "ORD-1001"}, "call-1")
                ],
            ),
            LLMResult(content="Your order was delivered 10 days ago."),
        ]
    )
    agent = SupportAgent(fake, StaticRetriever(), tool_registry=make_registry(tmp_path))
    monkeypatch.setattr(main, "build_agent", lambda: agent)
    response = TestClient(main.app).post(
        "/chat", json={"message": "Check status for ORD-1001"}
    )
    assert response.status_code == 200
    assert response.json()["tool_calls"] == [
        {"name": "get_order_status", "args": {"order_id": "ORD-1001"}, "ok": True}
    ]
