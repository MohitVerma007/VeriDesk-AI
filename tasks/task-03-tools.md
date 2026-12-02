# Task 03 — Tools (order lookup, return eligibility, support ticket)

Read `AGENTS.md`. Do only this task. Tasks 01-02 must be complete.

## Goal
Let the agent call 3 tools safely, using mock data. No real backend.

## Tools
1. `get_order_status(order_id: str)` -> status, items, expected_delivery or delivered_days_ago.
2. `check_return_eligibility(order_id: str)` -> `eligible: bool`, `reason`, `days_since_delivery`.
   Rule: delivered and within 30 days -> eligible. Not delivered, cancelled, or older than 30 days -> not eligible.
3. `create_support_ticket(summary: str, order_id: str | None)` -> `ticket_id` (generated locally, stored in memory or a JSON file under `data/`).

## Mock data (`src/app/tools/mock_orders.json`)
| order_id | status | notes |
|---|---|---|
| ORD-1001 | delivered | delivered_days_ago: 10 |
| ORD-1002 | shipped | expected delivery in 2 days |
| ORD-1003 | delivered | delivered_days_ago: 45 |
| ORD-1004 | cancelled | cancelled before shipping |

## Build
- `src/app/tools/registry.py`: tool registry with pydantic input schemas, JSON schema exposed to the LLM.
- Order ID format validated (`ORD-` + 4 digits). Invalid or missing args -> structured error, not an exception.
- Use LangChain tool calling (`bind_tools` on `ChatOllama`). llama3.2:3b supports it but is unreliable, so:
  treat malformed/unknown tool calls as errors (never crash), allow at most one corrective retry, then fall back safely.
- Agent loop: LLM may request tools; validate args; run; feed result back; max **3 tool calls per turn**.
- Tool errors and `order not found` return `{ "ok": false, "error": "..." }` and the agent explains plainly.
- `/chat` returns `tool_calls` with `name`, `args`, `ok`.
- If the user did not give an order ID, the agent asks for it instead of calling a tool.

## Do NOT
- Do not add any tool that approves refunds, edits orders, or moves money.
- Do not implement retries/timeouts (Task 5), tracing (Task 6), evaluation (Task 4), or UI.
- Do not let the LLM see or invent order data that did not come from a tool.

## Acceptance criteria
- Tests (FakeLLM scripted to request tools, including a malformed tool call from the model): each tool happy path, invalid ID, unknown order, missing arg
  -> clarifying question, max-3-calls limit, tool result appears in `tool_calls`.
- Return-eligibility tests cover ORD-1001 (eligible), ORD-1003 (not eligible), ORD-1004 (not eligible).

## Report
End with the report format from AGENTS.md section 12.
