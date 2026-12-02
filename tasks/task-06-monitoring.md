# Task 06 — Monitoring: tracing and logging

Read `AGENTS.md`. Do only this task. Tasks 01-05 must be complete.

## Goal
Every request can be explained after the fact: "here is exactly where it failed."

## Build
- `src/app/observability/tracing.py`: a `Trace` object per request with ordered steps:
  `input`, `retrieval` (query, chunk ids, sources, scores), `llm_call` (latency, token counts from Ollama metadata such as `prompt_eval_count`/`eval_count` if available,
  attempt number), `tool_call` (name, args, result/error, latency), `grounding_check`, `decision`
  (answered / fallback / handoff + reason), `output`.
- Traces are written as JSON lines to `data/traces/` and returned by `GET /traces/{trace_id}`.
  The `trace_id` from `/chat` must match.
- Structured JSON logging (one line per event) with `trace_id`, level, event, duration_ms.
- **Redaction**: emails, phone numbers and card-like numbers (13-19 digits) replaced before anything is stored.
- CLI: `python -m app.observability.show_trace <trace_id>` pretty-prints the steps and highlights the failing step.
- Simple metrics endpoint `GET /metrics`: request count, avg latency, fallback rate, tool error rate (in-memory is fine).

## Do NOT
- Do not add external services (no Langfuse/Datadog/etc.) and no database.
- Do not log raw secrets, API keys or unredacted PII.
- Do not change agent behavior; observability only.
- Do not build the UI (Task 7).

## Acceptance criteria
- Tests: trace contains all expected steps for a happy path, a tool failure, and a no-context fallback;
  redaction test; `/traces/{id}` returns 200 and 404 correctly; metrics increment.
- README shows how to view the trace of a failing request (this is the demo moment).

## Report
End with the report format from AGENTS.md section 12, plus one sample redacted trace.
