# Task 05 — Reliability: hallucination control, fallback, handoff, timeouts, retries

Read `AGENTS.md`. Do only this task. Tasks 01-04 must be complete. Baseline eval numbers exist.

## Goal
Make the agent fail safely and predictably.

## Build
1. **Hallucination control**
   - Strengthen the prompt: answer only from CONTEXT/tool results; say when unsure.
   - Add a lightweight grounding check after generation: if the answer states policy numbers
     (days, Rs. amounts) that do not appear in the retrieved chunks or tool results, replace the answer
     with `FALLBACK_MESSAGE` and set `fallback=true`. Keep this check simple and documented.
2. **Fallback + human handoff**
   - Fallback conditions: no relevant context, out of scope, grounding check failed, repeated tool failure.
   - Handoff: `handoff=true` on fallback or when the user explicitly asks for a human. When handing off,
     offer to create a support ticket via `create_support_ticket` (do not create one without the user agreeing).
3. **Timeouts**: every LLM, embedding and tool call uses a timeout from config (local 3B inference can be slow; default 60s for LLM). Add a total per-request budget.
4. **Retries**: exponential backoff with jitter, only for transient errors (timeouts, connection errors to Ollama, 5xx),
   max attempts from `MAX_RETRIES`. Never retry on 4xx validation errors.
5. **Graceful degradation**: if Ollama is down or the model is not pulled, say so in logs, and after retries return a safe message with `handoff=true`.
   If embeddings are down, same.
6. Input guards: max message length, max history length (truncate oldest), strip control characters.

## Do NOT
- Do not add tracing/logging infrastructure (Task 6) beyond plain `logging` calls.
- Do not edit the golden dataset or KB.
- Do not add a UI.
- Do not tune the relevance threshold to chase eval scores; if you change it, justify it in the report.

## Acceptance criteria
- Tests with failing fakes: timeout then success (retry works), repeated 5xx -> degraded response,
  4xx not retried, no-context -> fallback+handoff, grounding check triggers, history truncation.
- Re-run `python eval/run_eval.py` and report **before vs after** numbers (behavior pass rates especially).
- README has a short "Failure modes" section.

## Report
End with the report format from AGENTS.md section 12, plus the before/after table.
