# Task 08 — Review, security tests, fixes, deploy

Read `AGENTS.md`. Do only this task. Tasks 01-07 must be complete.

## Phase A — Review only (STOP for approval)
Do NOT change code in this phase. Write `REVIEW.md` covering:
1. **Code review**: bugs, unclear code, missing tests, risky assumptions. Rank by severity.
2. **Security review**: secrets handling, prompt injection paths (user text, KB content, tool output),
   PII in logs/traces, CORS, input limits, dependency risks.
3. **Edge cases**: empty/very long input, Unicode/Hinglish, repeated messages, malformed history,
   tool failure mid-conversation, KB empty/missing, LLM returns invalid tool args.
4. A proposed fix list with an effort estimate for each item.

**STOP. The human will tell you which fixes to apply.**

## Phase B — Fixes, tests, deploy (after approval)
- Apply only the approved fixes.
- Add tests for: prompt injection (direct, via KB text, via tool output), long input, empty input,
  Hinglish input, tool failure, no-context, malformed history.
- Re-run `pytest` and `python eval/run_eval.py`; report final numbers.
- Deployment:
  - `Dockerfile` for the backend (and serving the built frontend, or a separate static build).
  - `.dockerignore`, health check on `/health`, non-root user.
  - `docker-compose.yml` with an `ollama` service (model pulled on first start) and the app service.
  - `DEPLOY.md`: how to run with compose on a machine/VPS with enough RAM (about 8 GB recommended for llama3.2:3b),
    how to pull the model, how to run ingest. Note that typical free cloud tiers cannot run Ollama; for a demo,
    running locally and screen-recording is a valid plan.
  - Config only via env vars.
- `README.md` final: what it is, architecture diagram (text/mermaid), how to run, eval table, failure modes.
- `DEMO_SCRIPT.md`: a 3-minute demo flow: policy answer with sources -> order tool -> out-of-scope fallback
  -> show the trace of a failure -> show the Recall@K table.

## Do NOT
- Do not apply fixes that were not approved.
- Do not add new features.
- Do not edit the golden dataset to improve scores.
- Do not commit `.env` or any secret.

## Acceptance criteria
- `pytest` passes, Docker image builds, `/health` works in the container.
- `REVIEW.md` items are each marked fixed / deferred (with reason).

## Report
End with the report format from AGENTS.md section 12.
