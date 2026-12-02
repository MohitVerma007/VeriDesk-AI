# AI Support Agent Demo (Codex setup)

Tested, evaluated, observable customer-support agent: RAG + tools + Recall@K + fallback/handoff + tracing.

## Codex ke saath kaise chalana hai
1. Codex CLI install karo aur is folder ke root mein chalao:
   ```
   npm i -g @openai/codex
   cd ai-agent-demo
   codex
   ```
   Codex `AGENTS.md` ko khud padhta hai.
2. Approval mode aisa rakho ki code changes chalne se pehle tumhe dikhein/poochhe.
3. Ek time par ek task. Har task ke liye ye line paste karo:

| Task | Prompt |
|---|---|
| 1 | `Read AGENTS.md and tasks/task-01-basic-agent.md. Do only Phase A, then stop for my approval.` |
| 1 (after OK) | `Approved. Do Phase B of tasks/task-01-basic-agent.md.` |
| 2 | `Read AGENTS.md and tasks/task-02-rag.md. Do only that task.` |
| 3 | `Read AGENTS.md and tasks/task-03-tools.md. Do only that task.` |
| 4 | `Read AGENTS.md and tasks/task-04-evaluation.md. Do only that task.` |
| 5 | `Read AGENTS.md and tasks/task-05-reliability.md. Do only that task.` |
| 6 | `Read AGENTS.md and tasks/task-06-monitoring.md. Do only that task.` |
| 7 | `Read AGENTS.md and tasks/task-07-frontend.md. Do only that task.` |
| 8 | `Read AGENTS.md and tasks/task-08-review-deploy.md. Do Phase A only, then stop.` |
| 8 (after OK) | `Approved fixes: <list>. Do Phase B of tasks/task-08-review-deploy.md.` |

## Time plan (7 hours)
- 0:00-0:30 AGENTS.md check + Task 1 Phase A
- 0:30-2:00 Task 1 (B), 2, 3
- 2:00-3:00 Task 7 (UI, max 60 min) — ya isse last mein karo agar time kam ho
- 3:00-4:00 Task 4 (evaluation)
- 4:00-5:30 Task 5 + 6
- 5:30-7:00 Task 8 (review, tests, deploy)

## Har task ke baad
- `pytest` khud chalao aur output dekho.
- Report padho, "Known gaps" par dhyan do.
- Tests pass hone par hi agla task.
- Task 4 mein golden dataset aur KB agent ko edit nahi karne dena, taaki Recall@K honest rahe.

## Setup
```
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```
Prerequisites: Python 3.11+, a Gemini API key, and Cloudflare Workers AI account credentials.
Copy `.env.example` to `.env` and set `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, and
`CLOUDFLARE_API_TOKEN`. The sample file intentionally leaves credential values blank. Start the API:
```sh
uvicorn app.main:app --reload --app-dir src
```
Run tests with:
```sh
pytest
```
Build the local knowledge-base index with:
```sh
python -m app.rag.ingest
```
Build the vector index with Gemini embeddings after configuring the API key. The first run after
switching embedding providers must re-create the index because MiniLM vectors cannot be mixed with
Gemini vectors. To manually check retrieval and citations, start the API and ask:
`How many days to return an item?` The response should cite `returns_policy.md`.
Run the quality evaluation with the configured providers, or use the offline fake mode:
```sh
python eval/run_eval.py
python eval/run_eval.py --fake
```
Both write a timestamped JSON report and refresh `eval/results/latest.md`. The real-model
evaluation uses the configured Gemini and Cloudflare credentials; `--fake` remains offline.

## Failure modes
LLM, embedding, and tool calls use configured timeouts and retry transient failures up to
`MAX_RETRIES` attempts within a per-request budget. When a dependency remains unavailable, the
agent logs the failure and returns the standard safe fallback with human handoff. It also falls
back when retrieval finds no relevant evidence or a generated day count or rupee amount is absent
from the retrieved context and tool results. A fallback offers to open a support ticket; the
agent creates one only after the customer explicitly agrees. Chat input is limited by
`MAX_MESSAGE_LENGTH`, history is limited by `MAX_HISTORY_MESSAGES` (oldest entries are removed),
and control characters are stripped.

## View a request trace
`POST /chat` returns a `trace_id`. To inspect a failed request, fetch
`GET /traces/<trace_id>` or run `python -m app.observability.show_trace <trace_id>` from the
project root. The CLI marks failed retrieval, LLM, grounding, and tool steps. Traces are redacted
JSONL files under `data/traces/`. `GET /metrics` reports process-local request count, average
latency, fallback rate, and tool error rate.

## Frontend demo
Start the API from the project root with `uvicorn app.main:app --reload --app-dir src`. In a
second terminal, run `cd frontend`, `npm install`, and `npm run dev`, then open
`http://localhost:5173`. Set `VITE_API_URL` in `frontend/.env.local` if the API runs somewhere
other than `http://localhost:8000`. Development CORS allows only `http://localhost:5173`.

Manual demo checklist:
1. Ask “How many days to return an item?” and confirm the answer shows a `returns_policy.md` source chip.
2. Ask “Where is order ORD-1002?” and confirm a successful tool badge appears.
3. Ask “What is the weather in Delhi?” and confirm the fallback badge and human handoff notice appear.
4. Expand **Trace** on any assistant response and confirm its ordered request steps load.

LLM: Cloudflare Workers AI OpenAI-compatible Chat Completions using
`@cf/meta/llama-3.2-3b-instruct` at the account-scoped `/ai/v1` endpoint. Embeddings: Gemini
`gemini-embedding-001`, with 3072-dimensional normalized vectors.
Dummy KB facts (30-day return, Rs. 49 shipping, 12-month warranty) demo ke hisaab se badal sakte ho.
Badlo to `eval/golden_dataset.json` ke `expected_answer` bhi update karo.

## Mock support tools
Tool tests use local mock orders `ORD-1001` through `ORD-1004`. Try asking for an order status,
return eligibility, or a support ticket in `/chat`. Order lookups require an order ID supplied by
the user; support tickets are stored locally in `data/support_tickets.json`.
