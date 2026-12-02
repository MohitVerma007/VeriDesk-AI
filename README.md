# AI Support Agent Demo

A tested customer-support agent for a fictional store. It answers policy questions from a Markdown knowledge base, looks up order details with validated tools, refuses unsupported questions, and records request traces and quality evaluations.

## Architecture

```mermaid
flowchart LR
  U[React frontend] --> API[FastAPI /chat]
  API --> RAG[Retriever + local NumPy index]
  RAG --> GEM[Gemini gemini-embedding-001]
  API --> CF[Cloudflare Workers AI]
  API --> TOOLS[Validated order and ticket tools]
  API --> TRACE[Redacted JSONL traces + metrics]
  KB[Markdown knowledge base] --> INGEST[Ingestion]
  INGEST --> GEM
  INGEST --> IDX[(Vector index)]
  IDX --> RAG
```

## Run locally

Use Python 3.11+ and Node 20+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, and `CLOUDFLARE_API_TOKEN` in `.env`. Set `ALLOWED_ORIGINS` to a comma-separated list of exact browser origins. Do not use `*`. The default chat limit is 30 requests per IP per 60 seconds; configure it with `CHAT_RATE_LIMIT_REQUESTS` and `CHAT_RATE_LIMIT_WINDOW_SECONDS`. Keep `TRUST_CLOUDFLARE_CLIENT_IP=false` except when the service is behind a trusted Cloudflare edge that overwrites `CF-Connecting-IP`.

Build the index, then start the API and frontend:

```powershell
python -m app.rag.ingest
uvicorn app.main:app --reload --app-dir src
cd frontend
npm ci
npm run dev
```

The index is built with Gemini embeddings. Rebuild it after changing the embedding model. The default LLM is Cloudflare `@cf/google/gemma-4-26b-a4b-it`, which Cloudflare documents as supporting function calling. `LLM_MODEL` can override it.

Run tests and evaluations:

```powershell
pytest
python eval/run_eval.py
python eval/run_eval.py --fake
```

The real evaluation sends user questions and retrieved context to the configured providers. `--fake` uses deterministic local fakes.

## Evaluation

The committed baseline predates the provider migration and used Ollama/HuggingFace. Retrieval is embedding-dependent, so its values are not directly comparable with the Gemini run.

| Run | Providers | Recall@3 | Recall@5 | Recall@10 | Behavior pass rate |
|---|---|---:|---:|---:|---:|
| Prior baseline (2026-12-02) | Ollama + HuggingFace | 0.893 | 0.964 | 1.000 | 96.0% (24/25) |
| Task 08 current run (2026-12-02) | Gemini + Cloudflare Gemma 4 | 0.929 | 1.000 | 1.000 | 96.0% (24/25) |

The real-provider evaluation's remaining behavior failure was `q09` (paraphrase). At @3, retrieval missed one of two multi-document queries; Recall@5 and @10 were 1.000. The golden dataset and KB were not changed.

## Failure modes

Provider calls use configured timeouts and bounded transient retries. Missing credentials produce a clear configuration error; provider authentication failures produce a sanitized message. If dependencies fail, retrieval has no relevant evidence, or a numeric policy claim lacks evidence, the agent returns the safe fallback and offers human handoff. The agent never creates a support ticket without explicit user agreement. Chat input and history are bounded, and control characters are stripped.

`POST /chat` is rate-limited per client IP. The in-memory limiter applies within one process; use a shared gateway/rate limiter before running multiple replicas. `/traces/{id}` and `/metrics` are public and have no authentication. Anyone who can reach the API can read traces and metrics, so use this configuration only on a trusted/private deployment or protect it with an external gateway. The frontend trace panel can fetch traces directly.

## Data privacy

Chat messages, conversation history, retrieved knowledge-base text, and tool results can be sent to third-party providers: Google Gemini for query/document embeddings and Cloudflare Workers AI for response generation. Provider processing, retention, and data-use terms depend on account tier and current provider terms. Do not submit passwords, OTPs, payment card details, or other sensitive personal information. Traces are stored locally as redacted JSONL, but redaction is not complete; restrict access and apply an operational retention policy.

## Traces and administration

An API response includes a `trace_id`. Retrieve it directly:

```sh
curl http://localhost:8000/traces/<trace_id>
curl http://localhost:8000/metrics
```

When running locally, `python -m app.observability.show_trace <trace_id>` reads a trace file directly. `/health` reports process health; container startup creates the vector index if it is missing.

## Deployment

See [DEPLOY.md](DEPLOY.md) for Render configuration, environment variables, startup ingestion, health checks, and key rotation. For a demo video, running the app locally and screen-recording it is a valid alternative to cloud deployment.
