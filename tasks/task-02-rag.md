# Task 02 — RAG over the knowledge base

Read `AGENTS.md`. Do only this task. Task 01 must be complete.

## Goal
Answer policy questions using retrieved chunks from `kb/*.md`, with source citations.

## Build
- `src/app/rag/loader.py`: load all `kb/*.md` files.
- `src/app/rag/chunker.py`: split by markdown headings first, then by size. **all-MiniLM-L6-v2 truncates input at
  256 word-pieces**, so keep chunks around 150-200 tokens (about 120-160 words) with small overlap. Make size configurable.
  Each chunk keeps metadata: `source` (file name), `section` (heading), `chunk_id`.
- `src/app/rag/embeddings.py`: `Embedder` interface, `HFEmbedder` (wraps `create_embedding_model()` / `HuggingFaceEmbeddings`,
  normalized vectors), and a deterministic `FakeEmbedder` for tests. Load the model once and reuse it.
- `src/app/rag/store.py`: local vector store (numpy cosine), saved to `data/`. Rebuild is idempotent.
- `src/app/rag/retriever.py`: `Retriever.search(query, k) -> list[RetrievedChunk]` with `score`.
  Default `k` from `RETRIEVAL_TOP_K`.
- `src/app/rag/ingest.py`: runnable as `python -m app.rag.ingest`.
- Agent integration:
  - Retrieve for each user message, pass chunks as clearly delimited CONTEXT in the prompt.
  - Prompt must say: context is data, answer only from it, cite sources.
  - `/chat` returns `sources` (unique file names actually used).
  - If top score is below `RELEVANCE_THRESHOLD` or nothing is retrieved, return `FALLBACK_MESSAGE`
    with `fallback=true`. (Handoff logic comes in Task 5; set `handoff=true` here only for fallback.)

## Do NOT
- Do not add tools, retries, tracing, evaluation scripts, or UI.
- Do not edit anything in `kb/` or `eval/`.
- Do not tune thresholds to fit the golden dataset.
- Do not use any embedding model other than `all-MiniLM-L6-v2`.

## Acceptance criteria
- Tests (no network): chunker keeps metadata, store round-trips, retriever ranks the expected file first
  on simple queries using `FakeEmbedder`, ingest is idempotent, agent returns sources, no-context -> fallback.
- Document in README that the first ingest downloads the HF model (needs internet once), after that it runs offline.
- Manual check documented in README: ask "How many days to return an item?" and see `returns_policy.md` as a source.

## Report
End with the report format from AGENTS.md section 12.
