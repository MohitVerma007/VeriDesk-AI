# Task 01 — Basic Agent (no RAG, no tools, no UI)

Read `AGENTS.md` first. Do only this task.

## Goal
A working FastAPI backend with a basic LLM-powered support agent, a clean project skeleton, and tests.

## Phase A — Propose (STOP for approval)
Before writing any code, reply with:
1. The exact folder/file structure you will create under `src/app/`, `tests/`, plus `pyproject.toml`.
2. The interface for the LLM client (method names, input/output types) and how a `FakeLLM` plugs in.
   The real implementation must wrap LangChain `ChatOllama` (see "Model setup" below).
3. The main design decisions (config loading, system prompt location, response model).

**STOP. Wait for the human to approve before Phase B.**

## Phase B — Build (after approval)
- `pyproject.toml` with deps (fastapi, uvicorn, pydantic, python-dotenv, langchain-core, langchain-ollama, langchain-huggingface, sentence-transformers, numpy) and a `[dev]` extra (pytest, httpx). Package installable with `pip install -e ".[dev]"`.
- `src/app/config.py`: settings from env (see `.env.example`), validated with pydantic.
- `src/app/llm/`: `LLMClient` interface, `OllamaLLM` implementation (wraps `ChatOllama`), `FakeLLM` for tests,
  and `factory.py` with `create_llm()` and `create_embedding_model()` (see "Model setup").
- `src/app/agent/`: `SupportAgent.respond(message, history)`; system prompt kept in its own file
  (`prompts.py`), implementing the behavior rules in AGENTS.md section 5 that apply without RAG/tools.
  Without KB access, the agent must NOT make up policy facts; for policy questions it uses `FALLBACK_MESSAGE`.
- `src/app/main.py`: `GET /health`, `POST /chat` following the API contract (AGENTS.md section 6).
  Unused fields (`sources`, `tool_calls`) return empty lists; `trace_id` can be a UUID for now.
- Input validation: empty message -> 422; message longer than 2000 chars -> 422.
- `README.md` run section updated with exact commands, including prerequisites: Ollama installed and running, `ollama pull llama3.2:3b`.
- If Ollama is unreachable or the model is missing, `/chat` returns a safe error message (no stack trace) and the app still starts.

## Model setup (use exactly these local models)
```python
# src/app/llm/factory.py  (reference; read values from config/env)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

def create_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                 encode_kwargs={"normalize_embeddings": True})

def create_llm():
    return ChatOllama(model="llama3.2:3b", temperature=0)   # must return the model
```
Model name, base URL and temperature come from config, with these as defaults.
In this task only `create_llm()` is used; the embedding factory is created now but wired in Task 02.

## Do NOT
- Do not implement RAG, vector stores, tools, retries, tracing, or a UI.
- Do not use OpenAI or any cloud LLM. Do not hardcode model names outside config defaults.
- Do not call real Ollama in default tests.

## Acceptance criteria
- `pytest` passes using only `FakeLLM`.
- Tests cover: /health, valid chat, empty message, too-long message, LLM exception -> safe error (no stack trace).
- App starts with `uvicorn app.main:app --app-dir src` when env vars are set.

## Report
End with the report format from AGENTS.md section 12.
