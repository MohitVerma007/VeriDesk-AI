"""FastAPI application for the basic support agent."""

from functools import lru_cache
from pathlib import Path
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.agent.support_agent import SupportAgent
from app.config import settings
from app.agent.prompts import FALLBACK_MESSAGE
from app.llm.factory import create_llm
from app.rag.embeddings import GeminiEmbedder
from app.rag.retriever import Retriever
from app.reliability.execution import strip_control_characters
from app.rag.store import VectorStore
from app.tools.registry import ToolRegistry
from app.observability.tracing import RequestMetrics, Trace

app = FastAPI(title="AI Support Agent Demo")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_length)
    history: list[HistoryMessage] = Field(default_factory=list)


class ToolCall(BaseModel):
    name: str
    args: dict[str, object] = Field(default_factory=dict)
    ok: bool


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    fallback: bool = False
    handoff: bool = False
    trace_id: str


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = PROJECT_ROOT / "data" / "kb_index.json"
TRACE_DIR = PROJECT_ROOT / "data" / "traces"
request_metrics = RequestMetrics()


@lru_cache(maxsize=1)
def build_agent() -> SupportAgent:
    embedder = GeminiEmbedder()
    store = VectorStore(
        INDEX_PATH,
        embedding_model=settings.embedding_model,
        dimension=settings.embedding_dimension,
    )
    return SupportAgent(
        create_llm(),
        Retriever(store, embedder, config=settings),
        tool_registry=ToolRegistry(),
    )


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/traces/{trace_id}")
def get_trace(trace_id: str) -> dict[str, object]:
    steps = Trace.read(trace_id, TRACE_DIR)
    if steps is None:
        raise HTTPException(status_code=404, detail="trace not found")
    return {"trace_id": trace_id, "steps": steps}


@app.get("/metrics")
def get_metrics() -> dict[str, int | float]:
    return request_metrics.snapshot()


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    started = time.monotonic()
    trace_id = uuid4().hex
    message = strip_control_characters(request.message)
    if not message.strip():
        raise HTTPException(status_code=422, detail="message must not be empty")
    trace = Trace(trace_id, TRACE_DIR)
    history = [item.model_dump() for item in request.history]
    history = history[-settings.max_history_messages :] if settings.max_history_messages else []
    history = [
        {"role": item["role"], "content": strip_control_characters(item["content"])}
        for item in history
    ]
    trace.add("input", message=message, history=history)
    try:
        answer, sources, fallback, handoff, tool_calls = build_agent().respond(
            message,
            history,
            trace=trace,
        )
    except Exception as exc:
        trace.add("request_error", failed=True, error_type=type(exc).__name__)
        answer, sources, fallback, handoff, tool_calls = (
            FALLBACK_MESSAGE + " Would you like me to create a support ticket?",
            [],
            True,
            True,
            [],
        )
    if not any(step["step"] == "decision" for step in trace.steps):
        trace.add(
            "grounding_check", passed=None, reason="not_applicable"
        )
        trace.add(
            "decision", outcome="fallback" if fallback else "answered",
            reason="request_error" if fallback else "completed",
            fallback=fallback, handoff=handoff,
        )
        trace.add(
            "output", answer=answer, sources=sources,
            tool_calls=tool_calls, fallback=fallback, handoff=handoff,
        )
    duration_ms = (time.monotonic() - started) * 1000
    request_metrics.record(
        duration_ms,
        fallback,
        any(not call.get("ok", False) for call in tool_calls),
    )
    return ChatResponse(
        answer=answer,
        sources=sources,
        tool_calls=tool_calls,
        fallback=fallback,
        handoff=handoff,
        trace_id=trace_id,
    )
