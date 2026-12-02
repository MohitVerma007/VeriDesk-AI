"""FastAPI application for the basic support agent."""

from functools import lru_cache
from collections import deque
from pathlib import Path
import re
from ipaddress import ip_address
from threading import Lock
import time
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Literal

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
    allow_origins=settings.allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=settings.max_message_length)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=settings.max_message_length)
    history: list[HistoryMessage] = Field(
        default_factory=list, max_length=settings.max_history_messages
    )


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


class ClientRateLimiter:
    """Small process-local sliding-window limit keyed by the client address."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests: dict[str, deque[float]] = {}

    def retry_after(self, client: str, limit: int, window_seconds: int) -> int | None:
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            for key in list(self._requests):
                events = self._requests[key]
                while events and events[0] <= cutoff:
                    events.popleft()
                if not events:
                    del self._requests[key]
            events = self._requests.setdefault(client, deque())
            if len(events) >= limit:
                return max(1, int(events[0] + window_seconds - now + 0.999))
            events.append(now)
        return None


chat_rate_limiter = ClientRateLimiter()


def _client_address(request: Request) -> str:
    peer = request.client.host if request.client else "unknown"
    if settings.trust_cloudflare_client_ip:
        forwarded = request.headers.get("cf-connecting-ip")
        if forwarded:
            try:
                return str(ip_address(forwarded.strip()))
            except ValueError:
                return "unknown"
        return "unknown"
    return peer


@lru_cache(maxsize=1)
def build_agent() -> SupportAgent:
    # Validate all required credentials before making a provider request.
    settings.require_gemini_api_key()
    settings.require_cloudflare_credentials()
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
def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
    client_ip = _client_address(http_request)
    retry_after = chat_rate_limiter.retry_after(
        client_ip,
        settings.chat_rate_limit_requests,
        settings.chat_rate_limit_window_seconds,
    )
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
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
        message_text = str(exc)
        missing_key = re.search(
            r"\b(GEMINI_API_KEY|CLOUDFLARE_ACCOUNT_ID|CLOUDFLARE_API_TOKEN) is not set\b",
            message_text,
        )
        if missing_key:
            safe_detail = f"Configuration error: {missing_key.group(1)} is not set"
            raise HTTPException(status_code=503, detail=safe_detail) from None
        status = _provider_status(exc)
        if status in {401, 403}:
            raise HTTPException(
                status_code=503,
                detail="Provider authentication failed. Check GEMINI_API_KEY and Cloudflare credentials.",
            ) from None
        answer, sources, fallback, handoff, tool_calls = (
            FALLBACK_MESSAGE + " Would you like me to create a support ticket?",
            [],
            True,
            True,
            [],
        )
    auth_failure = next(
        (
            step
            for step in trace.steps
            if step.get("failed") and step.get("http_status") in {401, 403}
        ),
        None,
    )
    if auth_failure is not None:
        trace.add(
            "configuration_error",
            failed=True,
            http_status=auth_failure["http_status"],
            message="Provider authentication failed; verify configured API credentials.",
        )
        raise HTTPException(
            status_code=503,
            detail="Configuration error: provider authentication failed. Check GEMINI_API_KEY and Cloudflare credentials.",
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


def _provider_status(error: BaseException) -> int | None:
    current: BaseException | None = error
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        status = getattr(current, "status_code", None)
        if status is None:
            status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(status, int):
            return status
        current = current.__cause__ or current.__context__
    return None
