"""LLM interface and shared message type."""

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, object]] = field(default_factory=list)


@dataclass(frozen=True)
class ModelToolCall:
    name: str
    arguments: object
    call_id: str
    error: str | None = None


@dataclass(frozen=True)
class LLMResult:
    content: str
    tool_calls: list[ModelToolCall] = field(default_factory=list)
    prompt_eval_count: int | None = None
    eval_count: int | None = None


class LLMClient(Protocol):
    def generate(self, messages: Sequence[ChatMessage]) -> str:
        """Return one assistant response for the supplied conversation."""

    def generate_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, object]]
    ) -> LLMResult:
        """Return an assistant response, optionally requesting tools."""
