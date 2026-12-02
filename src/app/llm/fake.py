"""Configurable fake LLM for tests and local development."""

from collections.abc import Sequence

from app.llm.base import ChatMessage, LLMResult


class FakeLLM:
    def __init__(
        self,
        response: str = "Hello! How can I help?",
        error: Exception | None = None,
        scripted_responses: Sequence[LLMResult] | None = None,
    ):
        self.response = response
        self.error = error
        self.calls: list[Sequence[ChatMessage]] = []
        self.tool_calls: list[Sequence[ChatMessage]] = []
        self.scripted_responses = list(scripted_responses or [])

    def generate(self, messages: Sequence[ChatMessage]) -> str:
        self.calls.append(tuple(messages))
        if self.error is not None:
            raise self.error
        return self.response

    def generate_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, object]]
    ) -> LLMResult:
        self.tool_calls.append(tuple(messages))
        self.calls.append(tuple(messages))
        if self.error is not None:
            raise self.error
        if self.scripted_responses:
            return self.scripted_responses.pop(0)
        return LLMResult(content=self.response)
