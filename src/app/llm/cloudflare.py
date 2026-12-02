"""OpenAI-compatible adapter for Cloudflare Workers AI."""

import json
import logging
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.llm.base import ChatMessage, LLMResult, ModelToolCall

logger = logging.getLogger(__name__)


def normalize_cloudflare_request_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep empty assistant tool-call content as an empty string on the wire."""
    for message in payload.get("messages", []):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            if message.get("content") is None:
                message["content"] = ""
    return payload


def cloudflare_chat_model_class(base_class: type) -> type:
    """Adapt ChatOpenAI's serialized payload to Cloudflare's tool-call schema."""
    class CloudflareChatModel(base_class):
        def _get_request_payload(
            self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any
        ) -> dict[str, Any]:
            payload = normalize_cloudflare_request_payload(
                super()._get_request_payload(input_, stop=stop, **kwargs)
            )
            logger.info(
                json.dumps(
                    {"event": "cloudflare_request_shape", **_request_shape(payload)},
                    separators=(",", ":"),
                )
            )
            return payload

    return CloudflareChatModel


def _request_shape(payload: dict[str, Any]) -> dict[str, Any]:
    messages = []
    for message in payload.get("messages", []):
        content = message.get("content")
        row: dict[str, Any] = {
            "role": message.get("role"),
            "keys": sorted(message),
            "content_type": type(content).__name__,
            "content_state": (
                "null" if content is None else "empty" if content == "" else "value"
            ),
        }
        if "tool_call_id" in message:
            row["tool_call_id"] = message["tool_call_id"]
        if "tool_calls" in message:
            row["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "keys": sorted(call),
                    "arguments_type": type(
                        call.get("function", {}).get("arguments")
                    ).__name__,
                }
                for call in message["tool_calls"]
            ]
        messages.append(row)
    return {
        "roles": [message.get("role") for message in payload.get("messages", [])],
        "messages": messages,
        "tools_count": len(payload.get("tools", [])),
        "tool_names": [
            tool.get("function", {}).get("name") for tool in payload.get("tools", [])
        ],
    }


class CloudflareLLM:
    def __init__(self, model: object):
        self._model = model

    def generate(self, messages: Sequence[ChatMessage]) -> str:
        result = self._model.invoke(self._convert_messages(messages))
        return str(result.content)

    def generate_with_tools(
        self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, object]]
    ) -> LLMResult:
        model = self._model.bind_tools(list(tools)) if tools else self._model
        result = model.invoke(self._convert_messages(messages))
        calls = [
            ModelToolCall(
                name=call.get("name", ""),
                arguments=call.get("args"),
                call_id=call.get("id") or "",
            )
            for call in (getattr(result, "tool_calls", None) or [])
        ]
        calls.extend(
            ModelToolCall(
                name=call.get("name", ""),
                arguments=call.get("args"),
                call_id=call.get("id") or "",
                error=call.get("error") or "Malformed tool call.",
            )
            for call in (getattr(result, "invalid_tool_calls", None) or [])
        )
        metadata = getattr(result, "response_metadata", {}) or {}
        usage = metadata.get("usage") or metadata.get("token_usage") or {}
        usage_metadata = getattr(result, "usage_metadata", {}) or {}
        prompt_tokens = usage.get(
            "prompt_tokens",
            usage_metadata.get("input_tokens", metadata.get("prompt_eval_count")),
        )
        completion_tokens = usage.get(
            "completion_tokens",
            usage_metadata.get("output_tokens", metadata.get("eval_count")),
        )
        return LLMResult(
            content=str(result.content or ""),
            tool_calls=calls,
            prompt_eval_count=prompt_tokens,
            eval_count=completion_tokens,
        )

    @staticmethod
    def _convert_messages(messages: Sequence[ChatMessage]):
        converted = []
        for message in messages:
            if message.role == "system":
                converted.append(SystemMessage(content=message.content))
            elif message.role == "user":
                converted.append(HumanMessage(content=message.content))
            elif message.role == "tool":
                converted.append(
                    ToolMessage(
                        content=message.content,
                        tool_call_id=message.tool_call_id or "unknown",
                        name=message.name,
                    )
                )
            else:
                converted.append(
                    AIMessage(content=message.content, tool_calls=message.tool_calls)
                    if message.tool_calls
                    else AIMessage(content=message.content)
                )
        return converted
