# Compatibility name retained for callers that import the former adapter.
# It uses the active Cloudflare adapter; no Ollama client is constructed.
from app.llm.cloudflare import CloudflareLLM as OllamaLLM


# OLD OLLAMA IMPLEMENTATION
# Kept intentionally for rollback/reference.
# """LangChain-backed Ollama adapter."""
#
# from collections.abc import Sequence
#
# from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
#
# from app.llm.base import ChatMessage, LLMResult, ModelToolCall
#
#
# class OllamaLLM:
#     def __init__(self, model: object):
#         self._model = model
#
#     def generate(self, messages: Sequence[ChatMessage]) -> str:
#         result = self._model.invoke(self._convert_messages(messages))
#         return str(result.content)
#
#     def generate_with_tools(
#         self, messages: Sequence[ChatMessage], tools: Sequence[dict[str, object]]
#     ) -> LLMResult:
#         model = self._model.bind_tools(list(tools)) if tools else self._model
#         result = model.invoke(self._convert_messages(messages))
#         calls = [
#             ModelToolCall(
#                 name=call.get("name", ""),
#                 arguments=call.get("args"),
#                 call_id=call.get("id") or "",
#             )
#             for call in getattr(result, "tool_calls", [])
#         ]
#         calls.extend(
#             ModelToolCall(
#                 name=call.get("name", ""),
#                 arguments=call.get("args"),
#                 call_id=call.get("id") or "",
#                 error=call.get("error") or "Malformed tool call.",
#             )
#             for call in getattr(result, "invalid_tool_calls", [])
#         )
#         metadata = getattr(result, "response_metadata", {}) or {}
#         return LLMResult(
#             content=str(result.content),
#             tool_calls=calls,
#             prompt_eval_count=metadata.get("prompt_eval_count"),
#             eval_count=metadata.get("eval_count"),
#         )
#
#     @staticmethod
#     def _convert_messages(messages: Sequence[ChatMessage]):
#         converted = []
#         for message in messages:
#             if message.role == "system":
#                 converted.append(SystemMessage(content=message.content))
#             elif message.role == "user":
#                 converted.append(HumanMessage(content=message.content))
#             elif message.role == "tool":
#                 converted.append(
#                     ToolMessage(
#                         content=message.content,
#                         tool_call_id=message.tool_call_id or "unknown",
#                         name=message.name,
#                     )
#                 )
#             else:
#                 converted.append(
#                     AIMessage(content=message.content, tool_calls=message.tool_calls)
#                     if message.tool_calls
#                     else AIMessage(content=message.content)
#                 )
#         return converted
