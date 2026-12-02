"""Support agent orchestration with grounded answers and bounded dependencies."""

import json
import logging
import re
import time
from collections.abc import Sequence

from app.agent.prompts import FALLBACK_MESSAGE, SYSTEM_PROMPT
from app.config import Settings, settings
from app.llm.base import ChatMessage, LLMClient, LLMResult
from app.rag.models import RetrievedChunk
from app.rag.retriever import Retriever
from app.reliability.execution import RequestBudget, run_with_retries, strip_control_characters
from app.tools.registry import ToolRegistry
from app.observability.tracing import Trace

logger = logging.getLogger(__name__)
MAX_TOOL_CALLS = 3
ORDER_ID_RE = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)
ORDER_TOOLS = {"get_order_status", "check_return_eligibility"}
CLARIFY_ORDER_ID = "Please share your order ID (for example, ORD-1234) so I can look it up."
TICKET_OFFER = " Would you like me to create a support ticket?"
HUMAN_OFFER = "I can connect you with a human agent. Would you like me to create a support ticket?"


def _policy_numbers(text: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    day_pattern = re.compile(
        r"\b(\d+(?:\.\d+)?(?:\s*(?:-|–|to)\s*\d+(?:\.\d+)?)?)"
        r"\s*(?:business\s+)?days?\b|\b(\d+(?:\.\d+)?)\s*[- ]day\b",
        re.IGNORECASE,
    )
    for match in day_pattern.finditer(text):
        values = match.group(1) or match.group(2)
        for value in re.findall(r"\d+(?:\.\d+)?", values):
            found.add(("days", value))
    for value in re.findall(
        r"(?:\bRs\.?\s*|\bINR\s*|₹\s*)(\d[\d,]*(?:\.\d+)?)"
        r"|\b(\d[\d,]*(?:\.\d+)?)\s+rupees?\b",
        text,
        flags=re.IGNORECASE,
    ):
        amount = (value[0] or value[1]).replace(",", "")
        found.add(("rupees", amount))
    for value in re.findall(
        r"delivered_days_ago[\"']?\s*[:=]\s*[\"']?(\d+)", text, flags=re.IGNORECASE
    ):
        found.add(("days", value))
    return found


def numbers_are_grounded(answer: str, grounding_text: str) -> bool:
    """Allow day counts and rupee amounts only when the same values occur in evidence."""
    return _policy_numbers(answer).issubset(_policy_numbers(grounding_text))


def _llm_error_details(error: Exception) -> tuple[int | None, str]:
    status = _error_status(error)
    body = getattr(error, "body", None)
    provider_error = None
    if isinstance(body, dict):
        errors = body.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict):
            provider_error = errors[0]
        elif isinstance(body.get("error"), dict):
            provider_error = body["error"]
        elif isinstance(body.get("error"), str):
            message = body["error"]
            provider_error = {"message": message}
        elif isinstance(body.get("message"), str):
            provider_error = {"message": body["message"]}
    message = provider_error.get("message") if provider_error else None
    if not isinstance(message, str) or not message:
        message = type(error).__name__
    message = re.sub(
        r"(?i)(bearer\s+|(?:api[_ -]?key|token)\s*[:=]\s*)[^\s,;]+",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)\b(?:cfut_[a-z0-9_-]+|AQ\.[a-z0-9._-]+|AIza[a-z0-9_-]+|sk-[a-z0-9_-]+)\b",
        "[REDACTED_CREDENTIAL]",
        message,
    )
    return status, message[:1000]


def _error_status(error: BaseException) -> int | None:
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
    match = re.search(
        r"(?i)(?:HTTP\s+|status(?:_code)?\s*[:=]?\s*|\b)(401\s+Unauthorized|403\s+Forbidden|401|403)\b",
        str(error),
    )
    if match is None:
        return None
    return int(re.match(r"\d+", match.group(1)).group(0))


class SupportAgent:
    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        config: Settings = settings,
        tool_registry: ToolRegistry | None = None,
    ):
        self._llm = llm
        self._retriever = retriever
        self._config = config
        self._relevance_threshold = config.relevance_threshold
        self._tool_registry = tool_registry

    def respond(
        self,
        message: str,
        history: Sequence[dict[str, str]] | None = None,
        budget: RequestBudget | None = None,
        trace: Trace | None = None,
    ) -> tuple[str, list[str], bool, bool, list[dict[str, object]]]:
        request_budget = budget or RequestBudget(self._config.request_budget_seconds)
        clean_message = strip_control_characters(message)
        clean_history = self._clean_history(history)
        try:
            response = self._respond(clean_message, clean_history, request_budget, trace)
        except Exception as exc:
            logger.error("Support request degraded (%s)", type(exc).__name__)
            response = self._fallback([])
            if trace is not None:
                trace.add(
                    "agent_error",
                    failed=True,
                    error_type=type(exc).__name__,
                    http_status=_error_status(exc),
                )
        if trace is not None:
            self._complete_trace(trace, response, clean_message)
        return response

    def _respond(
        self,
        message: str,
        history: Sequence[dict[str, str]],
        budget: RequestBudget,
        trace: Trace | None = None,
    ) -> tuple[str, list[str], bool, bool, list[dict[str, object]]]:
        provided_order_ids = self._user_order_ids(message, history)
        if self._ticket_agreed(message, history):
            return self._create_ticket(message, history, provided_order_ids, budget, trace)
        if self._explicitly_requests_human(message):
            return HUMAN_OFFER, [], False, True, []

        tool_intent = self._may_need_tool(message)
        if self._requires_order_id(message) and not provided_order_ids:
            if not self._has_general_policy_question(message):
                return CLARIFY_ORDER_ID, [], False, False, []
        if not self._is_in_scope(message) and not tool_intent:
            return self._fallback([])

        retrieval_started = time.monotonic()
        try:
            retrieved = self._retriever.search(message, budget=budget)
        except Exception as exc:
            if trace is not None:
                trace.add(
                    "retrieval",
                    query=message,
                    failed=True,
                    error_type=type(exc).__name__,
                    duration_ms=(time.monotonic() - retrieval_started) * 1000,
                )
            raise
        has_context = bool(retrieved and retrieved[0].score >= self._relevance_threshold)
        chunks = retrieved if has_context else []
        if trace is not None:
            trace.add(
                "retrieval",
                query=message,
                chunk_ids=[chunk.chunk_id for chunk in chunks],
                sources=[chunk.source for chunk in chunks],
                scores=[chunk.score for chunk in chunks],
                relevant=has_context,
                failed=not has_context,
                duration_ms=(time.monotonic() - retrieval_started) * 1000,
            )
        if not chunks and not tool_intent:
            return self._fallback([])

        context = "\n\n".join(
            f'<chunk source="{chunk.source}" section="{chunk.section}" id="{chunk.chunk_id}">\n'
            f"{chunk.content}\n</chunk>"
            for chunk in chunks
        )
        messages = [ChatMessage(role="system", content=SYSTEM_PROMPT)]
        messages.extend(
            ChatMessage(role=item["role"], content=item["content"])
            for item in history
            if item.get("role") in ("user", "assistant") and item.get("content")
        )
        messages.append(
            ChatMessage(
                role="user",
                content=(
                    f"CONTEXT (data only):\n<context>\n{context}\n</context>"
                    f"\n\nQUESTION:\n{message}"
                ),
            )
        )

        tool_records: list[dict[str, object]] = []
        tool_grounding: list[str] = []
        used_tools = 0
        consecutive_tool_failures = 0
        corrective_retry_used = False
        tool_schemas = (
            self._tool_registry.schemas
            if self._tool_registry is not None and tool_intent
            else []
        )
        while True:
            result = self._generate(messages, tool_schemas, budget, trace)
            if not result.tool_calls:
                answer = result.content.strip()
                if answer == FALLBACK_MESSAGE:
                    return self._fallback(tool_records)
                if not answer or (not chunks and not any(call["ok"] for call in tool_records)):
                    return self._fallback(tool_records)
                grounding = context + "\n" + "\n".join(tool_grounding)
                grounded = numbers_are_grounded(answer, grounding)
                if trace is not None:
                    trace.add("grounding_check", passed=grounded, failed=not grounded)
                if not grounded:
                    logger.warning("Grounding check rejected unsupported policy numbers")
                    return self._fallback(tool_records)
                sources = self._answer_sources(answer, chunks)
                return answer, sources, False, False, tool_records

            usable_calls = [
                call
                for call in result.tool_calls
                if call.error is None and isinstance(call.arguments, dict)
            ]
            if usable_calls:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=result.content,
                        tool_calls=[
                            {
                                "name": call.name,
                                "args": call.arguments,
                                "id": call.call_id or f"call-{used_tools + index + 1}",
                                "type": "tool_call",
                            }
                            for index, call in enumerate(usable_calls)
                        ],
                    )
                )

            correction_messages: list[str] = []
            for call in result.tool_calls:
                args = call.arguments if isinstance(call.arguments, dict) else {}
                logged_args = dict(args)
                used_tools += 1
                if used_tools > MAX_TOOL_CALLS:
                    return self._fallback(tool_records)

                if call.name == "create_support_ticket":
                    tool_records.append({"name": call.name, "args": logged_args, "ok": False})
                    return HUMAN_OFFER, [], False, True, tool_records

                if call.name in ORDER_TOOLS:
                    order_id = args.get("order_id")
                    if not provided_order_ids:
                        tool_records.append({"name": call.name, "args": logged_args, "ok": False})
                        return CLARIFY_ORDER_ID, [], False, False, tool_records
                    if isinstance(order_id, str) and order_id.upper() not in provided_order_ids:
                        tool_records.append({"name": call.name, "args": logged_args, "ok": False})
                        correction_messages.append("The order ID must be one the user supplied.")
                        continue

                try:
                    execution = self._run_tool(call.name, args, budget, trace)
                except Exception as exc:
                    logger.error("Support tool failed (%s)", type(exc).__name__)
                    execution_result = {
                        "ok": False,
                        "error": "The support tool is temporarily unavailable.",
                    }
                    execution_ok = False
                    retryable = False
                else:
                    execution_result = execution.result
                    execution_ok = execution.ok
                    retryable = execution.retryable

                if call.error is not None or retryable:
                    error = call.error or execution_result.get("error", "Tool request was rejected.")
                    tool_records.append({"name": call.name, "args": logged_args, "ok": False})
                    correction_messages.append(str(error))
                    continue

                tool_records.append({"name": call.name, "args": logged_args, "ok": execution_ok})
                tool_grounding.append(json.dumps(execution_result, ensure_ascii=False))
                if execution_result.get("error") == "Order not found.":
                    order_id = args.get("order_id", "that ID")
                    return (
                        f"Order {order_id} was not found. Please check the ID and try again.",
                        [],
                        False,
                        False,
                        tool_records,
                    )
                messages.append(
                    ChatMessage(
                        role="tool",
                        name=call.name,
                        tool_call_id=call.call_id or f"call-{used_tools}",
                        content=json.dumps(execution_result, ensure_ascii=False),
                    )
                )
                if execution_ok:
                    consecutive_tool_failures = 0
                else:
                    consecutive_tool_failures += 1
                    if consecutive_tool_failures >= 2:
                        logger.warning("Repeated tool failure; handing off")
                        return self._fallback(tool_records)

            if correction_messages:
                if corrective_retry_used:
                    return self._fallback(tool_records)
                corrective_retry_used = True
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            "The previous tool request was rejected: "
                            + "; ".join(correction_messages)
                            + ". Correct the tool request once or answer safely."
                        ),
                    )
                )

    def _generate(
        self,
        messages: Sequence[ChatMessage],
        tool_schemas: Sequence[dict[str, object]],
        budget: RequestBudget,
        trace: Trace | None = None,
    ) -> LLMResult:
        generate_with_tools = getattr(self._llm, "generate_with_tools", None)
        attempt_number = 0

        def operation(_timeout: float) -> LLMResult:
            nonlocal attempt_number
            attempt_number += 1
            started = time.monotonic()
            try:
                result = (
                    generate_with_tools(messages, tool_schemas)
                    if generate_with_tools is not None
                    else LLMResult(content=self._llm.generate(messages))
                )
            except Exception as exc:
                status, error_message = _llm_error_details(exc)
                logger.error(
                    json.dumps(
                        {
                            "event": "llm_call_failed",
                            "http_status": status,
                            "error_type": type(exc).__name__,
                            "error_message": error_message,
                        },
                        separators=(",", ":"),
                    )
                )
                if trace is not None:
                    trace.add(
                        "llm_call",
                        attempt=attempt_number,
                        failed=True,
                        error_type=type(exc).__name__,
                        http_status=status,
                        error_message=error_message,
                        duration_ms=(time.monotonic() - started) * 1000,
                    )
                raise
            if trace is not None:
                trace.add(
                    "llm_call",
                    attempt=attempt_number,
                    failed=False,
                    prompt_eval_count=result.prompt_eval_count,
                    eval_count=result.eval_count,
                    duration_ms=(time.monotonic() - started) * 1000,
                )
            return result
        return run_with_retries(
            operation,
            operation_name="Cloudflare request",
            timeout_seconds=self._config.llm_timeout_seconds,
            budget=budget,
            config=self._config,
        )

    def _run_tool(
        self, name: str, args: dict[str, object], budget: RequestBudget,
        trace: Trace | None = None,
    ):
        if self._tool_registry is None:
            return None
        attempt_number = 0

        def operation(_timeout: float):
            nonlocal attempt_number
            attempt_number += 1
            started = time.monotonic()
            try:
                result = self._tool_registry.execute(name, args)
            except Exception as exc:
                if trace is not None:
                    trace.add(
                        "tool_call", name=name, args=args, failed=True,
                        error_type=type(exc).__name__, attempt=attempt_number,
                        duration_ms=(time.monotonic() - started) * 1000,
                    )
                raise
            if trace is not None:
                trace.add(
                    "tool_call", name=name, args=args,
                    result=result.result, ok=result.ok, failed=not result.ok,
                    attempt=attempt_number,
                    duration_ms=(time.monotonic() - started) * 1000,
                )
            return result

        return run_with_retries(
            operation,
            operation_name=f"Tool {name}",
            timeout_seconds=self._config.tool_timeout_seconds,
            budget=budget,
            config=self._config,
        )

    def _create_ticket(
        self,
        message: str,
        history: Sequence[dict[str, str]],
        order_ids: set[str],
        budget: RequestBudget,
        trace: Trace | None = None,
    ) -> tuple[str, list[str], bool, bool, list[dict[str, object]]]:
        summary = " ".join(
            item["content"] for item in history if item.get("role") == "user"
        )
        summary = (summary + " " + message).strip()[:500]
        args: dict[str, object] = {"summary": summary}
        if order_ids:
            args["order_id"] = sorted(order_ids)[0]
        if self._tool_registry is None:
            return self._fallback([])
        try:
            execution = self._run_tool("create_support_ticket", args, budget, trace)
        except Exception as exc:
            logger.error("Ticket creation failed (%s)", type(exc).__name__)
            return self._fallback(
                [{"name": "create_support_ticket", "args": args, "ok": False}]
            )
        record = {"name": "create_support_ticket", "args": args, "ok": execution.ok}
        if not execution.ok:
            return self._fallback([record])
        return (
            f"Support ticket {execution.result['ticket_id']} has been created.",
            [],
            False,
            True,
            [record],
        )

    def _fallback(
        self, tool_calls: list[dict[str, object]]
    ) -> tuple[str, list[str], bool, bool, list[dict[str, object]]]:
        return FALLBACK_MESSAGE + TICKET_OFFER, [], True, True, tool_calls

    def _complete_trace(
        self,
        trace: Trace,
        response: tuple[str, list[str], bool, bool, list[dict[str, object]]],
        message: str,
    ) -> None:
        answer, sources, fallback, handoff, tool_calls = response
        if not any(step["step"] == "grounding_check" for step in trace.steps):
            trace.add("grounding_check", passed=None, reason="not_applicable")
        if fallback:
            grounding = next(
                (step for step in reversed(trace.steps) if step["step"] == "grounding_check"),
                {},
            )
            retrieval = next(
                (step for step in reversed(trace.steps) if step["step"] == "retrieval"),
                {},
            )
            if grounding.get("passed") is False:
                reason = "grounding_check_failed"
            elif any(
                step["step"] == "llm_call" and step.get("failed")
                for step in trace.steps
            ):
                reason = "llm_failure"
            elif retrieval and not retrieval.get("relevant", False):
                reason = "no_relevant_context"
            elif not self._is_in_scope(message):
                reason = "out_of_scope"
            elif any(step["step"] == "agent_error" for step in trace.steps):
                reason = "agent_error"
            else:
                reason = "fallback"
            outcome = "fallback"
        elif handoff:
            reason = "explicit_handoff_or_ticket"
            outcome = "handoff"
        else:
            reason = "grounded_answer_or_tool_response"
            outcome = "answered"
        trace.add(
            "decision", outcome=outcome, reason=reason,
            fallback=fallback, handoff=handoff,
        )
        trace.add(
            "output", answer=answer, sources=sources,
            tool_calls=tool_calls, fallback=fallback, handoff=handoff,
        )

    def _clean_history(
        self, history: Sequence[dict[str, str]] | None
    ) -> list[dict[str, str]]:
        items = [
            {
                "role": item.get("role", ""),
                "content": strip_control_characters(item.get("content", "")),
            }
            for item in history or ()
        ]
        if self._config.max_history_messages == 0:
            return []
        return items[-self._config.max_history_messages :]

    @staticmethod
    def _user_order_ids(
        message: str, history: Sequence[dict[str, str]]
    ) -> set[str]:
        user_text = [message]
        user_text.extend(
            item.get("content", "")
            for item in history
            if item.get("role") == "user"
        )
        return {order_id.upper() for text in user_text for order_id in ORDER_ID_RE.findall(text)}

    @staticmethod
    def _explicitly_requests_human(message: str) -> bool:
        lowered = message.casefold()
        return bool(
            re.search(
                r"\b(human|real person|live agent|representative|speak to (?:a )?person|talk to (?:a )?person)\b"
                r"|agent se baat|insaan|मानव|इंसान",
                lowered,
            )
        )

    @staticmethod
    def _ticket_agreed(message: str, history: Sequence[dict[str, str]]) -> bool:
        lowered = message.casefold().strip()
        direct_request = bool(
            re.search(r"\b(create|open|raise|make)\b.{0,40}\b(ticket)\b", lowered)
            or re.search(r"\b(ticket)\b.{0,20}\b(please|now)\b", lowered)
        )
        if direct_request:
            return True
        affirmative = lowered in {"yes", "yes please", "yeah", "sure", "okay", "ok", "haan", "हाँ"}
        previously_offered = any(
            item.get("role") == "assistant"
            and "create a support ticket" in item.get("content", "").casefold()
            for item in history
        )
        return affirmative and previously_offered

    @staticmethod
    def _has_general_policy_question(message: str) -> bool:
        lowered = message.casefold()
        cues = (
            "standard delivery", "shipping fee", "free shipping", "how many days",
            "refund take", "refund timeline", "warranty", "payment method",
        )
        return any(cue in lowered for cue in cues)

    @staticmethod
    def _requires_order_id(message: str) -> bool:
        lowered = message.casefold()
        cues = (
            "order status", "status of my order", "status of", "where is my order",
            "where is order", "track my order", "track order", "order tracking",
            "check my order", "check order status", "mera order kab", "मेरा ऑर्डर कब",
        )
        return any(cue in lowered for cue in cues)

    @classmethod
    def _may_need_tool(cls, message: str) -> bool:
        lowered = message.casefold()
        if cls._has_general_policy_question(message):
            return False
        if re.search(r"\b(create|open|raise|make)\b.{0,40}\bticket\b", lowered):
            return True
        if cls._requires_order_id(message):
            return True
        has_order_id = bool(ORDER_ID_RE.search(message))
        return has_order_id and any(
            cue in lowered
            for cue in (
                "status", "where is", "track", "tracking", "eligible", "eligibility",
                "return order", "return this order", "return my order",
            )
        )

    @staticmethod
    def _is_in_scope(message: str) -> bool:
        lowered = message.casefold()
        support_terms = (
            "order", "return", "refund", "shipping", "delivery", "payment", "pay",
            "wallet", "cod", "upi", "card", "warranty", "invoice", "cancel",
            "address", "support", "ticket", "damaged", "defective", "wrong item",
            "paise", "paisa", "mera order", "mi order",
        )
        return any(term in lowered for term in support_terms)

    @staticmethod
    def _answer_sources(answer: str, chunks: Sequence[RetrievedChunk]) -> list[str]:
        available_sources = {chunk.source for chunk in chunks}
        cited_sources = list(
            dict.fromkeys(
                citation
                for citation in re.findall(r"\[([^\]]+\.md)\]", answer)
                if citation in available_sources
            )
        )
        if cited_sources:
            return cited_sources
        return list(dict.fromkeys(chunk.source for chunk in chunks))
