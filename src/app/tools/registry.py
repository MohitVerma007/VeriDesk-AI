"""Pydantic-validated registry for the local mock support tools."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

TOOL_DIR = Path(__file__).resolve().parent
DEFAULT_ORDERS_PATH = TOOL_DIR / "mock_orders.json"
DEFAULT_TICKETS_PATH = TOOL_DIR.parents[2] / "data" / "support_tickets.json"
ORDER_ID_PATTERN = r"^ORD-\d{4}$"


class OrderIdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=ORDER_ID_PATTERN)


class TicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1, max_length=500)
    order_id: str | None = Field(default=None, pattern=ORDER_ID_PATTERN)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[BaseModel], dict[str, object]]

    def llm_schema(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.input_model.model_json_schema(),
        }


@dataclass(frozen=True)
class ToolExecution:
    result: dict[str, object]
    ok: bool
    retryable: bool = False


class ToolRegistry:
    def __init__(
        self,
        orders_path: str | Path = DEFAULT_ORDERS_PATH,
        tickets_path: str | Path = DEFAULT_TICKETS_PATH,
    ):
        self.orders_path = Path(orders_path)
        self.tickets_path = Path(tickets_path)
        self._orders: dict[str, dict[str, object]] = json.loads(
            self.orders_path.read_text(encoding="utf-8")
        )
        self._specs = {
            "get_order_status": ToolSpec(
                "get_order_status",
                "Look up the status and delivery information for an order.",
                OrderIdInput,
                self._get_order_status,
            ),
            "check_return_eligibility": ToolSpec(
                "check_return_eligibility",
                "Check whether a delivered order is within the 30-day return window.",
                OrderIdInput,
                self._check_return_eligibility,
            ),
            "create_support_ticket": ToolSpec(
                "create_support_ticket",
                "Open a support ticket for the customer's issue; this does not approve a refund.",
                TicketInput,
                self._create_support_ticket,
            ),
        }

    @property
    def schemas(self) -> list[dict[str, object]]:
        return [spec.llm_schema() for spec in self._specs.values()]

    @property
    def names(self) -> set[str]:
        return set(self._specs)

    def execute(self, name: str, arguments: object) -> ToolExecution:
        spec = self._specs.get(name)
        if spec is None:
            return ToolExecution({"ok": False, "error": f"Unknown tool: {name}"}, False, True)
        if not isinstance(arguments, dict):
            return ToolExecution({"ok": False, "error": "Tool arguments must be an object."}, False, True)
        try:
            parsed = spec.input_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolExecution(
                {"ok": False, "error": f"Invalid arguments: {exc.errors()[0]['msg']}"},
                False,
                True,
            )
        try:
            return ToolExecution(spec.handler(parsed), True)
        except KeyError:
            return ToolExecution({"ok": False, "error": "Order not found."}, False)
        except (OSError, ValueError, json.JSONDecodeError):
            return ToolExecution({"ok": False, "error": "The support tool could not complete the request."}, False)

    def _find_order(self, order_id: str) -> dict[str, object]:
        try:
            return self._orders[order_id]
        except KeyError:
            raise KeyError(order_id) from None

    def _get_order_status(self, request: BaseModel) -> dict[str, object]:
        order_id = request.order_id
        order = self._find_order(order_id)
        result: dict[str, object] = {
            "ok": True,
            "order_id": order_id,
            "status": order["status"],
            "items": order.get("items", []),
        }
        for key in ("expected_delivery", "delivered_days_ago", "note"):
            if key in order:
                result[key] = order[key]
        return result

    def _check_return_eligibility(self, request: BaseModel) -> dict[str, object]:
        order_id = request.order_id
        order = self._find_order(order_id)
        status = order["status"]
        days_ago = order.get("delivered_days_ago")
        eligible = status == "delivered" and isinstance(days_ago, int) and 0 <= days_ago <= 30
        if status == "cancelled":
            reason = "The order was cancelled and was not delivered."
        elif status != "delivered":
            reason = "The order has not been delivered."
        elif not eligible:
            reason = "The order was delivered more than 30 days ago."
        else:
            reason = "The order was delivered within the 30-day return window."
        return {
            "ok": True,
            "order_id": order_id,
            "eligible": eligible,
            "reason": reason,
            "days_since_delivery": days_ago,
        }

    def _create_support_ticket(self, request: BaseModel) -> dict[str, object]:
        ticket_id = f"TKT-{uuid4().hex[:8].upper()}"
        self.tickets_path.parent.mkdir(parents=True, exist_ok=True)
        tickets = []
        if self.tickets_path.exists():
            tickets = json.loads(self.tickets_path.read_text(encoding="utf-8"))
        tickets.append(
            {
                "ticket_id": ticket_id,
                "summary": request.summary,
                "order_id": request.order_id,
            }
        )
        self.tickets_path.write_text(json.dumps(tickets, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "ticket_id": ticket_id}
