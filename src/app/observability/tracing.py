"""PII-redacted JSONL request traces and structured event logging."""

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any

logger = logging.getLogger("app.observability")

EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
PHONE_RE = re.compile(r"(?<![A-Za-z0-9])\+?\d[\d ().-]{7,}\d(?![A-Za-z0-9])")
TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\b"
)
TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def redact(value: Any) -> Any:
    """Recursively redact email addresses, phone numbers, and 13-19 digit cards."""
    if isinstance(value, str):
        timestamps: list[str] = []

        def preserve_timestamp(match: re.Match[str]) -> str:
            timestamps.append(match.group(0))
            return f"__TRACE_TIME_{len(timestamps) - 1}__"

        value = TIMESTAMP_RE.sub(preserve_timestamp, value)
        value = EMAIL_RE.sub("[REDACTED_EMAIL]", value)
        value = CARD_RE.sub("[REDACTED_CARD]", value)
        value = PHONE_RE.sub("[REDACTED_PHONE]", value)
        for index, timestamp in enumerate(timestamps):
            value = value.replace(f"__TRACE_TIME_{index}__", timestamp)
        return value
    if isinstance(value, dict):
        return {str(key): redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return redact(str(value))


class Trace:
    """Append ordered, already-redacted trace steps to one JSONL file."""

    def __init__(self, trace_id: str, directory: str | Path):
        if not TRACE_ID_RE.fullmatch(trace_id):
            raise ValueError("trace_id must be a UUID hex string")
        self.trace_id = trace_id
        self.directory = Path(directory)
        self.path = self.directory / f"{trace_id}.jsonl"
        self._lock = Lock()
        self.steps: list[dict[str, Any]] = []
        self._available = True
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            self._available = False

    def add(self, step: str, **data: Any) -> dict[str, Any]:
        event = redact(
            {
                "trace_id": self.trace_id,
                "step": step,
                "timestamp": datetime.now(UTC).isoformat(),
                **data,
            }
        )
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            if self._available:
                try:
                    with self.path.open("a", encoding="utf-8") as output:
                        output.write(line + "\n")
                except OSError:
                    self._available = False
                    event["persistence_error"] = True
            self.steps.append(event)
        logger.info(
            json.dumps(
                {
                    "trace_id": self.trace_id,
                    "level": "INFO",
                    "event": step,
                    "duration_ms": event.get("duration_ms", 0.0),
                },
                separators=(",", ":"),
            )
        )
        return event

    @staticmethod
    def read(trace_id: str, directory: str | Path) -> list[dict[str, Any]] | None:
        if not TRACE_ID_RE.fullmatch(trace_id):
            return None
        path = Path(directory) / f"{trace_id}.jsonl"
        if not path.is_file():
            return None
        try:
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        except (OSError, json.JSONDecodeError):
            return None


class RequestMetrics:
    """Thread-safe process-local request counters."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._requests = 0
        self._latency_total_ms = 0.0
        self._fallbacks = 0
        self._tool_errors = 0

    def record(self, duration_ms: float, fallback: bool, tool_error: bool) -> None:
        with self._lock:
            self._requests += 1
            self._latency_total_ms += duration_ms
            self._fallbacks += int(fallback)
            self._tool_errors += int(tool_error)

    def snapshot(self) -> dict[str, int | float]:
        with self._lock:
            count = self._requests
            return {
                "request_count": count,
                "avg_latency_ms": self._latency_total_ms / count if count else 0.0,
                "fallback_rate": self._fallbacks / count if count else 0.0,
                "tool_error_rate": self._tool_errors / count if count else 0.0,
            }
