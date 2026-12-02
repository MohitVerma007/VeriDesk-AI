"""Bounded execution with retries for transient dependency failures only."""

import logging
import random
import time
import unicodedata
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Callable, TypeVar

import httpx

from app.config import Settings, settings

T = TypeVar("T")
logger = logging.getLogger(__name__)


def strip_control_characters(text: str) -> str:
    return "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cc" or character in "\n\t"
    )


@dataclass
class RequestBudget:
    seconds: float = settings.request_budget_seconds
    _clock: Callable[[], float] = time.monotonic

    def __post_init__(self) -> None:
        self._deadline = self._clock() + self.seconds

    def remaining(self) -> float:
        remaining = self._deadline - self._clock()
        if remaining <= 0:
            raise TimeoutError("Request budget exhausted")
        return remaining

    def timeout_for(self, per_call_timeout: float) -> float:
        return min(per_call_timeout, self.remaining())


def is_transient_error(error: Exception) -> bool:
    if isinstance(
        error,
        (TimeoutError, FutureTimeout, ConnectionError, httpx.TimeoutException, httpx.NetworkError),
    ):
        return True
    status = getattr(error, "status_code", None)
    if status is None and getattr(error, "response", None) is not None:
        status = getattr(error.response, "status_code", None)
    return isinstance(status, int) and (status == 429 or 500 <= status <= 599)


def call_with_timeout(operation: Callable[[], T], timeout: float) -> T:
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="support-dependency")
    future: Future[T] = executor.submit(operation)
    try:
        return future.result(timeout=timeout)
    except FutureTimeout as exc:
        future.cancel()
        raise TimeoutError("Dependency call timed out") from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def run_with_retries(
    operation: Callable[[float], T],
    *,
    operation_name: str,
    timeout_seconds: float,
    budget: RequestBudget,
    config: Settings = settings,
    sleep: Callable[[float], None] = time.sleep,
    random_value: Callable[[], float] = random.random,
) -> T:
    """Run at most MAX_RETRIES attempts; retry only transient transport failures."""
    attempts = max(1, config.max_retries)
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        timeout = budget.timeout_for(timeout_seconds)
        try:
            return call_with_timeout(lambda: operation(timeout), timeout)
        except Exception as exc:
            last_error = exc
            if not is_transient_error(exc) or attempt == attempts:
                logger.warning(
                    "%s failed after %s attempt(s): %s",
                    operation_name,
                    attempt,
                    type(exc).__name__,
                )
                raise
            backoff_cap = min(
                config.retry_max_delay_seconds,
                config.retry_base_delay_seconds * (2 ** (attempt - 1)),
            )
            delay = backoff_cap * (0.5 + random_value())
            remaining = budget.remaining()
            if delay >= remaining:
                raise TimeoutError("Request budget exhausted during retry backoff") from exc
            logger.warning(
                "%s transient failure (%s); retrying attempt %s/%s",
                operation_name,
                type(exc).__name__,
                attempt + 1,
                attempts,
            )
            sleep(delay)
    assert last_error is not None
    raise last_error
