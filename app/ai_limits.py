"""Server-owned AI resource limits; never trust a client-supplied budget."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Iterator


class AIResourceLimitError(RuntimeError):
    """A request would exceed a configured AI resource budget."""


def threshold(name: str, default: int, *, minimum: int = 1, maximum: int = 1_000_000) -> int:
    raw = os.getenv(name, str(default))
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass
class AIRequestBudget:
    max_calls: int
    max_total_tokens: int
    max_output_tokens: int
    calls: int = 0
    observed_tokens: int = 0

    def before_call(self) -> None:
        if self.calls >= self.max_calls or self.observed_tokens >= self.max_total_tokens:
            raise AIResourceLimitError("The AI request budget was reached; narrow the request and try again")
        self.calls += 1

    def record(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        total = getattr(usage, "total_tokens", None)
        if isinstance(total, int) and total > 0:
            self.observed_tokens += total


_CURRENT_BUDGET: ContextVar[AIRequestBudget | None] = ContextVar("finagent_ai_budget", default=None)


def current_budget() -> AIRequestBudget | None:
    return _CURRENT_BUDGET.get()


@contextmanager
def request_budget(kind: str) -> Iterator[AIRequestBudget]:
    if kind not in {"chat", "report", "analysis"}:
        raise ValueError("Unsupported AI budget kind")
    prefix = f"FINAGENT_{kind.upper()}"
    budget = AIRequestBudget(
        max_calls=threshold(f"{prefix}_MAX_MODEL_CALLS", {"chat": 32, "report": 48,
                                                          "analysis": 60}[kind],
                            maximum=100),
        max_total_tokens=threshold(f"{prefix}_MAX_TOTAL_TOKENS", {"chat": 160_000,
                                                                   "report": 600_000,
                                                                   "analysis": 600_000}[kind],
                                   minimum=1000, maximum=2_000_000),
        max_output_tokens=threshold(f"{prefix}_MAX_OUTPUT_TOKENS", {"chat": 8_000,
                                                                     "report": 16_000,
                                                                     "analysis": 16_000}[kind],
                                    minimum=256, maximum=64_000),
    )
    token = _CURRENT_BUDGET.set(budget)
    try:
        yield budget
    finally:
        _CURRENT_BUDGET.reset(token)


class AIConcurrencyGate:
    """Nonblocking per-process gate for expensive synchronous chat requests."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._semaphore = threading.BoundedSemaphore(capacity)

    @contextmanager
    def enter(self) -> Iterator[None]:
        if not self._semaphore.acquire(blocking=False):
            raise AIResourceLimitError("AI Assistant is busy; retry in a moment")
        try:
            yield
        finally:
            self._semaphore.release()


def budgeted_parse(client: Any, **request: Any) -> Any:
    """Apply the active analysis budget to structured Responses API calls."""
    budget = current_budget()
    if budget is not None:
        budget.before_call()
        request["max_output_tokens"] = budget.max_output_tokens
    else:
        request["max_output_tokens"] = threshold("FINAGENT_ANALYSIS_MAX_OUTPUT_TOKENS", 16000,
                                                  minimum=256, maximum=64000)
    response = client.responses.parse(**request)
    if budget is not None:
        budget.record(response)
    return response
