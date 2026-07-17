"""Agent budgets: normalized (same external limits across harnesses) and
native (harness-recommended, fully recorded) — spec section 19.
"""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, ConfigDict


class AgentBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["normalized", "native"] = "normalized"
    wall_time_seconds: float = 1800.0
    max_model_calls: int = 100
    max_generated_tokens: int = 100_000
    max_tool_calls: int = 200
    max_subagents: int = 0
    network_access: bool = False


class BudgetExceeded(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class BudgetMonitor:
    """Tracks consumption against an :class:`AgentBudget`.

    Two distinct operations, deliberately kept separate:

    - ``ensure_can_start_*()``: a pre-flight gate, called *before* doing more
      work. Raises :class:`BudgetExceeded` if the budget is already used up —
      it never retroactively invalidates work already done.
    - ``record_*()``: pure bookkeeping after work completes. Never raises, so
      a call that lands exactly on the budget (e.g. the model's final answer
      arriving on the last allowed call) is still recorded as a success.
    """

    def __init__(self, budget: AgentBudget, now: float | None = None) -> None:
        self.budget = budget
        self._start = now if now is not None else time.monotonic()
        self.model_calls = 0
        self.tool_calls = 0
        self.generated_tokens = 0

    def elapsed_seconds(self, now: float | None = None) -> float:
        current = now if now is not None else time.monotonic()
        return current - self._start

    def _ensure_time_remains(self) -> None:
        if self.elapsed_seconds() > self.budget.wall_time_seconds:
            raise BudgetExceeded(f"wall_time_seconds exceeded ({self.budget.wall_time_seconds}s)")

    def ensure_can_start_model_call(self) -> None:
        self._ensure_time_remains()
        if self.model_calls >= self.budget.max_model_calls:
            raise BudgetExceeded(f"max_model_calls exceeded ({self.budget.max_model_calls})")
        if self.generated_tokens >= self.budget.max_generated_tokens:
            raise BudgetExceeded(
                f"max_generated_tokens exceeded ({self.budget.max_generated_tokens})"
            )

    def ensure_can_start_tool_call(self) -> None:
        self._ensure_time_remains()
        if self.tool_calls >= self.budget.max_tool_calls:
            raise BudgetExceeded(f"max_tool_calls exceeded ({self.budget.max_tool_calls})")

    def record_model_call(self, generated_tokens: int) -> None:
        self.model_calls += 1
        self.generated_tokens += generated_tokens

    def record_tool_call(self) -> None:
        self.tool_calls += 1
