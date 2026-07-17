"""Evaluator interface.

Each evaluator has a stable id and version so that a metric's provenance is
recoverable independent of the benchmark that invoked it (spec section 16).
Missing-value behavior must be explicit: an evaluator that cannot compute a
value returns ``value=None`` with a reason in ``metadata``, never a silent 0.
"""

from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field

from qeval.schemas import Example, GenerationResponse


class EvaluatorOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    value: float | None
    unit: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Evaluator(Protocol):
    evaluator_id: str
    version: str

    def evaluate(self, example: Example, response: GenerationResponse) -> list[EvaluatorOutput]: ...
