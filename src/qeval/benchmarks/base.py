"""Common benchmark interface.

A benchmark loads examples, renders them into a request, and turns a response
into metric records. It never talks to an inference engine directly (spec
sections 2.4, 8.2) — generation is done by the run pipeline via an
:class:`~qeval.engines.base.EngineAdapter`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from qeval.schemas import (
    BenchmarkSection,
    ChatMessage,
    Example,
    GenerationResponse,
    GenerationSection,
    MetricRecord,
)


class RenderedRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    messages: list[ChatMessage] | None = None
    prompt: str | None = None


class Benchmark(Protocol):
    benchmark_id: str

    def load_examples(self, config: BenchmarkSection) -> Iterable[Example]: ...

    def build_request(self, example: Example, generation: GenerationSection) -> RenderedRequest: ...

    def evaluate(
        self,
        run_id: str,
        example: Example,
        response: GenerationResponse,
        evaluator_ids: list[str],
    ) -> list[MetricRecord]: ...
