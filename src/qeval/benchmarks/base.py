"""Common benchmark interface.

A benchmark loads examples, renders them into a request, and turns a response
into metric records. It never talks to an inference engine directly (spec
sections 2.4, 8.2) — generation is done by the run pipeline via an
:class:`~qeval.engines.base.EngineAdapter`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from qeval.errors import ConfigError
from qeval.schemas import (
    BenchmarkSection,
    ChatMessage,
    Example,
    GenerationResponse,
    GenerationSection,
    MetricRecord,
)


def apply_subset(examples: list[Example], config: BenchmarkSection) -> list[Example]:
    """Restrict a loaded example set to the configured subset. A frozen id-list
    (``subset_ids_file``) is applied first — deterministic and stratified — then
    ``max_samples`` truncates in file order. Fails closed if the id-list is
    missing (never silently runs the full set when a subset was requested)."""
    if config.subset_ids_file:
        path = Path(config.subset_ids_file)
        if not path.exists():
            raise ConfigError(f"subset id-list not found: {path}")
        wanted = set(json.loads(path.read_text()))
        examples = [e for e in examples if e.id in wanted]
    if config.max_samples is not None:
        examples = examples[: config.max_samples]
    return examples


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
