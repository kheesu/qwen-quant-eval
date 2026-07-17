"""Smoke exact-match benchmark, generalized into a reusable single-shot
benchmark for any dataset scored purely by configured evaluators (spec
section 8.3 for the original smoke test; evaluation suite spec sections 9.3,
11.2, 12.3, 13.3 reuse the exact same request/evaluate mechanics for their
repository-owned datasets — they differ only in dataset content and which
evaluators run, not in execution logic).

Benchmark families that need genuinely different execution (multi-turn tool
loops, code sandboxes, multiple-choice option rendering) get their own class;
this one covers everything that's "render messages, get one response, score
with configured evaluators."
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from qeval.benchmarks.base import RenderedRequest
from qeval.errors import ConfigError
from qeval.evaluators import get_evaluator
from qeval.io import read_jsonl
from qeval.schemas import (
    BenchmarkSection,
    Example,
    GenerationResponse,
    GenerationSection,
    MetricRecord,
)


class ExactMatchBenchmark:
    def __init__(self, benchmark_id: str = "smoke-exact-match") -> None:
        self.benchmark_id = benchmark_id

    def load_examples(self, config: BenchmarkSection) -> Iterable[Example]:
        path = Path(config.dataset_path)
        if not path.exists():
            raise ConfigError(f"benchmark dataset not found: {path}")
        records = read_jsonl(path)
        examples = [Example.model_validate(r) for r in records]
        if config.max_samples is not None:
            examples = examples[: config.max_samples]
        return examples

    def build_request(self, example: Example, generation: GenerationSection) -> RenderedRequest:
        if example.messages is not None:
            return RenderedRequest(messages=example.messages)
        return RenderedRequest(prompt=example.prompt)

    def evaluate(
        self,
        run_id: str,
        example: Example,
        response: GenerationResponse,
        evaluator_ids: list[str],
    ) -> list[MetricRecord]:
        records = []
        for evaluator_id in evaluator_ids:
            evaluator = get_evaluator(evaluator_id)
            for output in evaluator.evaluate(example, response):
                records.append(
                    MetricRecord(
                        run_id=run_id,
                        request_id=response.request_id,
                        example_id=example.id,
                        metric=output.metric,
                        value=output.value,
                        unit=output.unit,
                        evaluator=f"{evaluator.evaluator_id}_v{evaluator.version}",
                        metadata=output.metadata,
                    )
                )
        return records
