"""Multiple-choice benchmark (evaluation suite spec section 8.1). Genuinely
different execution from the exact-match family: it renders ``example.choices``
into labeled options and instructs the model to answer with a letter.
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
    ChatMessage,
    Example,
    GenerationResponse,
    GenerationSection,
    MetricRecord,
)


class MultipleChoiceBenchmark:
    def __init__(self, benchmark_id: str = "custom-multiple-choice-v1") -> None:
        self.benchmark_id = benchmark_id

    def load_examples(self, config: BenchmarkSection) -> Iterable[Example]:
        path = Path(config.dataset_path)
        if not path.exists():
            raise ConfigError(f"benchmark dataset not found: {path}")
        examples = [Example.model_validate(r) for r in read_jsonl(path)]
        if config.max_samples is not None:
            examples = examples[: config.max_samples]
        return examples

    def build_request(self, example: Example, generation: GenerationSection) -> RenderedRequest:
        if not example.choices:
            raise ConfigError(f"multiple-choice example '{example.id}' has no choices")
        question = example.messages[-1].content if example.messages else (example.prompt or "")
        options = "\n".join(
            f"{chr(ord('A') + i)}) {choice}" for i, choice in enumerate(example.choices)
        )
        rendered = (
            f"{question}\n\n{options}\n\n"
            "Answer with the letter of the correct option only, as 'Final answer: <letter>'."
        )
        return RenderedRequest(messages=[ChatMessage(role="user", content=rendered)])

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
