from pathlib import Path

import pytest

from qeval.benchmarks.exact_match import ExactMatchBenchmark
from qeval.benchmarks.registry import get_benchmark
from qeval.errors import ConfigError
from qeval.schemas import BenchmarkSection, GenerationResponse, GenerationSection

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_DATASET = REPO_ROOT / "datasets" / "fixtures" / "smoke.jsonl"


def test_registry_finds_smoke_benchmark() -> None:
    benchmark = get_benchmark("smoke-exact-match")
    assert benchmark.benchmark_id == "smoke-exact-match"


def test_registry_rejects_unknown_id() -> None:
    with pytest.raises(KeyError):
        get_benchmark("does-not-exist")


def test_load_examples_respects_max_samples() -> None:
    benchmark = ExactMatchBenchmark()
    config = BenchmarkSection(
        id="smoke-exact-match", dataset_path=str(SMOKE_DATASET), max_samples=3
    )
    examples = list(benchmark.load_examples(config))
    assert len(examples) == 3


def test_load_examples_missing_dataset_raises() -> None:
    benchmark = ExactMatchBenchmark()
    config = BenchmarkSection(id="smoke-exact-match", dataset_path="does/not/exist.jsonl")
    with pytest.raises(ConfigError):
        list(benchmark.load_examples(config))


def test_build_request_uses_messages() -> None:
    benchmark = ExactMatchBenchmark()
    config = BenchmarkSection(id="smoke-exact-match", dataset_path=str(SMOKE_DATASET))
    example = next(iter(benchmark.load_examples(config)))
    generation = GenerationSection(seed=1, max_output_tokens=10, context_length=100)
    rendered = benchmark.build_request(example, generation)
    assert rendered.messages is not None
    assert rendered.prompt is None


def test_evaluate_produces_one_record_per_evaluator() -> None:
    benchmark = ExactMatchBenchmark()
    config = BenchmarkSection(
        id="smoke-exact-match", dataset_path=str(SMOKE_DATASET), max_samples=1
    )
    example = next(iter(benchmark.load_examples(config)))
    response = GenerationResponse(
        request_id="r1",
        text=str(example.expected.get("answer", "")),
        started_at="2026-01-01T00:00:00.000Z",
        completed_at="2026-01-01T00:00:00.100Z",
        latency_seconds=0.1,
    )
    records = benchmark.evaluate("run-1", example, response, ["exact_match", "latency"])
    assert len(records) == 2
    assert all(r.run_id == "run-1" for r in records)
    assert all(r.example_id == example.id for r in records)
