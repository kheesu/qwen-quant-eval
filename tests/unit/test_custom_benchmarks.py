"""Each repository-owned benchmark family (structured output, long context,
long generation, CJK instruction-following) is registered and can load its
real fixture dataset and score a hand-constructed 'perfect' response
correctly — not just resolve a config file (spec section 36: "an evaluation
counts as implemented only when its adapter... and validation path all
work")."""

from pathlib import Path

from qeval.benchmarks.registry import get_benchmark
from qeval.schemas import BenchmarkSection, GenerationResponse, GenerationSection

REPO_ROOT = Path(__file__).resolve().parents[2]


def _perfect_response(text: str) -> GenerationResponse:
    return GenerationResponse(
        request_id="r1",
        text=text,
        started_at="2026-01-01T00:00:00.000Z",
        completed_at="2026-01-01T00:00:00.100Z",
        latency_seconds=0.1,
    )


def test_custom_structured_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-structured-v1")
    config = BenchmarkSection(
        id="custom-structured-v1",
        dataset_path="datasets/fixtures/custom_structured_tasks.jsonl",
        max_samples=1,
    )
    example = next(iter(benchmark.load_examples(config)))
    response = _perfect_response('{"name": "Alice", "age": 30}')
    records = benchmark.evaluate("run-1", example, response, ["json_schema_validity"])
    assert records[0].value == 1.0


def test_custom_context_retention_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-context-retention-v1")
    config = BenchmarkSection(
        id="custom-context-retention-v1",
        dataset_path="datasets/fixtures/custom_context_retention.jsonl",
        max_samples=1,
    )
    example = next(iter(benchmark.load_examples(config)))
    passkey = example.expected["answer"]
    response = _perfect_response(f"The passkey is {passkey}")
    records = benchmark.evaluate("run-1", example, response, ["retrieval"])
    assert records[0].value == 1.0


def test_custom_long_generation_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-long-generation-v1")
    config = BenchmarkSection(
        id="custom-long-generation-v1",
        dataset_path="datasets/fixtures/custom_long_generation.jsonl",
        max_samples=1,
    )
    example = next(iter(benchmark.load_examples(config)))
    response = _perfect_response(example.expected["answer"])
    records = benchmark.evaluate("run-1", example, response, ["prefix_checkpoint"])
    assert records[0].value == 1.0


def test_custom_instruction_cjk_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-instruction-cjk-v1")
    config = BenchmarkSection(
        id="custom-instruction-cjk-v1",
        dataset_path="datasets/fixtures/custom_instruction_cjk.jsonl",
        max_samples=1,
    )
    example = next(iter(benchmark.load_examples(config)))
    response = _perfect_response("你好，我是一个人工智能助手。")
    records = benchmark.evaluate("run-1", example, response, ["constraints"])
    assert records[0].value == 1.0


def test_custom_long_generation_partial_credit_for_wrong_response() -> None:
    benchmark = get_benchmark("custom-long-generation-v1")
    config = BenchmarkSection(
        id="custom-long-generation-v1",
        dataset_path="datasets/fixtures/custom_long_generation.jsonl",
        max_samples=1,
    )
    example = next(iter(benchmark.load_examples(config)))
    records = benchmark.evaluate(
        "run-1", example, _perfect_response("nonsense"), ["prefix_checkpoint"]
    )
    assert records[0].value == 0.0


def test_custom_multiple_choice_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-multiple-choice-v1")
    config = BenchmarkSection(
        id="custom-multiple-choice-v1",
        dataset_path="datasets/fixtures/custom_multiple_choice.jsonl",
        max_samples=1,
    )
    example = next(iter(benchmark.load_examples(config)))
    generation = GenerationSection(seed=0, max_output_tokens=32, context_length=1024)
    rendered = benchmark.build_request(example, generation)
    assert "A)" in rendered.messages[0].content
    expected_letter = chr(ord("A") + example.expected["choice_index"])
    response = _perfect_response(f"Final answer: {expected_letter}")
    records = benchmark.evaluate("run-1", example, response, ["multiple_choice"])
    assert records[0].value == 1.0


def test_custom_math_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-math-v1")
    config = BenchmarkSection(
        id="custom-math-v1", dataset_path="datasets/fixtures/custom_math.jsonl", max_samples=1
    )
    example = next(iter(benchmark.load_examples(config)))
    response = _perfect_response(f"Final answer: {example.expected['numeric_answer']}")
    records = benchmark.evaluate("run-1", example, response, ["math_answer"])
    assert records[0].value == 1.0


def test_custom_code_benchmark_end_to_end() -> None:
    benchmark = get_benchmark("custom-code-v1")
    config = BenchmarkSection(
        id="custom-code-v1", dataset_path="datasets/fixtures/custom_code.jsonl", max_samples=1
    )
    example = next(iter(benchmark.load_examples(config)))
    response = _perfect_response("def add(a, b):\n    return a + b")
    records = benchmark.evaluate("run-1", example, response, ["code_execution"])
    assert records[0].value == 1.0
