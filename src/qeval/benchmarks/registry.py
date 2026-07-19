"""Benchmark registry.

Adding a new benchmark means registering it here, not modifying engine code
(spec section 2.4, 18: "add a benchmark without modifying engine code").
"""

from __future__ import annotations

from qeval.benchmarks.base import Benchmark
from qeval.benchmarks.exact_match import ExactMatchBenchmark
from qeval.benchmarks.multiple_choice import MultipleChoiceBenchmark

# Most of these share the exact-match benchmark's mechanics (single request,
# scored by whichever evaluators the experiment configures) — they differ
# only in dataset content and which evaluators make sense to run against it.
# See src/qeval/benchmarks/exact_match.py's docstring. Multiple-choice is the
# one family here with genuinely different request rendering (it labels
# options A/B/C/... before asking).
BENCHMARK_REGISTRY: dict[str, Benchmark] = {
    b.benchmark_id: b
    for b in (
        ExactMatchBenchmark("smoke-exact-match"),
        ExactMatchBenchmark("custom-structured-v1"),
        ExactMatchBenchmark("custom-context-retention-v1"),
        ExactMatchBenchmark("custom-long-generation-v1"),
        ExactMatchBenchmark("custom-instruction-cjk-v1"),
        ExactMatchBenchmark("custom-math-v1"),
        ExactMatchBenchmark("custom-code-v1"),
        MultipleChoiceBenchmark("custom-multiple-choice-v1"),
        # External benchmarks with a converter (src/qeval/external/converters):
        # runnable once `qeval benchmark prepare` has populated their prepared
        # dataset. Registered here so get_benchmark() resolves them; the
        # dataset itself is fetched deliberately, never implicitly.
        MultipleChoiceBenchmark("mmlu-pro"),
        MultipleChoiceBenchmark("gpqa-diamond"),
        ExactMatchBenchmark("aime-2025"),
        ExactMatchBenchmark("humaneval-plus"),
        ExactMatchBenchmark("mbpp-plus"),
        ExactMatchBenchmark("ifeval"),
        MultipleChoiceBenchmark("longbench-v2"),
        ExactMatchBenchmark("jsonschema-bench"),
        ExactMatchBenchmark("livecodebench"),
        # BFCL: function schemas embedded in the prompt (text mode), scored by
        # the tool_calls evaluator over expected["tool_calls_possible"].
        ExactMatchBenchmark("bfcl-v4"),
        # RULER: repository-owned synthetic generator (ruler_synthetic.py),
        # scored by the retrieval evaluator on planted needles. Rendered as a
        # single request like the exact-match family.
        ExactMatchBenchmark("ruler"),
    )
}


def get_benchmark(benchmark_id: str) -> Benchmark:
    try:
        return BENCHMARK_REGISTRY[benchmark_id]
    except KeyError as exc:
        raise KeyError(
            f"unknown benchmark id '{benchmark_id}'; registered benchmarks: "
            f"{sorted(BENCHMARK_REGISTRY)}"
        ) from exc
