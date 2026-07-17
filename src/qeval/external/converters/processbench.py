"""ProcessBench converter (project map 9, judge calibration). Source:
Qwen/ProcessBench.

ProcessBench labels the first erroneous step of a reasoning trace. These
examples are the labeled data `qeval judge calibrate` compares a judge against
(spec 14.2): each carries the ground-truth trace validity and first-error step.
Not a generate-and-score benchmark, so it has no evaluator.
"""

from __future__ import annotations

from typing import Any

from qeval.external.converters.base import ConverterSpec

_JUDGE_INSTRUCTION = (
    "The following is a math problem and a step-by-step solution. Identify the "
    "index (1-based) of the first step that contains an error, or say the "
    "solution is fully correct."
)


def map_row(raw: dict[str, Any]) -> dict[str, Any] | None:
    steps = raw.get("steps")
    problem = raw.get("problem")
    if not steps or not problem:
        return None
    # ProcessBench label: -1 means no error (valid trace); otherwise the 1-based
    # index of the first erroneous step.
    try:
        label_int = int(raw["label"])
    except (KeyError, TypeError, ValueError):
        return None
    trace_valid = label_int == -1
    numbered = "\n".join(f"Step {i + 1}: {s}" for i, s in enumerate(steps))
    content = f"{_JUDGE_INSTRUCTION}\n\nProblem:\n{problem}\n\nSolution:\n{numbered}"
    return {
        "id": f"processbench-{raw.get('id', '?')}",
        "benchmark_id": "processbench",
        "messages": [{"role": "user", "content": content}],
        "expected": {
            "trace_valid": trace_valid,
            "first_error_step": None if trace_valid else label_int,
        },
        "metadata": {
            "generator": raw.get("generator", ""),
            "final_answer_correct": raw.get("final_answer_correct"),
            "num_steps": len(steps),
            "source": "Qwen/ProcessBench",
            "license": "Apache-2.0",
        },
    }


SPEC = ConverterSpec(
    benchmark_id="processbench",
    hf_repo="Qwen/ProcessBench",
    hf_config="default",
    hf_split="math",  # one of: gsm8k, math, olympiadbench, omnimath
    map_row=map_row,
    evaluator="",  # judge-calibration data, not a scored benchmark
    license="Apache-2.0",
    notes="Judge-calibration labels (first-error-step). Split 'math' by default.",
)
