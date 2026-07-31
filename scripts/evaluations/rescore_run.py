#!/usr/bin/env python3
"""Re-score a completed run with a different evaluator, from its SAVED responses.

No inference: this replays ``responses.jsonl`` through an evaluator, so a scoring
bug can be fixed after the fact without spending GPU hours again. (Used to
recover MBPP+/IFEval after the suite runner was found to be applying the base
experiment's evaluator to every benchmark, and again for HumanEval+ after the
code sandbox's memory limit was raised.)

    uv run python scripts/evaluations/rescore_run.py <run_dir> <evaluator_id>

Prints the mean of the evaluator's primary metric. It does NOT rewrite
metrics.jsonl — raw run records are append-only and never edited in place.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from qeval.benchmarks.registry import get_benchmark
from qeval.config import load_yaml
from qeval.evaluators import get_evaluator
from qeval.schemas import BenchmarkSection, GenerationResponse


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    run_dir = Path(sys.argv[1])
    evaluator_id = sys.argv[2]

    config = load_yaml(run_dir / "resolved_config.yaml")
    section = BenchmarkSection.model_validate(config["benchmark"])
    examples = {e.id: e for e in get_benchmark(section.id).load_examples(section)}

    request_to_example: dict[str, str] = {}
    with (run_dir / "requests.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            request_to_example[record["request_id"]] = record["example_id"]

    evaluator = get_evaluator(evaluator_id)
    values: list[float] = []
    metric = "?"
    with (run_dir / "responses.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            response = GenerationResponse.model_validate_json(line)
            example = examples.get(request_to_example.get(response.request_id, ""))
            if example is None:
                continue
            outputs = evaluator.evaluate(example, response)
            if outputs:
                metric = outputs[0].metric
            primary = next((o for o in outputs if o.value is not None), None)
            if primary is not None:
                values.append(primary.value)

    mean = round(statistics.mean(values), 3) if values else None
    print(f"{section.id}: {evaluator_id} -> {metric} = {mean} (n={len(values)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
