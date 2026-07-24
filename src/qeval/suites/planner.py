"""Suite execution planning.

Produces an immutable plan *before* any inference happens — every request
count, token estimate, and required capability must be knowable up front
(evaluation suite spec section 7). Nothing here calls an engine.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field

from qeval.hashing import sha256_config
from qeval.io import read_jsonl
from qeval.schemas import GenerationSection, ResolvedExperimentConfig, Strict
from qeval.suites.config import BenchmarkDefinition, BenchmarkSuiteConfig, load_suite_benchmarks


class PlannedBenchmark(Strict):
    benchmark_id: str
    family: str
    subset: str
    example_count: int
    repetitions: int
    estimated_requests: int
    estimated_max_generated_tokens: int
    required_capabilities: list[str] = Field(default_factory=list)
    required_sandboxes: list[str] = Field(default_factory=list)
    required_credentials: list[str] = Field(default_factory=list)
    output_dir: str


class ExecutionPlan(Strict):
    schema_version: int = 1
    suite_id: str
    experiment_name: str
    planned_benchmarks: list[PlannedBenchmark]
    total_estimated_requests: int
    total_estimated_max_generated_tokens: int
    plan_hash: str


def _example_count(
    dataset_path: Path, subset_max_samples: int | None, subset_ids_file: Path | None = None
) -> int:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"prepared dataset not found: {dataset_path} — run `qeval benchmark prepare` first "
            "(dataset acquisition is never triggered implicitly)"
        )
    count = sum(1 for _ in read_jsonl(dataset_path))
    # A frozen id-list caps the count at its length (matches apply_subset).
    if subset_ids_file is not None:
        if not subset_ids_file.exists():
            raise FileNotFoundError(f"subset id-list not found: {subset_ids_file}")
        count = min(count, len(json.loads(subset_ids_file.read_text())))
    if subset_max_samples is not None:
        count = min(count, subset_max_samples)
    return count


def _max_output_tokens(definition: BenchmarkDefinition, generation: GenerationSection) -> int:
    override = definition.generation_overrides.get("max_output_tokens")
    return int(override) if override is not None else generation.max_output_tokens


def plan_suite(
    suite: BenchmarkSuiteConfig,
    experiment: ResolvedExperimentConfig,
    engine_capabilities: list[str],
    base_dir: Path | None = None,
    output_root: Path = Path("runs"),
) -> ExecutionPlan:
    base_dir = base_dir if base_dir is not None else Path.cwd()
    planned: list[PlannedBenchmark] = []
    for definition, subset_name in load_suite_benchmarks(suite, base_dir):
        subset = definition.subsets[subset_name]
        ids_path = (base_dir / subset.ids_file) if subset.ids_file else None
        example_count = _example_count(
            base_dir / definition.dataset_path, subset.max_samples, ids_path
        )
        repetitions = suite.execution.repetitions
        max_tokens = _max_output_tokens(definition, experiment.generation)
        missing_capabilities = [
            c for c in definition.required_capabilities if c not in engine_capabilities
        ]
        planned.append(
            PlannedBenchmark(
                benchmark_id=definition.id,
                family=definition.family,
                subset=subset_name,
                example_count=example_count,
                repetitions=repetitions,
                estimated_requests=example_count * repetitions,
                estimated_max_generated_tokens=example_count * repetitions * max_tokens,
                required_capabilities=missing_capabilities,
                required_sandboxes=definition.required_sandboxes,
                required_credentials=definition.required_credentials,
                output_dir=str(output_root / suite.suite.id / definition.id),
            )
        )
    total_requests = sum(p.estimated_requests for p in planned)
    total_tokens = sum(p.estimated_max_generated_tokens for p in planned)
    plan_body: dict[str, Any] = {
        "suite_id": suite.suite.id,
        "experiment_name": experiment.experiment.name,
        "planned_benchmarks": [p.model_dump() for p in planned],
    }
    return ExecutionPlan(
        suite_id=suite.suite.id,
        experiment_name=experiment.experiment.name,
        planned_benchmarks=planned,
        total_estimated_requests=total_requests,
        total_estimated_max_generated_tokens=total_tokens,
        plan_hash=sha256_config(plan_body),
    )


def plan_violations(plan: ExecutionPlan) -> list[str]:
    """Capabilities/sandboxes/credentials the plan can already tell are
    missing, without touching the engine. Callers should refuse to run when
    this is non-empty (spec: 'unsupported combinations fail before model
    inference begins')."""
    violations = []
    for p in plan.planned_benchmarks:
        if p.required_capabilities:
            violations.append(
                f"{p.benchmark_id}: engine is missing required capabilities "
                f"{p.required_capabilities}"
            )
    return violations
