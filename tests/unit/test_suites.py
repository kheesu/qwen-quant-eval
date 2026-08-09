from pathlib import Path

import pytest

from qeval.config import resolve_experiment_config
from qeval.errors import ConfigError
from qeval.suites.config import load_benchmark_definition, load_suite_benchmarks, load_suite_config
from qeval.suites.matrix import condition_id, expand_matrix, expand_sweep, load_sweep_config
from qeval.suites.planner import plan_suite, plan_violations
from qeval.suites.validation import validate_credentials

REPO_ROOT = Path(__file__).resolve().parents[2]
SUITE_CONFIG = REPO_ROOT / "configs" / "benchmark_suites" / "example_suite.yaml"
SMOKE_EXPERIMENT = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"


@pytest.fixture(autouse=True)
def _chdir_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)


def test_load_benchmark_definition() -> None:
    definition = load_benchmark_definition(Path("configs/benchmarks/example_custom.yaml"))
    assert definition.id == "smoke-exact-match"
    assert "smoke" in definition.subsets


def test_load_suite_config_and_resolve_benchmarks() -> None:
    suite = load_suite_config(SUITE_CONFIG)
    resolved = load_suite_benchmarks(suite, REPO_ROOT)
    assert len(resolved) == 1
    definition, subset = resolved[0]
    assert definition.id == "smoke-exact-match"
    assert subset == "smoke"


def test_suite_references_unknown_subset_raises(tmp_path: Path) -> None:
    suite_path = tmp_path / "bad_suite.yaml"
    suite_path.write_text(
        """
schema_version: 1
suite:
  id: bad-suite
benchmarks:
  - config: configs/benchmarks/example_custom.yaml
    subset: does-not-exist
"""
    )
    suite = load_suite_config(suite_path)
    with pytest.raises(ConfigError, match="does-not-exist"):
        load_suite_benchmarks(suite, REPO_ROOT)


_BENCHMARK_STUB = """
schema_version: 1
id: smoke-exact-match
family: custom_generation
revision: v1
dataset_path: datasets/fixtures/smoke.jsonl
evaluator: exact_match
generation_overrides: {overrides}
"""


def test_generation_overrides_reject_unknown_field(tmp_path: Path) -> None:
    # A misspelled override is silently dropped rather than applied, so the run
    # looks like it honoured a setting it never received.
    path = tmp_path / "typo.yaml"
    path.write_text(_BENCHMARK_STUB.format(overrides="{max_output_token: 4096}"))
    with pytest.raises(ConfigError, match="max_output_token"):
        load_benchmark_definition(path)


def test_generation_overrides_accept_known_field(tmp_path: Path) -> None:
    path = tmp_path / "ok.yaml"
    path.write_text(_BENCHMARK_STUB.format(overrides="{reasoning_budget_tokens: 49152}"))
    definition = load_benchmark_definition(path)
    assert definition.generation_overrides == {"reasoning_budget_tokens": 49152}


def test_generation_overrides_wrong_type_is_rejected_at_merge(tmp_path: Path) -> None:
    # model_copy(update=...) does not validate; the merge site must.
    from pydantic import ValidationError as PydanticValidationError

    from qeval.cli import _build_per_benchmark_experiment

    path = tmp_path / "badtype.yaml"
    path.write_text(_BENCHMARK_STUB.format(overrides="{reasoning_budget_tokens: not-a-number}"))
    definition = load_benchmark_definition(path)
    experiment = resolve_experiment_config(SMOKE_EXPERIMENT)
    with pytest.raises(PydanticValidationError, match="reasoning_budget_tokens"):
        _build_per_benchmark_experiment(experiment, definition, "full")


def test_generation_overrides_reach_the_generation_section(tmp_path: Path) -> None:
    from qeval.cli import _build_per_benchmark_experiment

    path = tmp_path / "budget.yaml"
    path.write_text(_BENCHMARK_STUB.format(overrides="{reasoning_budget_tokens: 49152}"))
    definition = load_benchmark_definition(path)
    experiment = resolve_experiment_config(SMOKE_EXPERIMENT)
    merged = _build_per_benchmark_experiment(experiment, definition, "full")
    assert merged.generation.reasoning_budget_tokens == 49152
    # Untouched fields survive the merge.
    assert merged.generation.max_output_tokens == experiment.generation.max_output_tokens


def test_plan_suite_counts_examples_and_estimates_tokens() -> None:
    suite = load_suite_config(SUITE_CONFIG)
    experiment = resolve_experiment_config(SMOKE_EXPERIMENT)
    plan = plan_suite(
        suite, experiment, engine_capabilities=["chat_completion"], base_dir=REPO_ROOT
    )
    assert len(plan.planned_benchmarks) == 1
    planned = plan.planned_benchmarks[0]
    assert planned.example_count == 3  # subset max_samples
    assert planned.estimated_requests == 3
    assert planned.estimated_max_generated_tokens == 3 * experiment.generation.max_output_tokens
    assert planned.required_capabilities == []


def test_plan_suite_missing_dataset_raises(tmp_path: Path) -> None:
    (tmp_path / "configs" / "benchmarks").mkdir(parents=True)
    (tmp_path / "configs" / "benchmark_suites").mkdir(parents=True)
    (tmp_path / "configs" / "benchmarks" / "missing_dataset.yaml").write_text(
        """
schema_version: 1
id: missing-dataset-benchmark
family: custom_generation
revision: v1
dataset_path: datasets/does/not/exist.jsonl
evaluator: exact_match
subsets:
  full: {}
"""
    )
    suite_path = tmp_path / "configs" / "benchmark_suites" / "suite.yaml"
    suite_path.write_text(
        """
schema_version: 1
suite:
  id: missing-dataset-suite
benchmarks:
  - config: configs/benchmarks/missing_dataset.yaml
    subset: full
"""
    )
    suite = load_suite_config(suite_path)
    experiment = resolve_experiment_config(SMOKE_EXPERIMENT)
    with pytest.raises(FileNotFoundError):
        plan_suite(suite, experiment, engine_capabilities=[], base_dir=tmp_path)


def test_plan_suite_flags_missing_capability() -> None:
    suite = load_suite_config(SUITE_CONFIG)
    experiment = resolve_experiment_config(SMOKE_EXPERIMENT)
    plan = plan_suite(suite, experiment, engine_capabilities=[], base_dir=REPO_ROOT)
    plan = plan.model_copy(
        update={
            "planned_benchmarks": [
                p.model_copy(update={"required_capabilities": ["mtp"]})
                for p in plan.planned_benchmarks
            ]
        }
    )
    assert plan_violations(plan)


def test_plan_hash_is_deterministic() -> None:
    suite = load_suite_config(SUITE_CONFIG)
    experiment = resolve_experiment_config(SMOKE_EXPERIMENT)
    plan_a = plan_suite(suite, experiment, engine_capabilities=[], base_dir=REPO_ROOT)
    plan_b = plan_suite(suite, experiment, engine_capabilities=[], base_dir=REPO_ROOT)
    assert plan_a.plan_hash == plan_b.plan_hash


def test_expand_matrix_cartesian_product() -> None:
    result = expand_matrix({"a": [1, 2], "b": ["x", "y"]})
    assert len(result) == 4
    assert {"a": 1, "b": "x"} in result
    assert {"a": 2, "b": "y"} in result


def test_expand_matrix_empty_dimensions() -> None:
    assert expand_matrix({}) == [{}]


def test_expand_sweep_merges_fixed_fields(tmp_path: Path) -> None:
    sweep_path = tmp_path / "sweep.yaml"
    sweep_path.write_text(
        """
schema_version: 1
id: test-sweep
dimensions:
  weight_quant: [bf16, q4]
fixed:
  kv_cache: f16
"""
    )
    sweep = load_sweep_config(sweep_path)
    conditions = expand_sweep(sweep)
    assert len(conditions) == 2
    assert all(c["kv_cache"] == "f16" for c in conditions)


def test_condition_id_rejects_unknown_dimension() -> None:
    with pytest.raises(ConfigError):
        condition_id({"not_a_real_dimension": "x"})


def test_condition_id_deterministic_and_order_independent() -> None:
    a = condition_id({"weight_quant": "bf16", "engine": "mock"})
    b = condition_id({"engine": "mock", "weight_quant": "bf16"})
    assert a == b


def test_condition_id_changes_with_value() -> None:
    a = condition_id({"weight_quant": "bf16"})
    b = condition_id({"weight_quant": "q4"})
    assert a != b


def test_validate_credentials_flags_missing_env_var() -> None:
    from qeval.suites.planner import ExecutionPlan, PlannedBenchmark

    plan = ExecutionPlan(
        suite_id="s",
        experiment_name="e",
        planned_benchmarks=[
            PlannedBenchmark(
                benchmark_id="b",
                family="process",
                subset="full",
                example_count=1,
                repetitions=1,
                estimated_requests=1,
                estimated_max_generated_tokens=1,
                required_credentials=["QEVAL_DEFINITELY_UNSET_CREDENTIAL"],
                output_dir="runs/x",
            )
        ],
        total_estimated_requests=1,
        total_estimated_max_generated_tokens=1,
        plan_hash="abc",
    )
    violations = validate_credentials(plan)
    assert violations
    assert "QEVAL_DEFINITELY_UNSET_CREDENTIAL" in violations[0]
