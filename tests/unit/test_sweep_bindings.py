"""Unit tests for sweep dimension-binding validation and override generation."""

from __future__ import annotations

from pathlib import Path

from qeval.suites.matrix import DimensionBinding, SweepConfig
from qeval.suites.orchestrator import (
    build_sweep_run_plan,
    canonical_condition,
    condition_overrides,
    validate_bindings,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sweep(**kw) -> SweepConfig:  # noqa: ANN003
    base = {
        "schema_version": 2,
        "id": "t",
        "dimensions": {"sampling_seed": [1, 2]},
        "base_experiment": "configs/experiments/smoke.yaml",
        "dimension_bindings": {
            "sampling_seed": DimensionBinding(
                kind="overrides",
                condition_dimension="sampling_seed",
                overrides=["generation.seed={value}"],
            )
        },
    }
    base.update(kw)
    return SweepConfig.model_validate(base)


def test_valid_sweep_has_no_violations() -> None:
    assert validate_bindings(_sweep()) == []


def test_unbound_dimension_is_a_violation() -> None:
    sweep = _sweep(dimensions={"sampling_seed": [1], "context_length": [4096]})
    violations = validate_bindings(sweep)
    assert any("context_length" in v for v in violations)


def test_varying_dimension_must_map_to_condition() -> None:
    sweep = _sweep(
        dimensions={"concurrency": [1, 2]},
        dimension_bindings={
            "concurrency": DimensionBinding(
                kind="overrides", overrides=["generation.concurrency={value}"]
            )
        },
    )
    violations = validate_bindings(sweep)
    assert any("concurrency" in v and "condition" in v for v in violations)


def test_override_map_missing_value_is_a_violation() -> None:
    sweep = _sweep(
        dimensions={"weight_quant": ["bf16", "q4"]},
        dimension_bindings={
            "weight_quant": DimensionBinding(
                kind="override_map",
                condition_dimension="weight_quant",
                values={"bf16": ["model.quantization=bf16"]},  # q4 missing
            )
        },
    )
    assert any("q4" in v for v in validate_bindings(sweep))


def test_reject_binding_on_varying_dimension_refuses() -> None:
    sweep = _sweep(
        dimensions={"harness": ["mini-swe-agent"]},
        dimension_bindings={
            "harness": DimensionBinding(kind="reject", reason="use qeval agent run")
        },
    )
    assert any("reject" in v for v in validate_bindings(sweep))


def test_condition_dimension_alias_flows_into_condition_id() -> None:
    sweep = _sweep(
        dimensions={"kv_cache": ["f16_f16", "q8_0"]},
        dimension_bindings={
            "kv_cache": DimensionBinding(
                kind="overrides",
                condition_dimension="kv_format",
                overrides=["generation.kv_cache_precision={value}"],
            )
        },
    )
    assert validate_bindings(sweep) == []
    canonical = canonical_condition(sweep, {"kv_cache": "q8_0"}, benchmark_id=None)
    assert canonical == {"kv_format": "q8_0"}


def test_condition_overrides_template_substitution() -> None:
    sweep = _sweep()
    assert condition_overrides(sweep, {"sampling_seed": 3}, REPO_ROOT) == ["generation.seed=3"]


def test_build_plan_produces_distinct_condition_ids() -> None:
    plan = build_sweep_run_plan(_sweep(), base_dir=REPO_ROOT)
    ids = [c.condition_id for c in plan.conditions]
    assert len(ids) == 2
    assert len(set(ids)) == 2  # distinct


def test_v1_sweep_without_bindings_is_not_runnable() -> None:
    v1 = SweepConfig.model_validate(
        {"schema_version": 1, "id": "x", "dimensions": {"mtp_depth": [0, 1]}}
    )
    violations = validate_bindings(v1)
    assert violations  # unbound dims + no base_experiment
