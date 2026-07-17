"""Sweep orchestration: translate a bindings-bearing SweepConfig into an
explicit, resolvable plan of per-condition experiment overrides.

Pure functions + models only — the loop that actually calls execute_resolved_run
lives in the CLI (mirroring how `suite run` avoids a cli<->suites import cycle).
Every override produced is a plain `section.field=value` string fed through
config.apply_overrides, so a swept cell is identical to a hand-driven run.
"""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from qeval.errors import ConfigError
from qeval.hashing import sha256_config
from qeval.suites.matrix import (
    CONDITION_DIMENSIONS,
    DimensionBinding,
    SweepConfig,
    condition_id,
    expand_sweep,
)


class SweepConditionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    condition_id: str
    condition: dict[str, Any]
    benchmark_id: str | None
    overrides: list[str]
    host_ok: bool


class SweepRunPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    sweep_id: str
    base_experiment: str
    plan_hash: str
    conditions: list[SweepConditionPlan]


def _scalar(value: Any) -> str:
    """Render a value for a `--set` override string. JSON is a valid YAML subset
    (which config.apply_overrides parses with yaml.safe_load), and unlike
    yaml.safe_dump it never appends a document-end marker to a bare scalar."""
    return json.dumps(value)


def validate_bindings(sweep: SweepConfig) -> list[str]:
    """Return human-readable reasons the sweep cannot be run, empty if runnable.
    Fails closed: unbound dimensions, varying dimensions that don't map to a
    condition identity, incomplete value maps, and rejected varying dimensions."""
    violations: list[str] = []
    all_keys = set(sweep.dimensions) | set(sweep.fixed)
    for key in sorted(all_keys):
        if key not in sweep.dimension_bindings:
            violations.append(f"dimension '{key}' has no entry in dimension_bindings")
    varying = set(sweep.dimensions)
    for key, binding in sweep.dimension_bindings.items():
        dim = binding.condition_dimension or key
        is_varying = key in varying
        if is_varying and binding.kind == "reject":
            violations.append(
                f"dimension '{key}' is marked reject ({binding.reason or 'no reason given'}); "
                "run it via `qeval agent run`/by hand, not `sweep run`"
            )
        if is_varying and binding.kind != "reject" and dim not in CONDITION_DIMENSIONS:
            violations.append(
                f"varying dimension '{key}' maps to '{dim}', which is not a condition dimension "
                f"({', '.join(CONDITION_DIMENSIONS)}) — its cells would share a condition_id"
            )
        if binding.kind == "override_map":
            missing = [
                str(v) for v in sweep.dimensions.get(key, []) if str(v) not in binding.values
            ]
            if missing:
                violations.append(f"override_map for '{key}' missing values: {missing}")
        if binding.kind == "engine_include":
            missing = [
                str(v)
                for v in sweep.dimensions.get(key, [])
                if str(v) not in binding.engine_configs
            ]
            if missing:
                violations.append(f"engine_include for '{key}' missing values: {missing}")
        if binding.kind == "assert_host":
            missing = [str(v) for v in sweep.dimensions.get(key, []) if str(v) not in binding.hosts]
            if missing:
                violations.append(f"assert_host for '{key}' missing host matchers: {missing}")
    if not sweep.base_experiment:
        violations.append("sweep has no base_experiment (required for `sweep run`)")
    return violations


def check_host(binding: DimensionBinding, value: str) -> str | None:
    """None if the current host matches the expected matcher for ``value``, else
    a violation string. Never remote-executes — only asserts against this host."""
    matcher = binding.hosts.get(str(value))
    if matcher is None:
        return f"no host matcher for '{value}'"
    if platform.system() != matcher.system or platform.machine() != matcher.machine:
        return (
            f"host {platform.system()}/{platform.machine()} does not match required "
            f"{matcher.system}/{matcher.machine} for '{value}'"
        )
    return None


def _engine_include_overrides(config_path: Path) -> list[str]:
    from qeval.config import load_yaml
    from qeval.schemas import EngineSection

    doc = load_yaml(config_path)
    try:
        section = EngineSection.model_validate(doc)
    except Exception as exc:  # noqa: BLE001 - surfaced as ConfigError
        raise ConfigError(f"engine_include config invalid ({config_path}): {exc}") from exc
    return [f"engine.{field}={_scalar(value)}" for field, value in section.model_dump().items()]


def condition_overrides(sweep: SweepConfig, condition: dict[str, Any], base_dir: Path) -> list[str]:
    overrides: list[str] = []
    for key, value in condition.items():
        binding = sweep.dimension_bindings.get(key)
        if binding is None:
            raise ConfigError(f"no binding for dimension '{key}' (run validate_bindings first)")
        if binding.kind == "overrides":
            overrides.extend(tmpl.format(value=_scalar(value)) for tmpl in binding.overrides)
        elif binding.kind == "override_map":
            overrides.extend(binding.values[str(value)])
        elif binding.kind == "engine_include":
            overrides.extend(
                _engine_include_overrides(base_dir / binding.engine_configs[str(value)])
            )
        elif binding.kind == "assert_host":
            continue  # asserted at run time, not an override
        elif binding.kind == "reject":
            raise ConfigError(f"dimension '{key}' is reject-bound and cannot be run")
    return overrides


def canonical_condition(
    sweep: SweepConfig, condition: dict[str, Any], benchmark_id: str | None
) -> dict[str, Any]:
    """Map a raw condition to the CONDITION_DIMENSIONS subset used for its
    condition_id, honoring condition_dimension aliases."""
    result: dict[str, Any] = {}
    for key, value in condition.items():
        binding = sweep.dimension_bindings.get(key)
        dim = binding.condition_dimension if binding and binding.condition_dimension else key
        if dim in CONDITION_DIMENSIONS:
            result[dim] = value
    if benchmark_id is not None:
        result["benchmark"] = benchmark_id
    return result


def _host_ok(sweep: SweepConfig, condition: dict[str, Any]) -> bool:
    for key, value in condition.items():
        binding = sweep.dimension_bindings.get(key)
        if (
            binding
            and binding.kind == "assert_host"
            and check_host(binding, str(value)) is not None
        ):
            return False
    return True


def build_sweep_run_plan(sweep: SweepConfig, base_dir: Path) -> SweepRunPlan:
    violations = validate_bindings(sweep)
    if violations:
        raise ConfigError("sweep is not runnable:\n  " + "\n  ".join(violations))
    assert sweep.base_experiment is not None  # guaranteed by validate_bindings

    benchmark_ids: list[str | None] = _resolve_benchmark_ids(sweep, base_dir)
    conditions = expand_sweep(sweep)
    plans: list[SweepConditionPlan] = []
    for cond in conditions:
        base_overrides = condition_overrides(sweep, cond, base_dir)
        for bench_id, bench_overrides in benchmark_ids_with_overrides(
            benchmark_ids, sweep, base_dir
        ):
            overrides = base_overrides + bench_overrides
            canonical = canonical_condition(sweep, cond, bench_id)
            plans.append(
                SweepConditionPlan(
                    condition_id=condition_id(canonical),
                    condition=canonical,
                    benchmark_id=bench_id,
                    overrides=overrides,
                    host_ok=_host_ok(sweep, cond),
                )
            )
    plan_hash = sha256_config({"sweep_id": sweep.id, "conditions": [p.model_dump() for p in plans]})
    return SweepRunPlan(
        sweep_id=sweep.id,
        base_experiment=sweep.base_experiment,
        plan_hash=plan_hash,
        conditions=plans,
    )


def _resolve_benchmark_ids(sweep: SweepConfig, base_dir: Path) -> list[str | None]:
    """Benchmark axis: empty -> [None] (use the base experiment's benchmark);
    otherwise each entry must be a BenchmarkDefinition config."""
    if not sweep.benchmarks:
        return [None]
    from qeval.suites.config import load_benchmark_definition

    ids: list[str | None] = []
    for entry in sweep.benchmarks:
        path = base_dir / entry
        try:
            definition = load_benchmark_definition(path)
        except ConfigError as exc:
            raise ConfigError(
                f"sweep benchmark '{entry}' is not a runnable BenchmarkDefinition "
                f"(suites/harness/agent entries are not supported by `sweep run`): {exc}"
            ) from exc
        ids.append(definition.id)
    return ids


def benchmark_ids_with_overrides(
    benchmark_ids: list[str | None], sweep: SweepConfig, base_dir: Path
) -> list[tuple[str | None, list[str]]]:
    """Pair each benchmark id with the overrides that select it in the base
    experiment (id + dataset_path). None -> no override (use base benchmark)."""
    if benchmark_ids == [None]:
        return [(None, [])]
    from qeval.suites.config import load_benchmark_definition

    out: list[tuple[str | None, list[str]]] = []
    for entry, bench_id in zip(sweep.benchmarks, benchmark_ids, strict=True):
        definition = load_benchmark_definition(base_dir / entry)
        out.append(
            (
                bench_id,
                [
                    f"benchmark.id={definition.id}",
                    f"benchmark.dataset_path={definition.dataset_path}",
                ],
            )
        )
    return out
