"""Pre-flight validation: everything that must fail before model inference
begins (spec sections 1, 27, "unsupported combinations fail before model
inference begins").
"""

from __future__ import annotations

import os
from typing import Any

from qeval.engines.capabilities import EngineCapabilities
from qeval.suites.planner import ExecutionPlan


def validate_credentials(plan: ExecutionPlan) -> list[str]:
    """Every required_credentials entry is an environment variable name that
    must be set — never a value read from a config file (spec 2.6)."""
    violations = []
    for p in plan.planned_benchmarks:
        for env_var in p.required_credentials:
            if not os.environ.get(env_var):
                violations.append(
                    f"{p.benchmark_id}: required credential environment variable "
                    f"'{env_var}' is not set"
                )
    return violations


def validate_capabilities(plan: ExecutionPlan) -> list[str]:
    violations = []
    for p in plan.planned_benchmarks:
        if p.required_capabilities:
            violations.append(
                f"{p.benchmark_id}: engine is missing required capabilities "
                f"{p.required_capabilities}"
            )
    return violations


def validate_sandboxes(plan: ExecutionPlan, available_sandboxes: list[str]) -> list[str]:
    violations = []
    for p in plan.planned_benchmarks:
        missing = [s for s in p.required_sandboxes if s not in available_sandboxes]
        if missing:
            violations.append(f"{p.benchmark_id}: required sandbox(es) unavailable: {missing}")
    return violations


def validate_kv_cache_confirmed(
    requested_kv_format: str | None, engine_inspection_extra: dict[str, Any]
) -> list[str]:
    """The engine must be able to confirm it's actually running the requested
    KV-cache format (via engine.inspect().extra) — never assume it silently
    accepted a launch flag (spec section 16)."""
    if requested_kv_format is None:
        return []
    confirmed = engine_inspection_extra.get("kv_cache_format")
    if confirmed is None:
        return [
            f"requested kv_format='{requested_kv_format}' but the engine did not report "
            "a confirmed kv_cache_format in inspect().extra"
        ]
    if confirmed != requested_kv_format:
        return [f"requested kv_format='{requested_kv_format}' but engine confirmed '{confirmed}'"]
    return []


def validate_mtp_confirmed(
    requested_depth: int, engine_capabilities: EngineCapabilities
) -> list[str]:
    if requested_depth > 0 and not engine_capabilities.mtp:
        return [f"requested mtp depth={requested_depth} but engine does not declare mtp support"]
    return []


def validate_all(
    plan: ExecutionPlan,
    available_sandboxes: list[str] | None = None,
) -> list[str]:
    violations = []
    violations += validate_capabilities(plan)
    violations += validate_credentials(plan)
    violations += validate_sandboxes(plan, available_sandboxes or [])
    return violations
