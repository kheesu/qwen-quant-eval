"""Sweep-matrix expansion and condition/pairing identifiers.

Section 22 is explicit: "Do not create a complete Cartesian product
automatically." Each sweep config lists its own small, explicit set of
dimensions (e.g. ``kv_cache_core.yaml`` varies weight-quant x kv-cache only);
``expand_matrix`` computes the product *within* one such config, never across
configs, and never by discovering dimensions that weren't explicitly listed.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError

from qeval.errors import ConfigError
from qeval.hashing import sha256_config
from qeval.schemas import Strict

MAX_SWEEP_CONDITIONS = 10_000  # backstop against a config-authoring mistake, not a design limit


class HostMatcher(Strict):
    system: str  # platform.system(), e.g. "Linux" / "Darwin"
    machine: str  # platform.machine(), e.g. "aarch64" / "arm64"


class DimensionBinding(Strict):
    """How a sweep dimension maps onto experiment-config overrides. This is the
    per-dimension convention that makes `sweep run` possible: every override it
    produces is a plain `section.field=value` string, so a swept cell is
    byte-identical to what a human could run by hand with `--set`."""

    kind: Literal["overrides", "override_map", "engine_include", "assert_host", "reject"]
    # Canonical CONDITION_DIMENSIONS name if the sweep key differs (e.g. sweep
    # key "kv_cache" -> condition dimension "kv_format"). Defaults to the key.
    condition_dimension: str | None = None
    overrides: list[str] = Field(default_factory=list)  # kind=overrides: "{value}" templates
    values: dict[str, list[str]] = Field(default_factory=dict)  # kind=override_map
    engine_configs: dict[str, str] = Field(default_factory=dict)  # kind=engine_include
    hosts: dict[str, HostMatcher] = Field(default_factory=dict)  # kind=assert_host
    reason: str = ""  # kind=reject


class SweepConfig(Strict):
    schema_version: Literal[1, 2] = 1
    id: str
    description: str = ""
    dimensions: dict[str, list[Any]]
    fixed: dict[str, Any] = Field(default_factory=dict)
    benchmarks: list[str] = Field(default_factory=list)
    # schema_version 2: a runnable sweep declares a base experiment and a
    # binding for every dimension so `sweep run` can translate it. Version-1
    # sweeps (plan-only) leave these empty and still load.
    base_experiment: str | None = None
    dimension_bindings: dict[str, DimensionBinding] = Field(default_factory=dict)


def load_sweep_config(path: Path) -> SweepConfig:
    if not path.exists():
        raise ConfigError(f"sweep config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    try:
        return SweepConfig.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(f"sweep config validation failed for {path}:\n{exc}") from exc


def expand_matrix(dimensions: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of the explicitly-listed dimensions only."""
    if not dimensions:
        return [{}]
    keys = list(dimensions.keys())
    value_lists = [dimensions[k] for k in keys]
    combos = list(itertools.product(*value_lists))
    if len(combos) > MAX_SWEEP_CONDITIONS:
        raise ConfigError(
            f"sweep expands to {len(combos)} conditions, over the {MAX_SWEEP_CONDITIONS} backstop "
            "— this is almost certainly a config-authoring mistake, not an intentional sweep"
        )
    return [dict(zip(keys, combo, strict=True)) for combo in combos]


def expand_sweep(sweep: SweepConfig) -> list[dict[str, Any]]:
    conditions = expand_matrix(sweep.dimensions)
    return [{**sweep.fixed, **condition} for condition in conditions]


# --------------------------------------------------------------------------- #
# Condition / pairing identifiers (evaluation suite spec section 24)
# --------------------------------------------------------------------------- #

CONDITION_DIMENSIONS = (
    "model_revision",
    "weight_quant",
    "engine",
    "hardware",
    "kv_format",
    "mtp_depth",
    "benchmark",
    "prompt_mode",
    "sampling_seed",
    "harness",
    "harness_profile",
    "context_length",
    "output_length_target",
    # Both of these were missing, and their absence had already caused one
    # contamination: the 2026-08-11 BFCL timing probe ran on a different subset
    # with no thinking budget, yet shared a condition_id with the ladder cells,
    # so pooling by condition mixed them and dragged that rung down several
    # points. A thinking budget changes what the model emits and a subset
    # changes which items it is asked about — neither is incidental tuning.
    "reasoning_budget",
    "subset",
    # The decoding setup. Temperature/top-p/top-k change what the model emits
    # at least as much as a thinking budget does (greedy decoding alone moved
    # MBPP+ by 23 points, journal 08-03), yet until 2026-10-08 a greedy run and
    # a preset run of the same benchmark shared a condition_id. See
    # sampler_label for the canonical value.
    "sampler",
)

PAIRING_DIMENSIONS = (
    "benchmark",
    "example_id",
    "repetition",
    "prompt_version",
    "sampling_seed",
)


def sampler_label(generation: Mapping[str, Any]) -> str:
    """Canonical label of a resolved ``generation`` section's decoding setup,
    e.g. ``t0.6-p0.95-k20-m0-pp0-rp1`` for the Qwen coding preset.

    Temperature 0 is ``greedy`` regardless of the other knobs: at temperature 0
    llama.cpp (and vLLM) take the argmax, so top-k/min-p/penalties cannot
    change the output and must not split one condition into several. Unset
    knobs (``None`` = engine default) are omitted from the label, which keeps
    runs that never set them distinct from runs that pinned them — an engine
    default is a hidden input, not the same thing as an explicit value.
    """
    temperature = generation.get("temperature")
    if temperature is not None and float(temperature) == 0.0:
        return "greedy"
    parts = [f"t{temperature:g}" if temperature is not None else "t?"]
    for prefix, key in (
        ("p", "top_p"),
        ("k", "top_k"),
        ("m", "min_p"),
        ("pp", "presence_penalty"),
        ("fp", "frequency_penalty"),
        ("rp", "repetition_penalty"),
    ):
        value = generation.get(key)
        if value is not None:
            parts.append(f"{prefix}{value:g}")
    return "-".join(parts)


def condition_id(condition: dict[str, Any]) -> str:
    """Identity of one experimental cell — everything that could plausibly
    change the model's behavior. Unknown keys are rejected so a typo'd
    dimension name doesn't silently fall out of the identity."""
    unknown = set(condition) - set(CONDITION_DIMENSIONS)
    if unknown:
        raise ConfigError(f"unknown condition dimension(s): {sorted(unknown)}")
    canonical = {dim: condition.get(dim) for dim in CONDITION_DIMENSIONS}
    return sha256_config(canonical)


def pairing_id(pairing: dict[str, Any]) -> str:
    """Identity used to match the *same underlying question* across
    conditions (e.g. BF16 vs Q4) — deliberately excludes quant/engine/hardware
    so those can vary while still pairing to the same example."""
    unknown = set(pairing) - set(PAIRING_DIMENSIONS)
    if unknown:
        raise ConfigError(f"unknown pairing dimension(s): {sorted(unknown)}")
    canonical = {dim: pairing.get(dim) for dim in PAIRING_DIMENSIONS}
    return sha256_config(canonical)
