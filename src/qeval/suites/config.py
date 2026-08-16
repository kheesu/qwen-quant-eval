"""Benchmark-definition and benchmark-suite configuration schemas and loading.

A "benchmark definition" (``configs/benchmarks/*.yaml``) describes one
benchmark: which family it belongs to, where its prepared dataset lives, which
evaluator scores it, and which named subsets it supports. A "suite"
(``configs/benchmark_suites/*.yaml``) combines benchmark definitions by
reference — it never duplicates benchmark content (evaluation suite spec
section 7).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, field_validator

from qeval.errors import ConfigError
from qeval.schemas import GenerationSection, Strict

BenchmarkFamily = Literal[
    "multiple_choice",
    "math",
    "code",
    "instruction_following",
    "tool_calling",
    "long_context",
    "structured_output",
    "process",
    "custom_generation",
]


class BenchmarkSubset(Strict):
    max_samples: int | None = None
    filter: dict[str, Any] = Field(default_factory=dict)
    # Path to a frozen JSON id-list (scripts/freeze_subset.py output). A
    # deterministic, stratified subset — preferred over max_samples, which just
    # takes the first N in file order.
    ids_file: str | None = None


class ExternalSourceRef(Strict):
    """Points at a manifests/benchmark_sources.yaml entry. None for
    repository-owned benchmarks with no external dependency."""

    manifest_id: str
    # Pins the repository named in the manifest — which for most benchmarks is
    # the TOOL that defines them (lm-evaluation-harness, evalplus, ...), not the
    # Hugging Face dataset repo the rows come from.
    revision: str
    # Pins the DATASET itself: a Hugging Face dataset repo revision, passed to
    # load_dataset. Separate from `revision` because they are different
    # namespaces — evalplus commit 26d6d00b is not a revision of
    # evalplus/humanevalplus, and passing it to the Hub 404s.
    #
    # None means "whatever the Hub serves today", which is what every dataset
    # prepared so far got. Setting it changes what a fresh `benchmark prepare`
    # downloads, so it must not be filled in retroactively for the existing
    # benchmarks: re-preparing rewrites examples.jsonl, changes its sha256, and
    # breaks comparability with every run already on disk. For those, the
    # reproducibility anchor is `examples_sha256` in prepare_manifest.json plus
    # `dataset_sha256` in each run's dataset.json.
    data_revision: str | None = None


class BenchmarkDefinition(Strict):
    schema_version: Literal[1] = 1
    id: str
    family: BenchmarkFamily
    description: str = ""
    revision: str
    dataset_path: str
    evaluator: str
    external_source: ExternalSourceRef | None = None
    required_capabilities: list[str] = Field(default_factory=list)
    required_sandboxes: list[str] = Field(default_factory=list)
    required_credentials: list[str] = Field(default_factory=list)
    subsets: dict[str, BenchmarkSubset] = Field(default_factory=lambda: {"full": BenchmarkSubset()})
    generation_overrides: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("generation_overrides")
    @classmethod
    def _reject_unknown_generation_fields(cls, value: dict[str, Any]) -> dict[str, Any]:
        """A per-benchmark override silently beats the experiment config, so a
        key that lands nowhere is invisible rather than loud. That is not
        hypothetical: a stale ``max_output_tokens: 2048`` here truncated 112/112
        LiveCodeBench responses to 0.0 accuracy before anyone noticed. A
        *misspelled* key fails the other way — it does nothing, and the run looks
        like it honoured an override it never received. Fail closed on both."""
        unknown = sorted(set(value) - set(GenerationSection.model_fields))
        if unknown:
            known = ", ".join(sorted(GenerationSection.model_fields))
            raise ValueError(
                f"generation_overrides has no such GenerationSection field(s): "
                f"{', '.join(unknown)}. Known fields: {known}"
            )
        return value


class SuiteBenchmarkRef(Strict):
    config: str
    subset: str = "full"


class SuiteExecutionConfig(Strict):
    stop_on_benchmark_failure: bool = False
    stop_on_example_failure: bool = False
    repetitions: int = 1


class SuiteOutputConfig(Strict):
    aggregate_suite: bool = True


class SuiteMeta(Strict):
    id: str
    description: str = ""


class BenchmarkSuiteConfig(Strict):
    schema_version: Literal[1] = 1
    suite: SuiteMeta
    benchmarks: list[SuiteBenchmarkRef]
    execution: SuiteExecutionConfig = Field(default_factory=SuiteExecutionConfig)
    output: SuiteOutputConfig = Field(default_factory=SuiteOutputConfig)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping at the top level: {path}")
    return data


def load_benchmark_definition(path: Path) -> BenchmarkDefinition:
    doc = _load_yaml(path)
    try:
        return BenchmarkDefinition.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(f"benchmark definition validation failed for {path}:\n{exc}") from exc


def load_suite_config(path: Path) -> BenchmarkSuiteConfig:
    doc = _load_yaml(path)
    try:
        return BenchmarkSuiteConfig.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(f"suite config validation failed for {path}:\n{exc}") from exc


def load_suite_benchmarks(
    suite: BenchmarkSuiteConfig, base_dir: Path
) -> list[tuple[BenchmarkDefinition, str]]:
    """Resolve every ``benchmarks[].config`` reference into its
    BenchmarkDefinition, paired with the requested subset name. Fails closed
    if a referenced subset doesn't exist on that benchmark."""
    resolved = []
    for ref in suite.benchmarks:
        definition = load_benchmark_definition(base_dir / ref.config)
        if ref.subset not in definition.subsets:
            raise ConfigError(
                f"suite '{suite.suite.id}' references subset '{ref.subset}' on benchmark "
                f"'{definition.id}', but that benchmark only defines subsets "
                f"{sorted(definition.subsets)}"
            )
        resolved.append((definition, ref.subset))
    return resolved
