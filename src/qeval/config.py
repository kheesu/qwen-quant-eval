"""Experiment configuration loading, reference resolution, and hashing.

Loading pipeline (see AGENTS.md section 6.1):

1. Load the selected experiment YAML file.
2. Resolve its ``includes`` references to standalone model / engine /
   benchmark / judge config files under ``configs/``.
3. Apply explicit ``--set key.path=value`` command-line overrides.
4. Validate against :class:`qeval.schemas.ResolvedExperimentConfig`, which
   rejects unknown fields via ``extra="forbid"``.
5. Run cross-field validation that pydantic field types can't express.
6. Interpolate the small, explicit set of approved ``${VAR}`` fields.

The result is a fully expanded :class:`ResolvedExperimentConfig` with nothing
left implicit, plus its canonical SHA-256 hash.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from qeval.errors import ConfigError
from qeval.hashing import sha256_config
from qeval.io import atomic_write_text
from qeval.schemas import ModelManifest, ResolvedExperimentConfig

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Only these dotted paths may contain ${VAR} references. Anything else is
# treated as a literal string, so a stray "${...}" elsewhere in a config is a
# mistake we want to surface, not silently pass through.
_INTERPOLATION_ALLOWLIST = {
    ("model", "local_path"),
    ("benchmark", "dataset_path"),
    ("output", "root"),
    ("judge", "base_url"),
}

# Sections that may be pulled in from a standalone file via `includes:`.
_INCLUDABLE_SECTIONS = ("model", "engine", "benchmark", "judge")


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file must contain a mapping at the top level: {path}")
    return data


def _interpolate_value(value: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        if var_name not in os.environ:
            raise ConfigError(f"environment variable '{var_name}' referenced in config is not set")
        return os.environ[var_name]

    return _ENV_VAR_PATTERN.sub(_replace, value)


def _interpolate_allowed_fields(merged: dict[str, Any]) -> None:
    for section, field in _INTERPOLATION_ALLOWLIST:
        section_dict = merged.get(section)
        if isinstance(section_dict, dict) and isinstance(section_dict.get(field), str):
            section_dict[field] = _interpolate_value(section_dict[field])


def _reject_unexpected_interpolation(merged: dict[str, Any]) -> None:
    allowed = _INTERPOLATION_ALLOWLIST

    def _walk(obj: Any, path: tuple[str, ...]) -> None:
        if isinstance(obj, dict):
            for key, value in obj.items():
                _walk(value, (*path, str(key)))
        elif isinstance(obj, str) and _ENV_VAR_PATTERN.search(obj) and path not in allowed:
            raise ConfigError(
                "environment-variable interpolation is only permitted for "
                f"{sorted(allowed)}, found '${{...}}' at "
                f"{'.'.join(path)}"
            )

    _walk(merged, ())


def _resolve_includes(experiment_doc: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    merged = {k: v for k, v in experiment_doc.items() if k != "includes"}
    includes = experiment_doc.get("includes", {})
    if not isinstance(includes, dict):
        raise ConfigError("'includes' must be a mapping of section name to config file path")
    for section, rel_path in includes.items():
        if section not in _INCLUDABLE_SECTIONS:
            raise ConfigError(
                f"'includes.{section}' is not a resolvable section "
                f"(expected one of {_INCLUDABLE_SECTIONS})"
            )
        include_path = (base_dir / rel_path).resolve()
        section_doc = load_yaml(include_path)
        if section in merged:
            raise ConfigError(
                f"section '{section}' is defined both inline and via includes; pick one"
            )
        merged[section] = section_doc
    return merged


def apply_overrides(merged: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``--set section.field=value`` overrides. Values are parsed as YAML
    scalars so ``true``/``42``/``3.0`` become their native types."""
    for override in overrides:
        if "=" not in override:
            raise ConfigError(f"override '{override}' must be of the form key.path=value")
        dotted_key, raw_value = override.split("=", 1)
        keys = dotted_key.split(".")
        if not keys:
            raise ConfigError(f"invalid override key: {dotted_key}")
        value = yaml.safe_load(raw_value)
        cursor = merged
        for key in keys[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[keys[-1]] = value
    return merged


def _validate_cross_field(config: ResolvedExperimentConfig) -> None:
    errors: list[str] = []
    if config.generation.max_output_tokens >= config.generation.context_length:
        errors.append(
            "generation.max_output_tokens must be less than generation.context_length "
            f"(got {config.generation.max_output_tokens} >= {config.generation.context_length})"
        )
    if config.generation.concurrency < 1:
        errors.append("generation.concurrency must be >= 1")
    if config.repetitions.count < 1:
        errors.append("repetitions.count must be >= 1")
    if config.benchmark.max_samples is not None and config.benchmark.max_samples < 1:
        errors.append("benchmark.max_samples must be >= 1 when set")
    if not config.evaluation.evaluators:
        errors.append("evaluation.evaluators must list at least one evaluator")
    if errors:
        raise ConfigError("cross-field validation failed:\n  " + "\n  ".join(errors))


def resolve_experiment_config(
    experiment_path: Path,
    overrides: list[str] | None = None,
) -> ResolvedExperimentConfig:
    # `includes:` paths are relative to the current working directory (repo root),
    # matching how configs are referenced everywhere else (dataset_path, etc.).
    base_dir = Path.cwd()
    experiment_doc = load_yaml(experiment_path)
    merged = _resolve_includes(experiment_doc, base_dir)
    merged = apply_overrides(merged, overrides or [])
    _reject_unexpected_interpolation(merged)
    _interpolate_allowed_fields(merged)
    try:
        config = ResolvedExperimentConfig.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(f"configuration validation failed for {experiment_path}:\n{exc}") from exc
    _validate_cross_field(config)
    return config


def config_hash(config: ResolvedExperimentConfig) -> str:
    return sha256_config(config.model_dump(mode="json"))


def write_resolved_config(config: ResolvedExperimentConfig, run_dir: Path) -> str:
    digest = config_hash(config)
    resolved_yaml = yaml.safe_dump(
        config.model_dump(mode="json"), sort_keys=True, default_flow_style=False
    )
    atomic_write_text(run_dir / "resolved_config.yaml", resolved_yaml)
    atomic_write_text(run_dir / "config_hash.txt", digest + "\n")
    return digest


def load_model_manifest(path: Path) -> ModelManifest:
    doc = load_yaml(path)

    def _walk_interpolate(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _walk_interpolate(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk_interpolate(v) for v in obj]
        if isinstance(obj, str) and _ENV_VAR_PATTERN.search(obj):
            return _interpolate_value(obj)
        return obj

    doc = _walk_interpolate(doc)
    try:
        return ModelManifest.model_validate(doc)
    except ValidationError as exc:
        raise ConfigError(f"model manifest validation failed for {path}:\n{exc}") from exc
