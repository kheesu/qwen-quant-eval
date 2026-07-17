"""External-source management and the external-runner contract.

Mirrors the pattern already validated for llama.cpp (``infra/llama_cpp``):
clone into a gitignored vendor directory only through an explicit
preparation call, pin a commit, verify it, refuse a dirty tree, never
silently advance to a newer revision (spec section 5).
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Protocol

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qeval.errors import ConfigError, QEvalError
from qeval.schemas import EvaluationResult, Example


class ExternalToolUnavailable(QEvalError):
    """Raised when an external runner's wrapper is invoked but the actual
    external tool/repository has not been prepared. This is the expected,
    honest failure mode for wrappers whose code exists but has not been run
    against the real tool (see AGENTS.md 'honesty about validation status')."""


class ExternalSourceManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    repository: str
    commit: str
    license: str
    local_path: str
    acquisition: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


def load_external_source_manifest(path: Path, source_id: str) -> ExternalSourceManifest:
    if not path.exists():
        raise ConfigError(f"external source manifest not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    sources = doc.get("sources", [])
    match = next((s for s in sources if s.get("id") == source_id), None)
    if match is None:
        raise ConfigError(f"external source '{source_id}' not found in {path}")
    try:
        return ExternalSourceManifest.model_validate(match)
    except ValidationError as exc:
        raise ConfigError(
            f"external source manifest entry invalid for '{source_id}':\n{exc}"
        ) from exc


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(  # noqa: S603
        cmd, cwd=cwd, capture_output=True, text=True, timeout=120, check=False
    )
    if result.returncode != 0:
        raise ExternalToolUnavailable(
            f"command failed: {' '.join(cmd)}\nstdout: {result.stdout}\nstderr: {result.stderr}"
        )
    return result.stdout.strip()


def prepare_external_repository(
    manifest: ExternalSourceManifest, vendor_root: Path = Path(".vendor")
) -> Path:
    """Clone (if absent) and check out the pinned commit, refusing a dirty
    tree — the same contract as infra/llama_cpp/build_*.sh, generalized."""
    local_path = vendor_root / Path(manifest.local_path).name
    if not (local_path / ".git").exists():
        _run(["git", "clone", manifest.repository, str(local_path)])
    _run(["git", "fetch", "origin", manifest.commit], cwd=local_path)
    status = _run(["git", "status", "--porcelain"], cwd=local_path)
    if status:
        raise ExternalToolUnavailable(
            f"refusing to prepare {manifest.id}: {local_path} has a dirty working tree"
        )
    _run(["git", "checkout", "--detach", manifest.commit], cwd=local_path)
    actual = _run(["git", "rev-parse", "HEAD"], cwd=local_path)
    if actual != manifest.commit:
        raise ExternalToolUnavailable(
            f"checked-out commit {actual} does not match pinned commit {manifest.commit}"
        )
    required_files = manifest.validation.get("required_files", [])
    missing = [f for f in required_files if not (local_path / f).exists()]
    if missing:
        raise ExternalToolUnavailable(
            f"{manifest.id}: missing required files after checkout: {missing}"
        )
    return local_path


class ExternalRunner(Protocol):
    external_id: str

    def prepare(self) -> Path:
        """Fetch/checkout the pinned external tool. Must not be called
        implicitly by an ordinary evaluation command (spec section 2)."""
        ...

    def official_command(self, examples: list[Example]) -> list[str]:
        """The exact command that would invoke the official runner —
        returned, not executed, so it can be inspected/logged before running."""
        ...

    def run(self, examples: list[Example]) -> list[EvaluationResult]:
        """Invoke the official runner and import its results into the
        canonical schema. Raises ExternalToolUnavailable if the tool hasn't
        been prepared."""
        ...
