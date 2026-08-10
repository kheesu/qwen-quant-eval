"""Converter framework: spec type, HF loading, canonical writing, registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.errors import QEvalError
from qeval.schemas import Example

# A pure mapper from one upstream row to a canonical Example dict, or None to
# skip the row (e.g. it uses an instruction type this harness can't score yet).
RowMapper = Callable[[dict[str, Any]], dict[str, Any] | None]


class ConverterUnavailable(QEvalError):
    """The ``prepare`` dependency group (datasets/huggingface_hub) is not
    installed, or the upstream dataset could not be fetched."""


@dataclass(frozen=True)
class ConverterSpec:
    benchmark_id: str
    hf_repo: str
    hf_split: str
    map_row: RowMapper
    hf_config: str | None = None
    evaluator: str = ""
    gated: bool = False
    license: str = ""
    notes: str = ""
    trust_remote_code: bool = False
    # Explicit JSONL data files to read from the repo instead of
    # ``load_dataset``. Needed for datasets published with a loading *script*
    # (modern ``datasets`` refuses those), and it also pins exactly which files
    # were used — better provenance than a moving "latest" config.
    hf_data_files: tuple[str, ...] = ()
    hf_repo_type: str = "dataset"
    # Rows read from a vendored source checkout (the ``local_path`` of a
    # manifests/benchmark_sources.yaml entry) instead of the Hub. Needed for
    # benchmarks distributed as a git repository rather than as a dataset, and
    # for ones whose rows must be assembled from more than one file — BFCL ships
    # question files alongside a parallel ``possible_answer/`` directory that
    # has to be joined by id. The loader lives with its converter so that
    # per-benchmark assembly logic stays out of here.
    local_root: str | None = None
    local_loader: Callable[[Path], Iterable[dict[str, Any]]] | None = None


class ConversionReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark_id: str
    hf_repo: str
    hf_config: str | None
    hf_split: str
    hf_revision: str | None
    examples_path: str
    examples_sha256: str
    row_count: int
    skipped_count: int
    max_samples: int | None
    evaluator: str
    license: str
    created_at: str
    validated_on_hardware: bool = False


def require_datasets() -> Any:
    """Import ``datasets`` lazily, with an honest error if the group is absent."""
    try:
        import datasets
    except ImportError as exc:  # pragma: no cover - exercised only without the group
        raise ConverterUnavailable(
            "benchmark conversion needs the 'prepare' dependency group. "
            "Install it with `uv sync --group prepare` (spec 4.1: kept out of the "
            "core evaluation dependencies)."
        ) from exc
    return datasets


def _load_raw_files(
    spec: ConverterSpec, revision: str | None, token: str | None
) -> Iterable[dict[str, Any]]:
    """Read explicit JSONL files from the repo via hf_hub_download."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        raise ConverterUnavailable(
            "reading explicit data files needs the 'prepare' dependency group "
            "(`uv sync --group prepare`)."
        ) from exc
    rows: list[dict[str, Any]] = []
    for filename in spec.hf_data_files:
        try:
            path = hf_hub_download(
                repo_id=spec.hf_repo,
                filename=filename,
                repo_type=spec.hf_repo_type,
                revision=revision,
                token=token,
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as ConverterUnavailable
            raise ConverterUnavailable(
                f"could not download {spec.hf_repo}:{filename}: {exc}"
            ) from exc
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _load_local(spec: ConverterSpec, revision: str | None) -> Iterable[dict[str, Any]]:
    """Read rows from a vendored source checkout, refusing to proceed unless it
    sits at the pinned revision. A benchmark converted from whatever happened to
    be checked out is unreproducible, and silently so — the report would record
    the pin while the rows came from somewhere else."""
    assert spec.local_loader is not None
    root = Path(spec.local_root or "")
    if not root.exists():
        raise ConverterUnavailable(
            f"{spec.benchmark_id}: source checkout not found at {root}. Clone the "
            f"manifests/benchmark_sources.yaml entry for this benchmark first."
        )
    if revision:
        head = _git_head(root)
        if head is None:
            raise ConverterUnavailable(f"{spec.benchmark_id}: {root} is not a git checkout")
        if head != revision:
            raise ConverterUnavailable(
                f"{spec.benchmark_id}: {root} is at {head[:12]}, but the config pins "
                f"{revision[:12]}. Check out the pinned commit before preparing."
            )
    return spec.local_loader(root)


def _git_head(root: Path) -> str | None:
    import subprocess

    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() or None


def load_raw(
    spec: ConverterSpec, revision: str | None, token: str | None
) -> Iterable[dict[str, Any]]:
    if spec.local_loader is not None:
        return _load_local(spec, revision)
    if spec.hf_data_files:
        return _load_raw_files(spec, revision, token)
    datasets = require_datasets()
    try:
        ds = datasets.load_dataset(
            spec.hf_repo,
            spec.hf_config,
            split=spec.hf_split,
            revision=revision,
            token=token,
            trust_remote_code=spec.trust_remote_code,
        )
    except Exception as exc:  # noqa: BLE001 - surfaced as a clear ConverterUnavailable
        hint = ""
        if spec.gated:
            hint = (
                " This dataset is gated: accept its terms on the Hugging Face Hub and "
                "provide a token with access via HF_TOKEN."
            )
        raise ConverterUnavailable(
            f"could not load {spec.hf_repo} (config={spec.hf_config}, split={spec.hf_split}): "
            f"{exc}.{hint}"
        ) from exc
    return list(ds)


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_conversion(
    spec: ConverterSpec,
    out_dir: Path,
    *,
    revision: str | None = None,
    token: str | None = None,
    max_samples: int | None = None,
) -> ConversionReport:
    """Load the upstream dataset, map every row, and write examples.jsonl plus a
    prepare_manifest.json provenance record. Fails closed if zero rows map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    examples_path = out_dir / "examples.jsonl"

    written = 0
    skipped = 0
    with examples_path.open("w", encoding="utf-8") as fh:
        for raw in load_raw(spec, revision, token):
            mapped = spec.map_row(dict(raw))
            if mapped is None:
                skipped += 1
                continue
            # Validate against the canonical schema before writing — a converter
            # that produces an invalid Example must fail loudly, not write junk.
            Example.model_validate(mapped)
            fh.write(json.dumps(mapped, ensure_ascii=False) + "\n")
            written += 1
            if max_samples is not None and written >= max_samples:
                break

    if written == 0:
        examples_path.unlink(missing_ok=True)
        raise ConverterUnavailable(
            f"{spec.benchmark_id}: no rows converted (skipped={skipped}); refusing to write "
            "an empty dataset."
        )

    report = ConversionReport(
        benchmark_id=spec.benchmark_id,
        hf_repo=spec.hf_repo,
        hf_config=spec.hf_config,
        hf_split=spec.hf_split,
        hf_revision=revision,
        examples_path=str(examples_path),
        examples_sha256=_sha256_file(examples_path),
        row_count=written,
        skipped_count=skipped,
        max_samples=max_samples,
        evaluator=spec.evaluator,
        license=spec.license,
        created_at=_utc_now_iso(),
    )
    (out_dir / "prepare_manifest.json").write_text(json.dumps(report.model_dump(), indent=2) + "\n")
    return report


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


def _build_registry() -> dict[str, ConverterSpec]:
    from qeval.external.converters import (
        aime,
        bfcl,
        evalplus,
        gpqa,
        ifeval,
        jsonschema_bench,
        livecodebench,
        longbench_v2,
        mmlu_pro,
        processbench,
    )

    specs = [
        mmlu_pro.SPEC,
        gpqa.SPEC,
        aime.SPEC,
        evalplus.HUMANEVAL_SPEC,
        evalplus.MBPP_SPEC,
        processbench.SPEC,
        ifeval.SPEC,
        longbench_v2.SPEC,
        jsonschema_bench.SPEC,
        livecodebench.SPEC,
        bfcl.SPEC,
    ]
    return {spec.benchmark_id: spec for spec in specs}


_registry_cache: dict[str, ConverterSpec] | None = None


def registered_converters() -> dict[str, ConverterSpec]:
    global _registry_cache
    if _registry_cache is None:
        _registry_cache = _build_registry()
    return _registry_cache


def has_converter(benchmark_id: str) -> bool:
    return benchmark_id in registered_converters()


def get_converter(benchmark_id: str) -> ConverterSpec:
    try:
        return registered_converters()[benchmark_id]
    except KeyError as exc:
        raise KeyError(
            f"no converter registered for benchmark '{benchmark_id}'; converters exist for "
            f"{sorted(registered_converters())}"
        ) from exc
