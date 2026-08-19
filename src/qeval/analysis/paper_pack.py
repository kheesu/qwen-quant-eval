"""The paper's condition specs, run manifest, and methods appendix.

One place declares the exact conditions every published table selects on —
benchmark, thinking budget, frozen subset, context length, metric. The table
scripts import these specs rather than carrying their own copies, so a budget
or subset can never silently diverge between the code board, the BFCL board,
the reasoning-length table, and the figures.

Two paper-facing artifacts are built from the same specs:

* **The run manifest** — for every table cell, the run_ids that produced it,
  selected by condition. This anchors each published number to the runs behind
  it permanently; a reader (or a future us) can re-derive any cell without
  guessing which runs were meant.
* **The methods appendix** — sampling parameters, budgets, dataset hashes,
  model files, engine version, hardware — extracted from the runs themselves
  rather than transcribed by hand, and **failing loud on drift**: if two cells
  of one board disagree on temperature or dataset hash, that is a broken
  condition, not a footnote.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from qeval.analysis.ladder import (
    STRICT_PASS_THRESHOLD,
    LadderCell,
    select_cells,
)

# The rungs, largest to smallest. Labels are the `model.quantization` values.
RUNGS = ["BF16", "Q8_0", "Q4_K_M", "Q3_K_M", "IQ3_XS", "IQ2_M"]
REFERENCE_RUNG = "BF16"

# The benchmark identity agent runs record (see qeval.agents.base
# .agent_benchmark_id and the 08-16 §8 journal entry). The agent ladder's spec
# cannot be pinned here until the BF16 pilot sizes its budget; until then the
# manifest *discovers* agent runs and reports their conditions instead.
AGENT_BENCHMARK = "agent_repo_tasks"
AGENT_METRIC = "task_passed"


class LadderSpec(BaseModel):
    """The condition one published board selects on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    benchmark_id: str
    label: str
    metric: str
    # Held constant across quantizations: lower-bit models inflate
    # chain-of-thought, so an unequal allowance would measure budget rather
    # than precision. None means the board ran unbudgeted (the SWE-bench agent
    # board, 08-18 §2) — matched exactly, like every budget value.
    reasoning_budget: int | None
    # None means the board is not subset-selected (the agent task set is
    # evaluated whole, never in thirds).
    subset_contains: str | None
    # None means the board does not constrain context (BFCL); the appendix
    # then reports the observed value rather than a pinned one.
    context_length: int | None
    # Strict pass@1 binarization threshold; None where the metric is already
    # binary. Not optional for the code boards — `compare_metric` silently
    # skips McNemar on fractional values.
    binarize_at: float | None
    # Agent boards only: the harness and its limit profile. Both are condition
    # dimensions — the same task set under different limits is a different
    # experiment (the step_limit=3 probe / pilot near-collision).
    harness: str | None = None
    harness_profile: str | None = None
    # The sampling seed of every published board to date. A condition
    # dimension since 2026-08-19, when seed replications started: a
    # replication cell must never pool into the board it replicates.
    seed: int = 42


CODE_SPECS = [
    LadderSpec(
        benchmark_id="humaneval-plus",
        label="HumanEval+",
        metric="tests_passed_ratio",
        reasoning_budget=24576,
        subset_contains="third_",
        context_length=131072,
        binarize_at=STRICT_PASS_THRESHOLD,
    ),
    LadderSpec(
        benchmark_id="mbpp-plus",
        label="MBPP+",
        metric="tests_passed_ratio",
        reasoning_budget=49152,
        subset_contains="third_",
        context_length=131072,
        binarize_at=STRICT_PASS_THRESHOLD,
    ),
    LadderSpec(
        benchmark_id="livecodebench",
        label="LiveCodeBench",
        metric="tests_passed_ratio",
        reasoning_budget=98304,
        subset_contains="third_",
        context_length=131072,
        binarize_at=STRICT_PASS_THRESHOLD,
    ),
]

BFCL_SPEC = LadderSpec(
    benchmark_id="bfcl-v4",
    label="BFCL",
    metric="tool_call_correct",
    reasoning_budget=16384,
    subset_contains="ladder_third_",
    context_length=None,
    binarize_at=None,
)

ALL_SPECS = [*CODE_SPECS, BFCL_SPEC]

# The agent ladder condition, pinned from the 2026-08-16 BF16 pilot (journal
# §10): budget 8192 is >15x BF16's largest observed single step and ~30x under
# IQ2_M's 246k runaway median; the harness profile is the pilot's, unchanged,
# so every cell shares one limit regime. Deliberately NOT in ALL_SPECS: the
# task set is a git-tracked fixture with no prepared-dataset manifest, so the
# dataset-anchor and methods machinery treat it separately.
AGENT_SPEC = LadderSpec(
    benchmark_id=AGENT_BENCHMARK,
    label="Agent tasks",
    metric=AGENT_METRIC,
    reasoning_budget=8192,
    subset_contains=None,
    context_length=131072,
    binarize_at=None,
    harness="mini-swe-agent",
    harness_profile="calls100-wall1800s-tools200",
)


# The SWE-bench Lite agent board (journal 08-18 §2): the frozen ladder60
# subset through mini-SWE in per-instance containers, scored by the official
# harness. Unbudgeted on purpose — recorded as the condition it ran under
# (08-17 §8 correction) — and identical across rungs, so the board is
# internally valid. Only four rungs ran (the 21.2 plan).
SWE_AGENT_SPEC = LadderSpec(
    benchmark_id="swe_bench_lite_ladder60",
    label="SWE-bench Lite (60)",
    metric="task_passed",
    reasoning_budget=None,
    subset_contains=None,
    context_length=131072,
    binarize_at=None,
    harness="mini-swe-agent",
    harness_profile="calls75-wall3600s-tools300",
)
SWE_RUNGS = ["BF16", "Q4_K_M", "Q3_K_M", "IQ2_M"]

# The seed replication (journal 08-19 §1/§4): identical conditions at
# generation.seed=43 for the claim-bearing rungs. Its cells must NEVER pool
# with the published seed-42 boards — guaranteed by the seed filter.
REPLICATION_SEED = 43
REPLICATION_RUNGS = ["BF16", "IQ2_M"]

# The agent trajectory-pack judging condition (journal 08-19 §3; rubric
# notes/agent_trace_rubric.md): same judges as the LCB pack, blinded
# both-resolved pairs with the Q4_K_M specificity control.
AGENT_TRACE_JUDGE = "gpt-5.6-sol"
AGENT_TRACE_SECOND_RATER = "gpt-5.6-luna"
AGENT_TRACE_TARGET = "BF16-vs-IQ2_M"
AGENT_TRACE_CONTROL = "BF16-vs-Q4_K_M"

# The trace-pack judging condition (journal 08-16 §12–14, 08-17): the
# qualitative mechanism section's benchmark, its annotator of record and
# second rater, and the comparison it targets. The judge raw logs are
# committed — the one non-regenerable artifact in the project (verdicts from
# an external non-deterministic API) — and trace_mechanism.md and the
# exemplars regenerate from them.
TRACE_PACK_BENCHMARK = "livecodebench"
TRACE_JUDGE = "gpt-5.6-sol"
TRACE_SECOND_RATER = "gpt-5.6-luna"
TRACE_TARGET_COMPARISON = "BF16-vs-IQ2_M"


def ladder_run_dirs(runs_root: Path) -> list[Path]:
    return sorted(p for p in runs_root.iterdir() if p.is_dir())


def spec_cells(run_dirs: Sequence[Path], spec: LadderSpec, rung: str) -> list[LadderCell]:
    """The cells of one (board, rung) — selection by condition, never by name."""
    return select_cells(
        run_dirs,
        benchmark=spec.benchmark_id,
        seed=spec.seed,
        reasoning_budget=spec.reasoning_budget,
        subset_contains=spec.subset_contains,
        quantization=rung,
        context_length=spec.context_length,
        harness=spec.harness,
        harness_profile=spec.harness_profile,
    )


def filter_bfcl_ast(
    pooled: dict[str, float], metadata: dict[str, dict[str, Any]]
) -> dict[str, float]:
    """The AST (`possible_answer`) slice of a pooled BFCL board.

    Reported separately from relevance on purpose: the full pool is dominated
    by do-not-call items, where a model that never calls anything scores 98.6%.
    The published headline number is this slice.
    """
    return {
        example_id: value
        for example_id, value in pooled.items()
        if (metadata.get(example_id, {}).get("metadata") or {}).get("scoring") == "possible_answer"
    }


# --------------------------------------------------------------------------- #
# Run manifest
# --------------------------------------------------------------------------- #


def _load_config(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "resolved_config.yaml"
    if not path.exists():
        return None
    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else None


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    loaded = json.loads(path.read_text())
    return loaded if isinstance(loaded, dict) else None


def discover_agent_cells(run_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """Completed agent-ladder runs, grouped by the condition they ran under.

    The agent spec is deliberately not pinned until the BF16 pilot fixes the
    budget, so this lists what exists — harness, budget, quantization, run ids
    — rather than selecting against a spec. Once the ladder runs, the groups
    here are the cells; a group with an unexpected budget is a probe to keep
    out, not a cell to pool.
    """
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for run_dir in sorted(run_dirs):
        config = _load_config(run_dir)
        if config is None:
            continue
        if (config.get("benchmark") or {}).get("id") != AGENT_BENCHMARK:
            continue
        summary = _load_json(run_dir / "summary.json") or {}
        if summary.get("status") != "COMPLETED":
            continue
        generation = config.get("generation") or {}
        model = config.get("model") or {}
        key = (
            config.get("harness"),
            config.get("harness_profile"),
            generation.get("reasoning_budget_tokens"),
            model.get("quantization"),
        )
        group = groups.setdefault(
            key,
            {
                "harness": key[0],
                "harness_profile": key[1],
                "reasoning_budget": key[2],
                "quantization": key[3],
                "run_ids": [],
            },
        )
        group["run_ids"].append(str(summary.get("run_id") or run_dir.name))
    return list(groups.values())


def build_manifest(runs_root: Path, datasets_root: Path = Path("datasets")) -> dict[str, Any]:
    """Every published table cell -> the run_ids behind it, plus dataset anchors.

    Contains no metric values on purpose: numbers live in the tables, and the
    manifest is the durable pointer from each cell to its evidence.
    """
    run_dirs = ladder_run_dirs(runs_root)
    tables: dict[str, Any] = {}
    for spec in [*ALL_SPECS, AGENT_SPEC]:
        rungs: dict[str, Any] = {}
        for rung in RUNGS:
            cells = spec_cells(run_dirs, spec, rung)
            rungs[rung] = {
                "run_ids": [c.run_id for c in cells],
                "n_cells": len(cells),
                "subsets": sorted({c.subset for c in cells if c.subset}),
                "gpu_hours": round(sum(c.gpu_hours or 0.0 for c in cells), 3),
            }
        tables[spec.benchmark_id] = {"spec": spec.model_dump(), "rungs": rungs}

    datasets: dict[str, Any] = {}
    for spec in ALL_SPECS:
        prepare = _load_json(
            datasets_root / "prepared" / spec.benchmark_id / "prepare_manifest.json"
        )
        observed = set()
        for rung in RUNGS:
            for cell in spec_cells(run_dirs, spec, rung):
                dataset = _load_json(cell.run_dir / "dataset.json") or {}
                if dataset.get("dataset_sha256"):
                    observed.add(dataset["dataset_sha256"])
        datasets[spec.benchmark_id] = {
            "examples_sha256": (prepare or {}).get("examples_sha256"),
            "row_count": (prepare or {}).get("row_count"),
            # More than one observed hash means cells were scored against
            # different data — a broken board, surfaced rather than averaged.
            "dataset_sha256_observed": sorted(observed),
        }

    return {
        "rungs": RUNGS,
        "reference_rung": REFERENCE_RUNG,
        "tables": tables,
        "datasets": datasets,
        "agent_ladder": discover_agent_cells(run_dirs)
        or "no completed agent runs on disk yet — pin the spec after the BF16 pilot",
    }


def agent_termination_counts(cells: Sequence[LadderCell]) -> dict[str, int]:
    """How each rung's tasks *ended*, pooled across cells.

    Reported alongside pass rate because they are independent axes: "failed
    because it ran out of budget" and "failed because it reasoned wrongly" are
    different findings, and the LiveCodeBench result predicts the first for
    the low rungs. Read from the metric rows' metadata so the counts cover
    exactly the tasks the board scores.
    """
    counts: dict[str, int] = {}
    for cell in cells:
        metrics_path = cell.run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            continue
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("metric") != AGENT_METRIC:
                continue
            reason = str((record.get("metadata") or {}).get("termination_reason"))
            counts[reason] = counts.get(reason, 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# Methods appendix
# --------------------------------------------------------------------------- #

# Sampling settings the paper must report, and which must be identical across
# every cell of a board — a drift here is the measurement-artifact failure
# shape (max_output_tokens: 2048 cost 47 points once), so it raises.
_UNIFORM_GENERATION_FIELDS = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_output_tokens",
    "kv_cache_precision",
    "seed",
]


class MethodsDrift(ValueError):
    """Cells that should share one condition disagree on a recorded setting."""


def _uniform(label: str, field: str, values: Iterable[Any]) -> Any:
    distinct = {json.dumps(v, sort_keys=True) for v in values}
    if len(distinct) > 1:
        raise MethodsDrift(
            f"{label}: cells disagree on {field}: {sorted(distinct)} — these were "
            "selected as one condition, so a disagreement means the condition is "
            "under-specified or a run is misconfigured. Refusing to average over it."
        )
    return json.loads(next(iter(distinct))) if distinct else None


def benchmark_methods_row(
    run_dirs: Sequence[Path], spec: LadderSpec, datasets_root: Path
) -> dict[str, Any]:
    """One benchmark's methods-table row, extracted from its runs and checked
    for uniformity across every cell of the board."""
    cells = [cell for rung in RUNGS for cell in spec_cells(run_dirs, spec, rung)]
    if not cells:
        raise MethodsDrift(f"{spec.label}: no cells match the spec — nothing to report")

    configs = [c for c in (_load_config(cell.run_dir) for cell in cells) if c]
    generations = [config.get("generation") or {} for config in configs]
    row: dict[str, Any] = {"benchmark": spec.label, "reasoning_budget": spec.reasoning_budget}
    for field in _UNIFORM_GENERATION_FIELDS:
        row[field] = _uniform(spec.label, field, (g.get(field) for g in generations))
    row["context_length"] = spec.context_length or _uniform(
        spec.label, "context_length", (g.get("context_length") for g in generations)
    )
    row["subsets"] = sorted({c.subset for c in cells if c.subset})

    datasets = [_load_json(cell.run_dir / "dataset.json") or {} for cell in cells]
    row["dataset_sha256"] = _uniform(
        spec.label, "dataset_sha256", (d.get("dataset_sha256") for d in datasets)
    )
    prepare = _load_json(datasets_root / "prepared" / spec.benchmark_id / "prepare_manifest.json")
    row["examples_sha256"] = (prepare or {}).get("examples_sha256")
    row["n_items"] = (prepare or {}).get("row_count")
    return row


def model_methods_rows(run_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """One row per rung: the exact weights each rung's cells were served."""
    rows = []
    for rung in RUNGS:
        cells = [cell for spec in ALL_SPECS for cell in spec_cells(run_dirs, spec, rung)]
        models = [m for m in (_load_json(cell.run_dir / "model.json") for cell in cells) if m]
        if not models:
            continue
        manifests = [m.get("manifest") or {} for m in models]
        manifest_id = _uniform(rung, "manifest_id", (m.get("id") for m in manifests))
        source = _uniform(rung, "source", (m.get("source") for m in manifests)) or {}
        files = _uniform(rung, "files", (m.get("files") for m in manifests)) or []
        rows.append(
            {
                "rung": rung,
                "manifest_id": manifest_id,
                "source_repository": source.get("repository"),
                "source_revision": source.get("revision"),
                "n_files": len(files),
                "total_bytes": sum(f.get("size_bytes") or 0 for f in files),
                "file_sha256": [f.get("sha256") for f in files],
            }
        )
    return rows


def engine_and_hardware(run_dirs: Sequence[Path]) -> dict[str, Any]:
    cells = [cell for spec in ALL_SPECS for cell in spec_cells(run_dirs, spec, RUNGS[0])]
    all_cells = [
        cell for spec in ALL_SPECS for rung in RUNGS for cell in spec_cells(run_dirs, spec, rung)
    ]
    engines = [e for e in (_load_json(c.run_dir / "engine.json") for c in all_cells) if e]
    version = _uniform("engine", "version", (e.get("version") for e in engines))
    kind = _uniform("engine", "engine_kind", (e.get("engine_kind") for e in engines))
    hardware = next(
        (h for h in (_load_json(c.run_dir / "hardware.json") for c in (cells or all_cells)) if h),
        {},
    )
    gpus = hardware.get("gpus") or []
    return {
        "engine_kind": kind,
        "engine_version": version,
        "gpu_name": gpus[0].get("name") if gpus else None,
        "gpu_count": len(gpus),
        "driver_version": gpus[0].get("driver_version") if gpus else None,
    }


def _short(sha: Any, n: int = 12) -> str:
    return str(sha)[:n] if sha else "—"


def render_methods_appendix(runs_root: Path, datasets_root: Path = Path("datasets")) -> str:
    """Markdown methods appendix, entirely extracted from the runs on disk."""
    run_dirs = ladder_run_dirs(runs_root)
    lines = ["# Methods appendix", ""]
    lines.append(
        "Extracted from the run directories, not transcribed: every value below "
        "is read from `resolved_config.yaml` / `dataset.json` / `model.json` / "
        "`engine.json` of the cells each board selects by condition, and "
        "generation fails if cells of one board disagree."
    )
    lines.append("")

    lines.append("## Sampling and budgets (identical across all six rungs)")
    lines.append("")
    lines.append(
        "| Benchmark | temp | top_p | top_k | min_p | thinking budget | "
        "max output | context | prepared items | subsets | dataset sha256 | examples sha256 |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for spec in ALL_SPECS:
        row = benchmark_methods_row(run_dirs, spec, datasets_root)
        lines.append(
            f"| {row['benchmark']} | {row['temperature']} | {row['top_p']} | "
            f"{row['top_k']} | {row['min_p']} | {row['reasoning_budget']:,} | "
            f"{row['max_output_tokens']:,} | {row['context_length']:,} | "
            f"{row['n_items']} | {', '.join(row['subsets'])} | "
            f"{_short(row['dataset_sha256'])} | {_short(row['examples_sha256'])} |"
        )
    lines.append("")
    lines.append(
        "KV cache precision and per-repetition seeding are uniform by the same "
        "check (`f16_f16`, seed 42, repetition k drawing seed 42+k). Dataset "
        "revisions are anchored by content hash rather than Hub revision — see "
        "`datasets/README.md` for why `data_revision` is deliberately unset for "
        "the prepared benchmarks."
    )
    lines.append("")

    lines.append("## Model files")
    lines.append("")
    lines.append("| Rung | manifest | size (GiB) | source revision | files (sha256) |")
    lines.append("|---|---|---|---|---|")
    for row in model_methods_rows(run_dirs):
        gib = row["total_bytes"] / (1024**3)
        shas = ", ".join(_short(s) for s in row["file_sha256"])
        lines.append(
            f"| {row['rung']} | {row['manifest_id']} | {gib:.1f} | "
            f"{_short(row['source_revision'])} | {row['n_files']}× {shas} |"
        )
    lines.append("")

    env = engine_and_hardware(run_dirs)
    lines.append("## Engine and hardware")
    lines.append("")
    lines.append(f"- Engine: `{env['engine_kind']}`, build `{env['engine_version']}`")
    lines.append(f"- GPUs: {env['gpu_count']}× {env['gpu_name']} (driver {env['driver_version']})")
    lines.append(
        "- Per-run `hardware.json` / `environment.json` are authoritative for "
        "anything not listed here."
    )
    lines.append("")
    return "\n".join(lines) + "\n"
