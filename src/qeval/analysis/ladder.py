"""Select, pool and compare quantization-ladder cells.

The selection rule here is the one lesson this project has paid for repeatedly:
**identify a run by the condition it ran under, never by its name or path.** The
2026-08-11 BFCL timing probe matched the same run-directory glob as the ladder,
overlapped its subset by 18 of 44 items, and ran with no thinking budget;
selecting by name — or by item membership — silently mixed it into the ladder
and dragged that rung down several points.

That logic previously lived inside one script for one benchmark. It lives here
so it is shared, tested, and applies to the code ladder too.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from qeval.analysis.effects import holm_bonferroni
from qeval.analysis.mcnemar import discordant_counts, mcnemar_exact

# A completion within 3% of the cap is treated as having hit it. Exact equality
# misses runs that stopped a token or two short.
AT_BUDGET_FRACTION = 0.97

# Strict pass@1: a code item counts only if every test passed. `compare_metric`
# suppresses McNemar unless every value is exactly 0.0 or 1.0, and
# `tests_passed_ratio` is a proportion — 34 LiveCodeBench values on disk are
# fractional — so pooling without this silently drops the significance test on
# all three code benchmarks.
STRICT_PASS_THRESHOLD = 1.0


class LadderCell(BaseModel):
    """One completed run that matched a condition filter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_dir: Path
    run_id: str
    benchmark: str
    quantization: str | None
    subset: str | None
    reasoning_budget: int | None
    context_length: int | None
    seed: int | None
    gpu_hours: float | None
    # Set for agent runs; None for single-shot runs, which never record them.
    harness: str | None = None
    harness_profile: str | None = None


def _load_config(run_dir: Path) -> dict[str, Any] | None:
    path = run_dir / "resolved_config.yaml"
    if not path.exists():
        return None
    loaded = yaml.safe_load(path.read_text())
    return loaded if isinstance(loaded, dict) else None


def _gpu_hours(summary: dict[str, Any]) -> float | None:
    started, completed = summary.get("started_at"), summary.get("completed_at")
    if not started or not completed:
        return None
    start = datetime.fromisoformat(str(started).replace("Z", "+00:00"))
    end = datetime.fromisoformat(str(completed).replace("Z", "+00:00"))
    return (end - start).total_seconds() / 3600


def select_cells(
    run_dirs: Iterable[Path],
    *,
    benchmark: str,
    seed: int | None,
    reasoning_budget: int | None = None,
    subset_contains: str | None = None,
    quantization: str | None = None,
    context_length: int | None = None,
    harness: str | None = None,
    harness_profile: str | None = None,
    require_completed: bool = True,
) -> list[LadderCell]:
    """Runs matching a condition. Every filter left as None is not constrained,
    with two exceptions matched exactly (including ``None``):

    - ``reasoning_budget``: an unbudgeted run is a different condition from a
      budgeted one, not a missing value to be filled in.
    - ``seed``: REQUIRED (no default) since seed replications exist
      (2026-08-19). Every published board pins its seed; without this filter a
      replication run would silently pool into the board it replicates, and
      pool_metric's per-example overwrite would corrupt the regenerated table.
    """
    cells: list[LadderCell] = []
    for run_dir in sorted(run_dirs):
        config = _load_config(run_dir)
        if config is None:
            continue
        summary_path = run_dir / "summary.json"
        if not summary_path.exists():
            # A cell still in flight has no summary yet. Skipping rather than
            # failing lets the table be read while a campaign is running.
            continue
        summary = json.loads(summary_path.read_text())
        if require_completed and summary.get("status") != "COMPLETED":
            continue

        generation = config.get("generation") or {}
        benchmark_section = config.get("benchmark") or {}
        model = config.get("model") or {}
        cell_subset = _subset_of(benchmark_section)
        cell_budget = generation.get("reasoning_budget_tokens")
        cell_seed = generation.get("seed")

        if benchmark_section.get("id") != benchmark:
            continue
        if cell_budget != reasoning_budget:
            continue
        if cell_seed != seed:
            continue
        if subset_contains is not None and subset_contains not in (cell_subset or ""):
            continue
        if quantization is not None and model.get("quantization") != quantization:
            continue
        if context_length is not None and generation.get("context_length") != context_length:
            continue
        if harness is not None and config.get("harness") != harness:
            continue
        if harness_profile is not None and config.get("harness_profile") != harness_profile:
            continue

        cells.append(
            LadderCell(
                run_dir=run_dir,
                run_id=str(summary.get("run_id") or run_dir.name),
                benchmark=str(benchmark_section.get("id")),
                quantization=model.get("quantization"),
                subset=cell_subset,
                reasoning_budget=cell_budget,
                context_length=generation.get("context_length"),
                seed=cell_seed,
                gpu_hours=_gpu_hours(summary),
                harness=config.get("harness"),
                harness_profile=config.get("harness_profile"),
            )
        )
    return cells


def _subset_of(benchmark_section: dict[str, Any]) -> str | None:
    ids_file = benchmark_section.get("subset_ids_file")
    return Path(str(ids_file)).stem if ids_file else None


def pool_metric(
    cells: Sequence[LadderCell],
    metric: str,
    *,
    binarize_at: float | None = None,
) -> dict[str, float]:
    """Per-example values pooled across cells (e.g. the three thirds of a rung).

    Pooling is by example id, so cells covering disjoint subsets combine into
    one board. Nothing below the pooled result is worth reading: on this
    project's subsets a single third moves a rung by 3-4 points and a category
    slice by 10, and five separate premature calls were made from single cells.
    """
    pooled: dict[str, float] = {}
    for cell in cells:
        metrics_path = cell.run_dir / "metrics.jsonl"
        if not metrics_path.exists():
            continue
        for line in metrics_path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("metric") != metric or record.get("value") is None:
                continue
            value = float(record["value"])
            if binarize_at is not None:
                value = 1.0 if value >= binarize_at else 0.0
            pooled[record["example_id"]] = value
    return pooled


def at_budget_count(cells: Sequence[LadderCell]) -> int:
    """Completions that ran into the thinking budget.

    Reported alongside accuracy because equal budgets are not equal constraint:
    IQ2_M's LiveCodeBench score was measured with the cap binding on 70% of its
    items against 4-9% for every other rung, which makes that number a floor
    rather than a like-for-like comparison.
    """
    total = 0
    for cell in cells:
        if cell.reasoning_budget is None:
            continue
        responses = cell.run_dir / "responses.jsonl"
        if not responses.exists():
            continue
        threshold = cell.reasoning_budget * AT_BUDGET_FRACTION
        for line in responses.read_text().splitlines():
            if not line.strip():
                continue
            if (json.loads(line).get("completion_tokens") or 0) >= threshold:
                total += 1
    return total


class PairedResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    n_pairs: int
    reference_mean: float
    comparison_mean: float
    only_reference_correct: int
    only_comparison_correct: int
    p_value: float
    p_value_holm: float | None = None


def paired_mcnemar(
    reference: dict[str, float],
    comparison: dict[str, float],
    label: str,
    *,
    threshold: float = 0.5,
) -> PairedResult:
    """McNemar over the examples both cells scored.

    Pairing on the intersection is what makes the test paired at all: comparing
    pooled means over different item sets would compare item difficulty as much
    as model quality.
    """
    shared = sorted(set(reference) & set(comparison))
    reference_values = [reference[k] for k in shared]
    comparison_values = [comparison[k] for k in shared]
    _, only_ref, only_cmp, _ = discordant_counts(
        reference_values, comparison_values, threshold=threshold
    )
    return PairedResult(
        label=label,
        n_pairs=len(shared),
        reference_mean=_mean(reference_values),
        comparison_mean=_mean(comparison_values),
        only_reference_correct=only_ref,
        only_comparison_correct=only_cmp,
        p_value=mcnemar_exact(only_ref, only_cmp),
    )


def with_holm(results: Sequence[PairedResult]) -> list[PairedResult]:
    """Holm-Bonferroni across a family of comparisons.

    Applied when one reference is compared against several rungs at once. It is
    NOT valid to then combine those corrected p-values into a single claim:
    they share items and correlated models.
    """
    if not results:
        return []
    corrected = holm_bonferroni([r.p_value for r in results])
    return [
        r.model_copy(update={"p_value_holm": p}) for r, p in zip(results, corrected, strict=True)
    ]


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def load_example_metadata(
    benchmark_id: str, datasets_root: Path = Path("datasets")
) -> dict[str, dict[str, Any]]:
    """Slice keys (difficulty, category, ...) for a prepared benchmark.

    They live in the dataset rather than the run, so any slicing of a ladder
    board has to join back to it.
    """
    path = datasets_root / "prepared" / benchmark_id / "examples.jsonl"
    if not path.exists():
        return {}
    metadata: dict[str, dict[str, Any]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        metadata[row["id"]] = {
            "metadata": row.get("metadata") or {},
            "expected": row.get("expected") or {},
        }
    return metadata


def slice_means(
    pooled: dict[str, float],
    example_metadata: dict[str, dict[str, Any]],
    key: str,
) -> dict[str, tuple[float, int]]:
    """Mean and n per value of a metadata key, e.g. LiveCodeBench difficulty.

    A slice moves by ~10 points on these subsets, so slices are for describing
    a mechanism, never for making a call.
    """
    groups: dict[str, list[float]] = {}
    for example_id, value in pooled.items():
        meta = (example_metadata.get(example_id) or {}).get("metadata") or {}
        group = meta.get(key)
        if group is None:
            continue
        groups.setdefault(str(group), []).append(value)
    return {name: (_mean(values), len(values)) for name, values in sorted(groups.items())}
