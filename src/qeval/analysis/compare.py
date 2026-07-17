"""Paired comparison of a metric across one condition dimension.

Given long-format rows (qeval.exports.long_format), a metric, a dimension (e.g.
``weight_quant``) and a reference value, pair every other value against the
reference by ``pairing_id`` (same example/repetition/seed) and report the mean
delta with a bootstrap CI, an effect size, and — for binary metrics — a McNemar
p-value with Holm–Bonferroni correction across the comparisons.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.bootstrap import ConfidenceInterval, bootstrap_ci
from qeval.analysis.effects import cohens_d_paired, cohens_h, holm_bonferroni
from qeval.analysis.mcnemar import discordant_counts, mcnemar_exact
from qeval.errors import ConfigError


class PairedComparison(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison_value: str
    n_pairs: int
    reference_mean: float
    comparison_mean: float
    mean_delta: float
    delta_ci: ConfidenceInterval
    is_binary: bool
    effect_size_name: str
    effect_size: float | None
    mcnemar_p: float | None
    mcnemar_p_holm: float | None


class ComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    dimension: str
    reference_value: str
    comparisons: list[PairedComparison]


def _looks_binary(values: Sequence[float]) -> bool:
    return all(v in (0.0, 1.0) for v in values)


def _paired_values(
    rows: list[dict[str, Any]], metric: str, dimension: str, reference_value: str
) -> dict[str, tuple[list[float], list[float]]]:
    """Return {comparison_value: (reference_values, comparison_values)} paired by
    pairing_id where both the reference and that comparison value are present."""
    # pairing_id -> dimension_value -> metric value
    by_pairing: dict[str, dict[str, float]] = defaultdict(dict)
    values_seen = set()
    for r in rows:
        if r.get("metric") != metric or r.get("value") is None:
            continue
        dim_value = r.get(dimension)
        if dim_value is None:
            continue
        by_pairing[r["pairing_id"]][str(dim_value)] = float(r["value"])
        values_seen.add(str(dim_value))

    if reference_value not in values_seen:
        raise ConfigError(
            f"reference value '{reference_value}' not found for dimension '{dimension}'; "
            f"available: {sorted(values_seen)}"
        )

    out: dict[str, tuple[list[float], list[float]]] = {
        v: ([], []) for v in values_seen if v != reference_value
    }
    for cells in by_pairing.values():
        if reference_value not in cells:
            continue
        ref_val = cells[reference_value]
        for comp_value, (ref_list, comp_list) in out.items():
            if comp_value in cells:
                ref_list.append(ref_val)
                comp_list.append(cells[comp_value])
    return out


def compare_metric(
    rows: list[dict[str, Any]],
    *,
    metric: str,
    dimension: str,
    reference_value: str,
    seed: int = 0,
    n_resamples: int = 2000,
    alpha: float = 0.05,
) -> ComparisonReport:
    paired = _paired_values(rows, metric, dimension, reference_value)
    comparisons: list[PairedComparison] = []
    binary_pvals: list[tuple[int, float]] = []  # (index into comparisons, p)

    for comp_value in sorted(paired):
        ref_list, comp_list = paired[comp_value]
        if not ref_list:
            continue
        deltas = [c - r for r, c in zip(ref_list, comp_list, strict=True)]
        is_binary = _looks_binary(ref_list) and _looks_binary(comp_list)
        ref_mean = math.fsum(ref_list) / len(ref_list)
        comp_mean = math.fsum(comp_list) / len(comp_list)
        ci = bootstrap_ci(deltas, seed=seed, n_resamples=n_resamples, alpha=alpha)

        p: float | None
        effect: float | None
        if is_binary:
            _, only_ref, only_cmp, _ = discordant_counts(ref_list, comp_list)
            p = mcnemar_exact(only_ref, only_cmp)
            effect_name, effect = "cohens_h", cohens_h(comp_mean, ref_mean)
        else:
            p = None
            effect_name, effect = "cohens_d_paired", cohens_d_paired(deltas)

        comparisons.append(
            PairedComparison(
                comparison_value=comp_value,
                n_pairs=len(deltas),
                reference_mean=ref_mean,
                comparison_mean=comp_mean,
                mean_delta=math.fsum(deltas) / len(deltas),
                delta_ci=ci,
                is_binary=is_binary,
                effect_size_name=effect_name,
                effect_size=effect,
                mcnemar_p=p,
                mcnemar_p_holm=None,
            )
        )
        if p is not None:
            binary_pvals.append((len(comparisons) - 1, p))

    # Holm–Bonferroni across the binary comparisons only.
    if binary_pvals:
        adjusted = holm_bonferroni([p for _, p in binary_pvals])
        for (idx, _), adj in zip(binary_pvals, adjusted, strict=True):
            comparisons[idx] = comparisons[idx].model_copy(update={"mcnemar_p_holm": adj})

    return ComparisonReport(
        metric=metric,
        dimension=dimension,
        reference_value=reference_value,
        comparisons=comparisons,
    )
