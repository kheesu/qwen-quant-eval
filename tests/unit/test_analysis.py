"""Hand-computed checks for the analysis primitives and an end-to-end compare."""

from __future__ import annotations

from qeval.analysis.bootstrap import bootstrap_ci
from qeval.analysis.compare import compare_metric
from qeval.analysis.effects import cohens_d_paired, cohens_h, holm_bonferroni
from qeval.analysis.mcnemar import discordant_counts, mcnemar_exact
from qeval.analysis.variance import seed_variance


def test_bootstrap_ci_is_seeded_and_brackets_point() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    ci1 = bootstrap_ci(values, seed=42, n_resamples=500)
    ci2 = bootstrap_ci(values, seed=42, n_resamples=500)
    assert ci1 == ci2  # deterministic
    assert ci1.point == 3.0
    assert ci1.low <= ci1.point <= ci1.high


def test_mcnemar_exact_hand_values() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    # b=5,c=0: two-sided = 2 * 0.5^5 = 0.0625.
    assert abs(mcnemar_exact(5, 0) - 0.0625) < 1e-12
    # symmetric discordant -> p=1.0.
    assert mcnemar_exact(3, 3) == 1.0


def test_discordant_counts() -> None:
    both, only_ref, only_cmp, neither = discordant_counts(
        [1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]
    )
    assert (both, only_ref, only_cmp, neither) == (1, 1, 1, 1)


def test_cohens_effects() -> None:
    # d = mean/sd; deltas [2,2,2] have sd 0 -> None (guard).
    assert cohens_d_paired([2.0, 2.0, 2.0]) is None
    assert cohens_d_paired([1.0]) is None
    d = cohens_d_paired([1.0, 2.0, 3.0])
    assert d is not None and d > 0
    # cohens_h(0.5, 0.5) == 0.
    assert abs(cohens_h(0.5, 0.5)) < 1e-12


def test_holm_bonferroni_monotone_and_capped() -> None:
    adj = holm_bonferroni([0.01, 0.04, 0.03])
    # smallest * 3, next * 2, next * 1, enforced monotone.
    assert adj[0] == 0.03
    assert all(0.0 <= a <= 1.0 for a in adj)
    assert holm_bonferroni([0.5, 0.6]) == [1.0, 1.0]


def test_seed_variance() -> None:
    report = seed_variance({"1": [0.0, 1.0], "2": [1.0, 1.0]})
    assert report.n_seeds == 2
    assert report.per_seed_mean == {"1": 0.5, "2": 1.0}
    assert report.grand_mean == 0.75


def _row(pairing: str, dim_value: str, value: float, metric: str = "acc") -> dict:
    return {
        "metric": metric,
        "value": value,
        "pairing_id": pairing,
        "weight_quant": dim_value,
        "sampling_seed": 1,
    }


def test_compare_metric_binary_end_to_end() -> None:
    # 4 examples; bf16 gets 4/4, q4 gets 2/4 (the 2 it misses were bf16-correct).
    rows = []
    outcomes = {
        "e1": (1.0, 1.0),
        "e2": (1.0, 1.0),
        "e3": (1.0, 0.0),
        "e4": (1.0, 0.0),
    }
    for ex, (bf16, q4) in outcomes.items():
        rows.append(_row(ex, "bf16", bf16))
        rows.append(_row(ex, "q4", q4))
    report = compare_metric(rows, metric="acc", dimension="weight_quant", reference_value="bf16")
    assert len(report.comparisons) == 1
    cmp = report.comparisons[0]
    assert cmp.comparison_value == "q4"
    assert cmp.n_pairs == 4
    assert cmp.reference_mean == 1.0
    assert cmp.comparison_mean == 0.5
    assert cmp.mean_delta == -0.5
    assert cmp.is_binary
    # discordant: only_ref=2, only_cmp=0 -> McNemar 2*0.5^2 = 0.5.
    assert cmp.mcnemar_p is not None and abs(cmp.mcnemar_p - 0.5) < 1e-12
    assert cmp.mcnemar_p_holm is not None
