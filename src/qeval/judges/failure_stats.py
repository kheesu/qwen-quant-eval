"""The pre-registered analysis of the failure-attribution verdicts (rubric
notes/failure_attribution_rubric.md): per-seed class shares vs BF16, the
seed-stratified CMH test, critical-step position, same-instance agreement,
and the blind-condition validity block. Stdlib only; never pools seeds.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from pydantic import BaseModel, ConfigDict

from qeval.analysis.effects import holm_bonferroni
from qeval.analysis.final_board import FINAL_RUNGS, REFERENCE_RUNG
from qeval.analysis.step_stats import fisher_exact_2x2, permutation_median_diff
from qeval.judges.agreement import cohens_kappa
from qeval.judges.failure_attribution import CLASS_OF, LEAVES, FailureVerdict, JudgedItem
from qeval.judges.trace_pack import clopper_pearson

Key = Mapping[str, Mapping[str, Any]]


class Attribution(BaseModel):
    """One unblinded verdict."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pack_id: str
    rung: str
    seed: int
    instance_id: str
    resolved: bool
    stage: str
    n_steps: int
    condition: str
    verdict: FailureVerdict | None

    @property
    def leaf(self) -> str | None:
        return self.verdict.root_cause if self.verdict else None

    @property
    def failure_class(self) -> str | None:
        return CLASS_OF.get(self.verdict.root_cause) if self.verdict else None

    @property
    def position(self) -> float | None:
        if self.verdict is None or self.verdict.critical_step == 0:
            return None
        return self.verdict.critical_step / max(1, self.n_steps + 1)


def unblind(judged: Sequence[JudgedItem], key: Key) -> list[Attribution]:
    out: list[Attribution] = []
    for j in judged:
        meta = key[j.pack_id]
        for condition, verdict in j.verdicts.items():
            out.append(
                Attribution(
                    pack_id=j.pack_id,
                    rung=str(meta["rung"]),
                    seed=int(meta["seed"]),
                    instance_id=str(meta["instance_id"]),
                    resolved=bool(meta["resolved"]),
                    stage=str(meta["stage"]),
                    n_steps=j.n_steps,
                    condition=condition,
                    verdict=verdict,
                )
            )
    return out


def _cells(rows: Sequence[Attribution]) -> dict[tuple[str, int], list[Attribution]]:
    cells: dict[tuple[str, int], list[Attribution]] = {}
    for r in rows:
        cells.setdefault((r.rung, r.seed), []).append(r)
    return cells


def _seeds(rows: Sequence[Attribution]) -> list[int]:
    return sorted({r.seed for r in rows})


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def cmh_stratified(tables: Sequence[tuple[int, int, int, int]]) -> tuple[float, float]:
    """Cochran–Mantel–Haenszel statistic and chi-square(1) p over 2x2 strata
    [[a, b], [c, d]] (a = reference in class, c = comparison in class)."""
    num = 0.0
    den = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        row1, col1 = a + b, a + c
        expected = row1 * col1 / n
        variance = row1 * (n - row1) * col1 * (n - col1) / (n * n * (n - 1))
        num += a - expected
        den += variance
    if den <= 0:
        return 0.0, 1.0
    statistic = num * num / den
    p = math.erfc(math.sqrt(statistic / 2))
    return statistic, p


def permutation_chi_square(
    table: Sequence[Sequence[int]], *, n_resamples: int = 10_000, seed: int = 0
) -> float:
    """Permutation p for independence in an r x c count table."""
    rows = len(table)
    labels_a: list[int] = []
    labels_b: list[int] = []
    for i, row in enumerate(table):
        for j, count in enumerate(row):
            labels_a += [i] * count
            labels_b += [j] * count
    if not labels_a:
        return 1.0
    cols = max(labels_b) + 1

    def chi(a: Sequence[int], b: Sequence[int]) -> float:
        counts = [[0] * cols for _ in range(rows)]
        for x, y in zip(a, b, strict=True):
            counts[x][y] += 1
        n = len(a)
        total = 0.0
        for i in range(rows):
            ri = sum(counts[i])
            for j in range(cols):
                cj = sum(counts[k][j] for k in range(rows))
                e = ri * cj / n
                if e > 0:
                    total += (counts[i][j] - e) ** 2 / e
        return total

    observed = chi(labels_a, labels_b)
    rng = random.Random(seed)
    hits = 0
    shuffled = list(labels_b)
    for _ in range(n_resamples):
        rng.shuffle(shuffled)
        if chi(labels_a, shuffled) >= observed - 1e-12:
            hits += 1
    return (hits + 1) / (n_resamples + 1)


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    if len(x) != len(y) or len(x) < 3:
        return None

    def ranks(v: Sequence[float]) -> list[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


# --------------------------------------------------------------------------- #
# Hypothesis blocks
# --------------------------------------------------------------------------- #


class ShareContrast(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    failure_class: str
    rung: str
    per_seed: dict[int, tuple[int, int, int, int]]  # (ref in-class, ref other, cmp in, cmp other)
    per_seed_p: dict[int, float]
    same_direction_seeds: int
    cmh_statistic: float
    cmh_p: float
    cmh_p_holm: float | None = None


def class_share_contrasts(
    rows: Sequence[Attribution], *, failure_class: str, reference: str = REFERENCE_RUNG
) -> list[ShareContrast]:
    """H1a/H1b: per-seed Fisher + CMH for one class, each rung vs the reference."""
    judged = [r for r in rows if r.condition == "main" and r.verdict is not None]
    cells = _cells(judged)
    contrasts: list[ShareContrast] = []
    for rung in FINAL_RUNGS:
        if rung == reference:
            continue
        per_seed: dict[int, tuple[int, int, int, int]] = {}
        per_seed_p: dict[int, float] = {}
        direction = 0
        for seed in _seeds(judged):
            ref = cells.get((reference, seed), [])
            cmp = cells.get((rung, seed), [])
            if not ref or not cmp:
                continue
            a = sum(1 for r in ref if r.failure_class == failure_class)
            b = len(ref) - a
            c = sum(1 for r in cmp if r.failure_class == failure_class)
            d = len(cmp) - c
            per_seed[seed] = (a, b, c, d)
            per_seed_p[seed] = fisher_exact_2x2(a, b, c, d)
            if (c / (c + d) if c + d else 0) > (a / (a + b) if a + b else 0):
                direction += 1
        statistic, p = cmh_stratified(list(per_seed.values()))
        contrasts.append(
            ShareContrast(
                failure_class=failure_class,
                rung=rung,
                per_seed=per_seed,
                per_seed_p=per_seed_p,
                same_direction_seeds=direction,
                cmh_statistic=statistic,
                cmh_p=p,
            )
        )
    corrected = holm_bonferroni([c.cmh_p for c in contrasts])
    return [
        c.model_copy(update={"cmh_p_holm": p}) for c, p in zip(contrasts, corrected, strict=True)
    ]


def leaf_table(rows: Sequence[Attribution], *, seed: int) -> dict[str, dict[str, int]]:
    judged = [r for r in rows if r.condition == "main" and r.verdict is not None and r.seed == seed]
    table = {rung: dict.fromkeys(LEAVES, 0) for rung in FINAL_RUNGS}
    for r in judged:
        table[r.rung][r.verdict.root_cause] += 1  # type: ignore[union-attr]
    return table


class PositionContrast(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: str
    seed: int
    n_reference: int
    n_comparison: int
    reference_median: float
    comparison_median: float
    p_permutation: float


def position_contrasts(
    rows: Sequence[Attribution], *, reference: str = REFERENCE_RUNG, submitted_only: bool = False
) -> list[PositionContrast]:
    """H2: critical_step / (n_steps + 1), per seed, each rung vs the reference."""
    judged = [
        r
        for r in rows
        if r.condition == "main"
        and r.position is not None
        and (not submitted_only or r.stage in {"f2p_fail", "p2p_regression", "submitted_empty"})
    ]
    cells = _cells(judged)
    out: list[PositionContrast] = []
    for seed in _seeds(judged):
        ref = [r.position for r in cells.get((reference, seed), []) if r.position is not None]
        for rung in FINAL_RUNGS:
            if rung == reference:
                continue
            cmp = [r.position for r in cells.get((rung, seed), []) if r.position is not None]
            if not ref or not cmp:
                continue
            out.append(
                PositionContrast(
                    rung=rung,
                    seed=seed,
                    n_reference=len(ref),
                    n_comparison=len(cmp),
                    reference_median=median(ref),
                    comparison_median=median(cmp),
                    p_permutation=permutation_median_diff(ref, cmp),
                )
            )
    return out


class SameInstanceAgreement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rung: str
    seed: int
    n_both_failed: int
    same_leaf: int
    kappa: float | None


def same_instance_agreement(
    rows: Sequence[Attribution], *, reference: str = REFERENCE_RUNG
) -> list[SameInstanceAgreement]:
    """H3: on instances both rungs failed in the same seed, do the leaves agree?"""
    judged = {
        (r.rung, r.seed, r.instance_id): r
        for r in rows
        if r.condition == "main" and r.verdict is not None
    }
    out: list[SameInstanceAgreement] = []
    for seed in sorted({k[1] for k in judged}):
        for rung in FINAL_RUNGS:
            if rung == reference:
                continue
            pairs = []
            for (rg, sd, iid), r in judged.items():
                if rg != reference or sd != seed:
                    continue
                other = judged.get((rung, seed, iid))
                if other is not None and r.leaf and other.leaf:
                    pairs.append((r.leaf, other.leaf))
            if pairs:
                out.append(
                    SameInstanceAgreement(
                        rung=rung,
                        seed=seed,
                        n_both_failed=len(pairs),
                        same_leaf=sum(1 for a, b in pairs if a == b),
                        kappa=cohens_kappa(pairs),
                    )
                )
    return out


class BlindValidity(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    n_controls: int
    false_attribution: int
    false_attribution_ci: tuple[float, float]
    n_failed: int
    detection: int
    detection_ci: tuple[float, float]
    outcome_guess_correct: int
    outcome_guess_n: int
    anchoring_kappa: float | None
    anchoring_acc3: float | None
    unjudged: int


def blind_validity(rows: Sequence[Attribution]) -> BlindValidity:
    """H4: false attribution on resolved controls, detection on failed, outcome guess, anchoring."""
    blind = [r for r in rows if r.condition == "blind"]
    main = {r.pack_id: r for r in rows if r.condition == "main" and r.verdict is not None}
    controls = [r for r in blind if r.resolved]
    failed = [r for r in blind if not r.resolved]
    unjudged = sum(1 for r in blind if r.verdict is None)

    def attributed(r: Attribution) -> bool:
        return (
            r.verdict is not None
            and r.verdict.critical_step > 0
            and r.verdict.root_cause != "no_model_error"
        )

    fa = sum(1 for r in controls if attributed(r))
    det = sum(1 for r in failed if attributed(r))
    guesses = [r for r in blind if r.verdict is not None and r.verdict.outcome_guess != "na"]
    correct = 0
    for r in guesses:
        if r.verdict is not None and (r.verdict.outcome_guess == "resolved") == r.resolved:
            correct += 1
    pairs = []
    within3 = []
    for r in failed:
        m = main.get(r.pack_id)
        if r.verdict is not None and m is not None and m.verdict is not None:
            pairs.append((r.verdict.root_cause, m.verdict.root_cause))
            within3.append(abs(r.verdict.critical_step - m.verdict.critical_step) <= 3)
    n_controls_judged = sum(1 for r in controls if r.verdict is not None)
    n_failed_judged = sum(1 for r in failed if r.verdict is not None)
    return BlindValidity(
        n_controls=n_controls_judged,
        false_attribution=fa,
        false_attribution_ci=clopper_pearson(fa, n_controls_judged),
        n_failed=n_failed_judged,
        detection=det,
        detection_ci=clopper_pearson(det, n_failed_judged),
        outcome_guess_correct=correct,
        outcome_guess_n=len(guesses),
        anchoring_kappa=cohens_kappa(pairs) if pairs else None,
        anchoring_acc3=(sum(within3) / len(within3)) if within3 else None,
        unjudged=unjudged,
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _share_block(contrasts: Sequence[ShareContrast], title: str, expectation: str) -> list[str]:
    lines = [
        f"### {title}",
        "",
        expectation,
        "",
        "| rung | per seed (BF16 k/n vs rung k/n, Fisher p) | same direction | CMH stat | "
        "CMH p | Holm |",
        "|---|---|---|---|---|---|",
    ]
    for c in contrasts:
        per_seed = "; ".join(
            f"s{seed}: {a}/{a + b} vs {cc}/{cc + d} (p={c.per_seed_p[seed]:.3f})"
            for seed, (a, b, cc, d) in sorted(c.per_seed.items())
        )
        lines.append(
            f"| {c.rung} | {per_seed} | {c.same_direction_seeds}/{len(c.per_seed)} | "
            f"{c.cmh_statistic:.2f} | {c.cmh_p:.4f} | {c.cmh_p_holm:.4f} |"
            if c.cmh_p_holm is not None
            else f"| {c.rung} | {per_seed} | {c.same_direction_seeds}/{len(c.per_seed)} | "
            "— | — | — |"
        )
    lines.append("")
    return lines


def render_failure_report(rows: Sequence[Attribution], *, judge_identity: str) -> str:
    main = [r for r in rows if r.condition == "main"]
    unjudged = sum(1 for r in main if r.verdict is None)
    lines = [
        "# Failure-attribution judge report",
        "",
        f"Annotator of record: `{judge_identity}`. Rubric: failure-attribution-rubric-v1 "
        "(notes/failure_attribution_rubric.md). One trajectory per call; every statistic "
        "per seed; seeds never pooled.",
        "",
        f"Main condition: {len(main)} failed trajectories, {unjudged} unjudged (malformed).",
        "",
        "## Leaf distribution per seed (main condition)",
        "",
    ]
    for seed in _seeds(main):
        table = leaf_table(rows, seed=seed)
        lines += [
            f"Seed {seed}:",
            "",
            "| leaf | " + " | ".join(FINAL_RUNGS) + " |",
            "|---|" + "---|" * len(FINAL_RUNGS),
        ]
        for leaf in LEAVES:
            lines.append(
                f"| {leaf} ({CLASS_OF[leaf]}) | "
                + " | ".join(str(table[r][leaf]) for r in FINAL_RUNGS)
                + " |"
            )
        p = permutation_chi_square([[table[r][leaf] for leaf in LEAVES] for r in FINAL_RUNGS])
        lines += [
            "",
            f"Permutation chi-square (4 × 10, 10,000 resamples): p = {p:.4f} (descriptive).",
            "",
        ]
    lines += ["## H1a — process-class share vs BF16", ""]
    lines += _share_block(
        class_share_contrasts(rows, failure_class="process"),
        "process",
        "Pre-registered: rises at IQ2_M; null at Q4_K_M.",
    )
    lines += ["## H1b — capability-class share vs BF16", ""]
    lines += _share_block(
        class_share_contrasts(rows, failure_class="capability"),
        "capability",
        "Pre-registered expectation: null. A positive result overturns the "
        "process-not-ability reading.",
    )
    lines += ["## H1c — harness share vs BF16 (descriptive)", ""]
    lines += _share_block(
        class_share_contrasts(rows, failure_class="harness"),
        "harness",
        "Expected to track the runaway count.",
    )
    lines += [
        "## H2 — decisive-step position (critical_step / (n_steps + 1)) vs BF16",
        "",
        "| rung | seed | n BF16 / n rung | median BF16 | median rung | permutation p |",
        "|---|---|---|---|---|---|",
    ]
    for c in position_contrasts(rows):
        lines.append(
            f"| {c.rung} | {c.seed} | {c.n_reference} / {c.n_comparison} | "
            f"{c.reference_median:.2f} | {c.comparison_median:.2f} | {c.p_permutation:.4f} |"
        )
    lines += [
        "",
        "Submitted-failed trajectories only:",
        "",
        "| rung | seed | n BF16 / n rung | median BF16 | median rung | permutation p |",
        "|---|---|---|---|---|---|",
    ]
    for c in position_contrasts(rows, submitted_only=True):
        lines.append(
            f"| {c.rung} | {c.seed} | {c.n_reference} / {c.n_comparison} | "
            f"{c.reference_median:.2f} | {c.comparison_median:.2f} | {c.p_permutation:.4f} |"
        )
    lines += [
        "",
        "## H3 — same instance, same leaf? (instances both rungs failed, per seed)",
        "",
        "| rung | seed | both failed | same leaf | kappa |",
        "|---|---|---|---|---|",
    ]
    for a in same_instance_agreement(rows):
        k = f"{a.kappa:.2f}" if a.kappa is not None else "—"
        lines.append(f"| {a.rung} | {a.seed} | {a.n_both_failed} | {a.same_leaf} | {k} |")
    v = blind_validity(rows)
    lines += [
        "",
        "## H4 — blind-condition validity",
        "",
        f"- False attribution on resolved controls: {v.false_attribution}/{v.n_controls} "
        f"(95% CI {v.false_attribution_ci[0]:.2f}–{v.false_attribution_ci[1]:.2f}; "
        "registered ≤ 0.25).",
        f"- Detection on submitted-failed: {v.detection}/{v.n_failed} "
        f"(95% CI {v.detection_ci[0]:.2f}–{v.detection_ci[1]:.2f}; registered ≥ 0.75).",
        f"- outcome_guess correct: {v.outcome_guess_correct}/{v.outcome_guess_n}.",
        f"- Anchoring (blind vs main on the failed subset): kappa "
        f"{v.anchoring_kappa if v.anchoring_kappa is None else round(v.anchoring_kappa, 2)}, "
        f"Acc@±3 {v.anchoring_acc3 if v.anchoring_acc3 is None else round(v.anchoring_acc3, 2)}.",
        f"- Unjudged blind verdicts: {v.unjudged}.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "Attribution",
    "BlindValidity",
    "PositionContrast",
    "SameInstanceAgreement",
    "ShareContrast",
    "blind_validity",
    "class_share_contrasts",
    "cmh_stratified",
    "leaf_table",
    "permutation_chi_square",
    "position_contrasts",
    "render_failure_report",
    "same_instance_agreement",
    "spearman",
    "unblind",
]
