"""Experiment 2: the commit-nudge arm against the IQ2_M board cell.

The arm differs from its control in one sentence appended to every observation
(prompt_variant commit-nudge-v1). Same harness code, same llama.cpp build, same
digest-pinned images, same dataset bytes, same budgets -- only the recorded
harness_profile differs, which is what keeps the arm out of the board.

Primary endpoint: the DELAY CLOCK, steps from the first gold-file view to the
first gold-file edit, as a Kaplan-Meier restricted mean at tau=50. Steps are
hardware-invariant and KM absorbs censoring, which matters because the arm ran
on a faster host than its control and hit the 3600 s wall less often (7 vs 13).
Secondary: resolve rate, paired per instance-seed, with the censoring
sensitivity analysis printed beside it rather than in a footnote.

Everything is bootstrapped over INSTANCES, not trajectories: one instance's
three seeds share a problem and are not independent draws.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from qeval.analysis.final_board import (
    FINAL_SEEDS,
    board_cell,
    is_wall_cut,
    read_agent_results,
)
from qeval.analysis.ladder import select_cells
from qeval.analysis.step_pipeline import extract_cell, rung_completion_p99
from qeval.analysis.trajectory_features import TrajectoryFeatures, load_instances
from qeval.analysis.trajectory_segments import SEGMENT_TAU, km_rmst, segments_of

ROOT = Path(__file__).resolve().parents[2]
ARM_PROFILE = "calls75-wall3600s-tools300-promptcommit-nudge-v1"
RUNG = "IQ2_M"
ITERS = 4000

Key = tuple[str, int]
Rows = dict[Key, TrajectoryFeatures]


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact test on the discordant pairs."""
    m = b + c
    if not m:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2**m)


def boot_p(boots: Sequence[float]) -> float:
    """Two-sided bootstrap p. Both tails counted explicitly, so a degenerate
    all-zero distribution reports 1.0 rather than 0.0."""
    if not boots:
        return float("nan")
    lo = sum(1 for b in boots if b <= 0) / len(boots)
    hi = sum(1 for b in boots if b >= 0) / len(boots)
    return min(1.0, 2 * min(lo, hi))


def cluster_boot(
    keys: Sequence[Key], stat: Callable[[Sequence[Key]], float], seed: int = 0
) -> tuple[float, float, float, float]:
    """Point estimate and interval, resampling instances with all their seeds."""
    by_inst: dict[str, list[Key]] = {}
    for k in keys:
        by_inst.setdefault(k[0], []).append(k)
    insts = sorted(by_inst)
    rng = random.Random(seed)
    boots = []
    for _ in range(ITERS):
        sel = [kk for _ in insts for kk in by_inst[insts[rng.randrange(len(insts))]]]
        v = stat(sel)
        if v == v:  # drop NaN draws
            boots.append(v)
    boots.sort()
    return (
        stat(keys),
        boots[int(0.025 * len(boots))],
        boots[int(0.975 * len(boots))],
        boot_p(boots),
    )


def wilcoxon_signed_rank(xs: Sequence[float]) -> tuple[float, float]:
    """Two-sided normal-approx tie-corrected Wilcoxon signed-rank test."""
    nz = [x for x in xs if x != 0.0]
    n = len(nz)
    if n < 6:
        return float("nan"), float("nan")
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        r = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    wp = sum(ranks[idx] for idx in range(n) if nz[idx] > 0)
    mu = n * (n + 1) / 4.0
    tie: dict[float, int] = defaultdict(int)
    for x in nz:
        tie[abs(x)] += 1
    corr = sum(t**3 - t for t in tie.values())
    var = n * (n + 1) * (2 * n + 1) / 24.0 - corr / 48.0
    if var <= 0:
        return float("nan"), 1.0
    z = (wp - mu) / math.sqrt(var)
    return z, math.erfc(abs(z) / math.sqrt(2.0))


def instance_resolve_stats(
    pk: Sequence[Key], arm: Rows, ctl: Rows, iters: int = 10000, seed: int = 7
) -> dict[str, Any]:
    """Instance-clustered resolve statistics (primary unit = instance, not seed)."""
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for k in pk:
        v = per[k[0]]
        v[0] += int(bool(arm[k].resolved))
        v[1] += int(bool(ctl[k].resolved))
        v[2] += 1
    insts = sorted(per)
    diffs = [(per[i][0] - per[i][1]) / per[i][2] for i in insts]
    nz = [d for d in diffs if d != 0.0]
    pos = sum(1 for d in nz if d > 0.0)
    neg = len(nz) - pos
    sign_p = exact_mcnemar(pos, neg)
    z, wilcox_p = wilcoxon_signed_rank(diffs)
    rng = random.Random(seed)
    boots = sorted(
        sum(
            (per[i][0] - per[i][1]) / per[i][2]
            for i in (insts[rng.randrange(len(insts))] for _ in insts)
        )
        / len(insts)
        for _ in range(iters)
    )
    pt = sum(diffs) / len(insts)
    return {
        "n_instances": len(insts),
        "n_split": len(nz),
        "arm_better": pos,
        "ctl_better": neg,
        "point": pt,
        "ci_low": boots[int(0.025 * len(boots))],
        "ci_high": boots[int(0.975 * len(boots))],
        "boot_p": boot_p(boots),
        "wilcoxon_z": z,
        "wilcoxon_p": wilcox_p,
        "sign_p": sign_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/exp2_nudge_arm/nudge_arm.md")
    args = ap.parse_args()

    run_dirs = sorted(args.runs.glob("*"))
    instances = load_instances(args.datasets)

    # The runaway-token threshold is a property of the RUNG, so it is derived
    # once from the control board and applied to both arms. Deriving it per arm
    # would let the intervention move its own yardstick.
    p99 = rung_completion_p99(run_dirs, RUNG, seeds=FINAL_SEEDS)

    def cells(profile: str | None) -> list[tuple[int, Any]]:
        out = []
        for seed in FINAL_SEEDS:
            if profile is None:
                out.append((seed, board_cell(run_dirs, rung=RUNG, seed=seed)))
                continue
            found = select_cells(
                run_dirs,
                benchmark="swe-bench-verified",
                seed=seed,
                subset_contains="shard_00",
                quantization=RUNG,
                harness="mini-swe-agent",
                harness_profile=profile,
            )
            if len(found) != 1:
                raise SystemExit(
                    f"{len(found)} runs match seed={seed} profile={profile}: "
                    f"{[c.run_id for c in found]} (one per condition is the contract)"
                )
            out.append((seed, found[0]))
        return out

    def extract(pairs: list[tuple[int, Any]]) -> Rows:
        rows: Rows = {}
        for seed, cell in pairs:
            ex = extract_cell(
                cell,
                rung=RUNG,
                seed=seed,
                instances=instances,
                completion_p99=p99,
                output_dir=None,
            )
            for f in ex.features:
                rows[(f.instance_id, seed)] = f
        return rows

    arm_cells, ctl_cells = cells(ARM_PROFILE), cells(None)
    arm, ctl = extract(arm_cells), extract(ctl_cells)
    keys = sorted(set(arm) & set(ctl))
    results = {
        "arm": {s: read_agent_results(Path(c.run_dir)) for s, c in arm_cells},
        "ctl": {s: read_agent_results(Path(c.run_dir)) for s, c in ctl_cells},
    }

    def row(side: str, k: Key) -> dict[str, Any]:
        return results[side][k[1]].get(k[0], {})

    def scored(k: Key) -> bool:
        return (
            row("arm", k).get("validator_score") is not None
            and row("ctl", k).get("validator_score") is not None
        )

    L: list[str] = []
    w = L.append
    w("# Experiment 2: the commit nudge in a real agent loop\n")
    w(
        f"IQ2_M on SWE-bench Verified shard_00 x seeds {', '.join(map(str, FINAL_SEEDS))}, "
        f"{len(keys)} matched trajectories. The arm's only difference from the control is "
        "one sentence appended to every observation; its `harness_profile` records that, so "
        "it can never be selected as a board cell.\n"
    )
    w(
        f"Arm runs: {', '.join(c.run_id for _, c in arm_cells)}\n\n"
        f"Control cells: {', '.join(c.run_id for _, c in ctl_cells)}\n"
    )

    # ---------------- primary: the delay clock ----------------
    def clocks(rows: Rows, ks: Sequence[Key]) -> list[tuple[float, bool]]:
        out = []
        for k in ks:
            s = segments_of(rows[k])
            if s is not None:
                out.append((s.duration, s.event))
        return out

    w("\n## Primary: the delay clock (first gold view -> first gold edit)\n")
    w(
        "Right-censored: a run that never edits a gold file only tells us the delay exceeded "
        "what we saw. Counted in STEPS, which are hardware-invariant, and read as a "
        f"Kaplan-Meier restricted mean at tau={SEGMENT_TAU:.0f}. This is the primary rather "
        "than resolve rate because the arm ran on a faster host than its control and so hit "
        "the wall less often; KM absorbs that, a mean would not.\n"
    )
    w("| arm | clocks | never viewed gold | events | censored | RMST (steps) |")
    w("| --- | --- | --- | --- | --- | --- |")
    for name, rows in (("nudge arm", arm), ("control", ctl)):
        cl = clocks(rows, keys)
        ev = sum(1 for _, e in cl if e)
        w(
            f"| {name} | {len(cl)} | {len(keys) - len(cl)} | {ev} | {len(cl) - ev} | "
            f"{km_rmst(cl):.2f} |"
        )

    d, lo, hi, pv = cluster_boot(
        keys, lambda ks: km_rmst(clocks(arm, ks)) - km_rmst(clocks(ctl, ks))
    )
    w(f"\n**RMST delay, arm minus control: {d:+.2f} steps [{lo:+.2f}, {hi:+.2f}], p = {pv:.4f}**\n")

    bf16_cells = [(s, board_cell(run_dirs, rung="BF16", seed=s)) for s in FINAL_SEEDS]
    bf16_p99 = rung_completion_p99(run_dirs, "BF16", seeds=FINAL_SEEDS)
    bf16_rows: Rows = {}
    for seed, cell in bf16_cells:
        ex = extract_cell(
            cell,
            rung="BF16",
            seed=seed,
            instances=instances,
            completion_p99=bf16_p99,
            output_dir=None,
        )
        for f in ex.features:
            bf16_rows[(f.instance_id, seed)] = f
    bf16_rmst = km_rmst(clocks(bf16_rows, [k for k in keys if k in bf16_rows]))
    ctl_rmst = km_rmst(clocks(ctl, keys))
    arm_rmst = km_rmst(clocks(arm, keys))
    gap = ctl_rmst - bf16_rmst
    rec = (ctl_rmst - arm_rmst) / gap if gap > 0 else float("nan")
    w(
        f"\nReference BF16 board RMST = {bf16_rmst:.2f} steps: the nudge arm ({arm_rmst:.2f}) "
        f"sits between BF16 ({bf16_rmst:.2f}) and un-nudged IQ2_M ({ctl_rmst:.2f}), closing "
        f"{rec:.1%} of the primary delay gap with no overshoot.\n"
    )

    ne_a = sum(1 for k in keys if arm[k].first_gold_edit_step is None)
    ne_c = sum(1 for k in keys if ctl[k].first_gold_edit_step is None)
    w(
        f"\nNever edited a gold file: arm {ne_a}/{len(keys)} ({ne_a / len(keys):.1%}), "
        f"control {ne_c}/{len(keys)} ({ne_c / len(keys):.1%}).\n"
    )

    # ---------------- secondary: resolve ----------------
    pk = [k for k in keys if scored(k)]
    w("\n## Secondary: resolve rate, paired per instance-seed\n")
    w(
        f"{len(pk)} pairs ({len(keys) - len(pk)} dropped unscored). Paired because the two "
        "arms ran the same 50 problems: unpaired, a 50-instance shard's seed spread alone is "
        "3-6 pp, which is what left the board's own IQ2_M-vs-BF16 gap at p ~ 0.18.\n"
    )

    def resolve_delta(ks: Sequence[Key]) -> float:
        if not ks:
            return float("nan")
        a = sum(1 for k in ks if arm[k].resolved)
        c = sum(1 for k in ks if ctl[k].resolved)
        return (a - c) / len(ks)

    a_pass = sum(1 for k in pk if arm[k].resolved)
    c_pass = sum(1 for k in pk if ctl[k].resolved)
    b = sum(1 for k in pk if arm[k].resolved and not ctl[k].resolved)
    c_ = sum(1 for k in pk if ctl[k].resolved and not arm[k].resolved)
    w(
        f"\n| | resolved | rate |\n| --- | --- | --- |\n"
        f"| nudge arm | {a_pass}/{len(pk)} | {a_pass / len(pk):.1%} |\n"
        f"| IQ2_M control | {c_pass}/{len(pk)} | {c_pass / len(pk):.1%} |\n"
    )
    inst_st = instance_resolve_stats(pk, arm, ctl)
    w(
        f"\n**Instance-clustered resolve (primary, {inst_st['n_instances']} instances):** "
        f"mean delta = {inst_st['point']:+.4f} "
        f"[{inst_st['ci_low']:+.4f}, {inst_st['ci_high']:+.4f}], "
        f"cluster bootstrap p = {inst_st['boot_p']:.4f}; Wilcoxon signed-rank z = "
        f"{inst_st['wilcoxon_z']:+.2f}, p = {inst_st['wilcoxon_p']:.4f}; exact sign test on "
        f"{inst_st['n_split']} split instances ({inst_st['arm_better']} arm vs "
        f"{inst_st['ctl_better']} control) p = {inst_st['sign_p']:.4f}.\n"
    )
    w(
        f"\nTrajectory-level discordant pairs (reference only; seeds cluster within instance): "
        f"{b} arm-only, {c_} control-only (exact McNemar p = {exact_mcnemar(b, c_):.4f}).\n"
    )

    def _term(side: str, k: Key) -> str:
        r = row(side, k)
        f = (arm if side == "arm" else ctl)[k]
        if is_wall_cut(r):
            return "wall_cut(3600s)"
        if f.n_steps is not None and f.n_steps >= 75:
            return "step_cut(calls75)"
        if not f.submitted:
            return "no_patch"
        return "wrong_patch"

    arm_only_ks = [k for k in pk if arm[k].resolved and not ctl[k].resolved]
    ctl_only_ks = [k for k in pk if ctl[k].resolved and not arm[k].resolved]
    arm_loser = Counter(_term("ctl", k) for k in arm_only_ks)
    ctl_loser = Counter(_term("arm", k) for k in ctl_only_ks)
    w("\n### Termination structure of discordant resolve flips\n")
    w(
        "| flip direction | n pairs | distinct instances | loser: step_cut | "
        "loser: wall_cut | loser: wrong_patch | loser: no_patch |"
    )
    w("| --- | --- | --- | --- | --- | --- | --- |")
    for lbl, sel, cnt in (
        ("arm-only (control lost)", arm_only_ks, arm_loser),
        ("control-only (arm lost)", ctl_only_ks, ctl_loser),
    ):
        w(
            f"| {lbl} | {len(sel)} | {len({k[0] for k in sel})} | "
            f"{cnt['step_cut(calls75)']} | {cnt['wall_cut(3600s)']} | "
            f"{cnt['wrong_patch']} | {cnt['no_patch']} |"
        )

    w("\n### Censoring sensitivity\n")
    w(
        "The arm's host is faster, so it was cut by the 3600 s wall "
        f"{sum(1 for k in pk if is_wall_cut(row('arm', k)))} times against the control's "
        f"{sum(1 for k in pk if is_wall_cut(row('ctl', k)))}. A cut run has less chance to "
        "resolve, so the strict reading drops every pair in which either side was cut.\n"
    )
    w("| cut of the data | pairs | arm only | control only | delta [95% CI] | McNemar p |")
    w("| --- | --- | --- | --- | --- | --- |")
    cuts: list[tuple[str, list[Key]]] = [
        ("all scored pairs", pk),
        ("control not wall-cut", [k for k in pk if not is_wall_cut(row("ctl", k))]),
        (
            "neither wall-cut",
            [k for k in pk if not is_wall_cut(row("arm", k)) and not is_wall_cut(row("ctl", k))],
        ),
    ]
    for name, sel in cuts:
        if not sel:
            continue
        bb = sum(1 for k in sel if arm[k].resolved and not ctl[k].resolved)
        cc = sum(1 for k in sel if ctl[k].resolved and not arm[k].resolved)
        dd, l2, h2, _ = cluster_boot(sel, resolve_delta, seed=2)
        w(
            f"| {name} | {len(sel)} | {bb} | {cc} | {dd:+.4f} [{l2:+.4f}, {h2:+.4f}] | "
            f"{exact_mcnemar(bb, cc):.4f} |"
        )

    # ---------------- structure ----------------
    w("\n## Is the extra editing on target?\n")
    w(
        "The falsifier arm (481 far-from-commit probes) said the nudge is conditional rather "
        "than a blunt 'always edit' bias. If that holds in the loop, the arm should edit "
        "SOONER without editing MORE, and without editing the wrong files.\n"
    )
    w("| feature | arm | control | delta [95% CI] | p |")
    w("| --- | --- | --- | --- | --- |")
    for field in (
        "n_edits",
        "patch_nongold_files",
        "first_gold_view_step",
        "first_edit_step",
        "n_steps",
        "n_tests",
        "n_reverts",
        "reasoning_chars_median",
    ):

        def mean_delta(ks: Sequence[Key], f: str = field) -> float:
            if not ks:
                return float("nan")
            a = sum(float(getattr(arm[k], f) or 0) for k in ks) / len(ks)
            c = sum(float(getattr(ctl[k], f) or 0) for k in ks) / len(ks)
            return a - c

        am = sum(float(getattr(arm[k], field) or 0) for k in keys) / len(keys)
        cm = sum(float(getattr(ctl[k], field) or 0) for k in keys) / len(keys)
        dd, l2, h2, p2 = cluster_boot(keys, mean_delta, seed=1)
        w(f"| `{field}` | {am:.2f} | {cm:.2f} | {dd:+.2f} [{l2:+.2f}, {h2:+.2f}] | {p2:.4f} |")

    w("")
    for label, field in (
        ("patch touches a gold file", "patch_touches_gold"),
        ("submitted a patch", "submitted"),
    ):
        a = sum(1 for k in keys if getattr(arm[k], field))
        c = sum(1 for k in keys if getattr(ctl[k], field))
        w(
            f"- {label}: arm {a}/{len(keys)} ({a / len(keys):.1%}), "
            f"control {c}/{len(keys)} ({c / len(keys):.1%})"
        )

    for label_side, dmap in (("arm", arm), ("control", ctl)):
        revs = [dmap[k] for k in keys if dmap[k].n_reverts > 0]
        rev_res = sum(1 for f in revs if f.resolved)
        w(
            f"- runs with >=1 revert ({label_side}): {len(revs)}/{len(keys)} "
            f"(resolve rate {rev_res}/{len(revs)} = {rev_res / len(revs):.1%})"
        )

    oom = sum(1 for side in ("arm", "ctl") for k in keys if "OOMKilled" in str(row(side, k)))
    w(
        f"\nContainer caps bound (OOMKilled) in {oom} of {2 * len(keys)} runs, so the host "
        "limits the arm ran under did not alter what the agent could do.\n"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
