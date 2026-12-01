"""Score the pre-registered held-out Experiment 2 replication on shard_01.

Compares same-host IQ2_M control (``calls75-wall3600s-tools300``) against frozen
``commit-nudge-v1`` (``calls75-wall3600s-tools300-promptcommit-nudge-v1``) on
SWE-bench Verified ``shard_01`` (50 unseen instances), plus an optional pooled
100-instance synthesis combining ``shard_00`` + ``shard_01``.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from score_nudge_arm import (  # noqa: E402
    ARM_PROFILE,
    Key,
    Rows,
    cluster_boot,
    exact_mcnemar,
    instance_resolve_stats,
)

from qeval.analysis.final_board import (  # noqa: E402
    FINAL_SEEDS,
    board_cell,
    is_wall_cut,
    read_agent_results,
)
from qeval.analysis.ladder import select_cells  # noqa: E402
from qeval.analysis.step_pipeline import extract_cell, rung_completion_p99  # noqa: E402
from qeval.analysis.trajectory_features import load_instances  # noqa: E402
from qeval.analysis.trajectory_segments import km_rmst, segments_of  # noqa: E402

CTL_PROFILE = "calls75-wall3600s-tools300"
RUNG = "IQ2_M"


def _clocks(rows: Rows, ks: Sequence[Key]) -> list[tuple[float, bool]]:
    out = []
    for k in ks:
        s = segments_of(rows[k])
        if s is not None:
            out.append((s.duration, s.event))
    return out


def _score_block(
    title: str,
    arm: Rows,
    ctl: Rows,
    arm_res: dict[tuple[str, int], dict[str, Any]],
    ctl_res: dict[tuple[str, int], dict[str, Any]],
) -> list[str]:
    keys = sorted(set(arm) & set(ctl))
    L: list[str] = [
        f"## {title} ({len(keys)} matched trajectories, {len({k[0] for k in keys})} instances)\n"
    ]
    w = L.append

    # Primary: RMST delay
    w("### Primary: Delay clock RMST (tau=50 steps)\n")
    w("| arm | clocks | never viewed | events | censored | RMST (steps) |")
    w("| --- | --- | --- | --- | --- | --- |")
    for name, rows in (("nudge arm", arm), ("control", ctl)):
        cl = _clocks(rows, keys)
        ev = sum(1 for _, e in cl if e)
        w(
            f"| {name} | {len(cl)} | {len(keys) - len(cl)} | {ev} | "
            f"{len(cl) - ev} | {km_rmst(cl):.2f} |"
        )
    d, lo, hi, pv = cluster_boot(
        keys, lambda ks: km_rmst(_clocks(arm, ks)) - km_rmst(_clocks(ctl, ks))
    )
    w(f"\n**RMST delay (arm - control): {d:+.2f} steps [{lo:+.2f}, {hi:+.2f}], p = {pv:.4f}**\n")
    ne_a = sum(1 for k in keys if arm[k].first_gold_edit_step is None)
    ne_c = sum(1 for k in keys if ctl[k].first_gold_edit_step is None)
    w(
        f"Never edited gold: arm {ne_a}/{len(keys)} ({ne_a / len(keys):.1%}), "
        f"control {ne_c}/{len(keys)} ({ne_c / len(keys):.1%}).\n"
    )

    # Secondary: Resolve rate
    pk = [
        k
        for k in keys
        if arm_res.get(k, {}).get("validator_score") is not None
        and ctl_res.get(k, {}).get("validator_score") is not None
    ]
    a_pass = sum(1 for k in pk if arm[k].resolved)
    c_pass = sum(1 for k in pk if ctl[k].resolved)
    b = sum(1 for k in pk if arm[k].resolved and not ctl[k].resolved)
    c_ = sum(1 for k in pk if ctl[k].resolved and not arm[k].resolved)
    ist = instance_resolve_stats(pk, arm, ctl)
    w("### Secondary: Paired Resolve Rate\n")
    w(
        f"| arm | resolved | rate |\n| --- | --- | --- |\n"
        f"| nudge arm | {a_pass}/{len(pk)} | {a_pass / len(pk):.1%} |\n"
        f"| control | {c_pass}/{len(pk)} | {c_pass / len(pk):.1%} |\n"
    )
    w(
        f"**Instance-clustered resolve ({ist['n_instances']} instances):** "
        f"mean delta = {ist['point']:+.4f} [{ist['ci_low']:+.4f}, {ist['ci_high']:+.4f}], "
        f"bootstrap p = {ist['boot_p']:.4f}; Wilcoxon z = {ist['wilcoxon_z']:+.2f}, "
        f"p = {ist['wilcoxon_p']:.4f}; exact sign test ({ist['arm_better']} arm vs "
        f"{ist['ctl_better']} ctl) p = {ist['sign_p']:.4f}.\n"
    )
    w(
        f"Trajectory-level discordant (ref): {b} arm-only, {c_} control-only "
        f"(McNemar p = {exact_mcnemar(b, c_):.4f}).\n"
    )

    def _term(side_res: dict[tuple[str, int], dict[str, Any]], rows: Rows, k: Key) -> str:
        r = side_res.get(k, {})
        f = rows[k]
        if is_wall_cut(r):
            return "wall_cut"
        if f.n_steps is not None and f.n_steps >= 75:
            return "step_cut"
        if not f.submitted:
            return "no_patch"
        return "wrong_patch"

    arm_only = [k for k in pk if arm[k].resolved and not ctl[k].resolved]
    ctl_only = [k for k in pk if ctl[k].resolved and not arm[k].resolved]
    w(
        "\n| flip | pairs | instances | loser step_cut | "
        "loser wall_cut | loser wrong_patch | loser no_patch |"
    )
    w("| --- | --- | --- | --- | --- | --- | --- |")
    for lbl, sel, lres, lrows in (
        ("arm-only", arm_only, ctl_res, ctl),
        ("control-only", ctl_only, arm_res, arm),
    ):
        cnt = Counter(_term(lres, lrows, k) for k in sel)
        w(
            f"| {lbl} | {len(sel)} | {len({k[0] for k in sel})} | "
            f"{cnt['step_cut']} | {cnt['wall_cut']} | {cnt['wrong_patch']} | {cnt['no_patch']} |"
        )

    # Discriminant features
    w("\n### Discriminant Mechanism Checks\n")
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

        def _md(ks: Sequence[Key], f: str = field) -> float:
            if not ks:
                return float("nan")
            return (
                sum(float(getattr(arm[k], f) or 0) for k in ks)
                - sum(float(getattr(ctl[k], f) or 0) for k in ks)
            ) / len(ks)

        am = sum(float(getattr(arm[k], field) or 0) for k in keys) / len(keys)
        cm = sum(float(getattr(ctl[k], field) or 0) for k in keys) / len(keys)
        dd, l2, h2, p2 = cluster_boot(keys, _md, seed=1)
        w(f"| `{field}` | {am:.2f} | {cm:.2f} | {dd:+.2f} [{l2:+.2f}, {h2:+.2f}] | {p2:.4f} |")

    for lbl, fld in (
        ("patch touches gold", "patch_touches_gold"),
        ("submitted patch", "submitted"),
    ):
        a = sum(1 for k in keys if getattr(arm[k], fld))
        c = sum(1 for k in keys if getattr(ctl[k], fld))
        w(
            f"- {lbl}: arm {a}/{len(keys)} ({a / len(keys):.1%}), "
            f"control {c}/{len(keys)} ({c / len(keys):.1%})"
        )
    w("")
    return L


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    ap.add_argument(
        "--out", type=Path, default=ROOT / "reports/exp2_shard01_prereg/shard01_nudge_arm.md"
    )
    args = ap.parse_args()

    run_dirs = sorted(args.runs.glob("*"))
    instances = load_instances(args.datasets)
    p99 = rung_completion_p99(run_dirs, RUNG, seeds=FINAL_SEEDS)

    def load_shard(
        subset: str, seeds: Sequence[int], profile: str | None
    ) -> tuple[Rows, dict[Key, dict[str, Any]], list[str]]:
        rows: Rows = {}
        res_map: dict[Key, dict[str, Any]] = {}
        rids: list[str] = []
        for s in seeds:
            if profile is None and subset == "shard_00":
                cell = board_cell(run_dirs, rung=RUNG, seed=s)
            else:
                found = select_cells(
                    run_dirs,
                    benchmark="swe-bench-verified",
                    seed=s,
                    subset_contains=subset,
                    quantization=RUNG,
                    harness="mini-swe-agent",
                    harness_profile=profile,
                )
                if len(found) != 1:
                    raise SystemExit(
                        f"Expected 1 cell for {subset} seed={s} profile={profile}, "
                        f"got {len(found)}: {[c.run_id for c in found]}"
                    )
                cell = found[0]
            rids.append(cell.run_id)
            ex = extract_cell(
                cell, rung=RUNG, seed=s, instances=instances, completion_p99=p99, output_dir=None
            )
            raw_res = read_agent_results(Path(cell.run_dir))
            for f in ex.features:
                rows[(f.instance_id, s)] = f
                res_map[(f.instance_id, s)] = raw_res.get(f.instance_id, {})
        return rows, res_map, rids

    s1_arm, s1_arm_res, s1_arm_ids = load_shard("shard_01", args.seeds, ARM_PROFILE)
    s1_ctl, s1_ctl_res, s1_ctl_ids = load_shard("shard_01", args.seeds, CTL_PROFILE)

    L: list[str] = [
        "# Pre-Registered Held-Out Experiment 2: SWE-bench Verified shard_01\n",
        f"Seeds: {args.seeds}. Same-host (`aicoss-PowerEdge-T640`), "
        "identical `llama.cpp` build and container limits.\n",
        f"- Nudge runs: {', '.join(s1_arm_ids)}",
        f"- Control runs: {', '.join(s1_ctl_ids)}\n",
    ]
    L.extend(
        _score_block("Held-Out shard_01 (Pre-Registered)", s1_arm, s1_ctl, s1_arm_res, s1_ctl_res)
    )

    # Pooled 100-instance synthesis (shard_00 + shard_01)
    s0_arm, s0_arm_res, _ = load_shard("shard_00", FINAL_SEEDS, ARM_PROFILE)
    s0_ctl, s0_ctl_res, _ = load_shard("shard_00", FINAL_SEEDS, None)
    pooled_arm = {**s0_arm, **s1_arm}
    pooled_ctl = {**s0_ctl, **s1_ctl}
    pooled_arm_res = {**s0_arm_res, **s1_arm_res}
    pooled_ctl_res = {**s0_ctl_res, **s1_ctl_res}
    L.extend(
        _score_block(
            "Pooled 100-Instance Synthesis (shard_00 + shard_01)",
            pooled_arm,
            pooled_ctl,
            pooled_arm_res,
            pooled_ctl_res,
        )
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
