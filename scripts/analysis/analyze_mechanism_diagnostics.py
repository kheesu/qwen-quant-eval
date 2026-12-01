"""Mechanistic & statistical diagnostics across Board, Exp 1, and Exp 2.

Produces a single reproducible report covering:
1. Board BF16 (52.7%) vs Q8_0 (64.0%) termination/latency root-cause audit.
2. Exp 1 decision deficit & pilot nudge under 50-instance cluster bootstrap.
3. Exp 1 action-substitution matrix on near-commit & discordant probes.
4. Discrete-time hazard closure linking Exp 1's single-step deficit to Board RMST.
5. Pre-action deliberation hedging audit on near-commit probes.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/analysis"))

from score_falsifier import tally as official_tally  # noqa: E402

from qeval.analysis.final_board import (  # noqa: E402
    FINAL_RUNGS,
    FINAL_SEEDS,
    board_cell,
    is_wall_cut,
    read_agent_results,
)
from qeval.analysis.step_pipeline import extract_cell, rung_completion_p99  # noqa: E402
from qeval.analysis.trajectory_features import _matches_gold, load_instances  # noqa: E402
from qeval.analysis.trajectory_segments import SEGMENT_TAU, km_rmst  # noqa: E402
from qeval.analysis.trajectory_steps import (  # noqa: E402
    ActionClass,
    classify_action,
    edit_targets,
    referenced_paths,
)

COMMIT_RE = re.compile(r"\b(edit|modify|update|change|fix|patch|replace|apply)\b", re.I)
VERIFY_RE = re.compile(
    r"\b(let me check|let's check|let me inspect|let's inspect|let me verify|let's verify|"
    r"let me see|let's see|let me look|let's look|let me read|let's read|"
    r"before (making|editing|changing)|make sure|double[- ]check|confirm)\b",
    re.I,
)


def boot_p(boots: list[float]) -> float:
    lo = sum(1 for b in boots if b <= 0.0) / len(boots)
    hi = sum(1 for b in boots if b >= 0.0) / len(boots)
    return min(1.0, 2.0 * min(lo, hi))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports/mechanism_diagnostics/diagnostics.md",
    )
    ap.add_argument("--iters", type=int, default=4000)
    args = ap.parse_args()

    run_dirs = sorted(args.runs.glob("*"))
    instances = load_instances(args.datasets)

    L: list[str] = []
    w = L.append
    w("# Mechanism & Validity Diagnostics (Board, Exp 1, Exp 2)\n")

    # 1. Board BF16 vs Q8_0 anomaly audit
    w("## 1. Board BF16 vs Q8_0 / Q4_K_M / IQ2_M root-cause audit (shard_00)\n")
    by_rung: dict[str, dict[tuple[str, int], Any]] = {}
    by_res: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    w(
        "| rung | resolved | wrong_patch | step_cut | wall_cut | "
        "no_patch | med latency (s) | med steps |"
    )
    w("| --- | --- | --- | --- | --- | --- | --- | --- |")

    def _stage(f: Any, r: dict[str, Any]) -> str:
        if f.resolved:
            return "resolved"
        if is_wall_cut(r):
            return "wall_cut"
        if f.n_steps is not None and f.n_steps >= 75:
            return "step_cut"
        if not f.submitted:
            return "no_patch"
        return "wrong_patch"

    for rung in FINAL_RUNGS:
        p99 = rung_completion_p99(run_dirs, rung, seeds=FINAL_SEEDS)
        feats, rmap = {}, {}
        for seed in FINAL_SEEDS:
            cell = board_cell(run_dirs, rung=rung, seed=seed)
            res = read_agent_results(Path(cell.run_dir))
            ex = extract_cell(
                cell,
                rung=rung,
                seed=seed,
                instances=instances,
                completion_p99=p99,
                output_dir=None,
            )
            for f in ex.features:
                feats[(f.instance_id, seed)] = f
                rmap[(f.instance_id, seed)] = res.get(f.instance_id, {})
        by_rung[rung], by_res[rung] = feats, rmap
        cnt = Counter(_stage(feats[k], rmap[k]) for k in feats)
        lats = [f.latency_median_s for f in feats.values() if f.latency_median_s is not None]
        steps = [f.n_steps for f in feats.values() if f.n_steps is not None]
        w(
            f"| {rung} | {cnt['resolved']} | {cnt['wrong_patch']} | {cnt['step_cut']} | "
            f"{cnt['wall_cut']} | {cnt['no_patch']} | {st.median(lats):.2f} | "
            f"{st.median(steps):.1f} |"
        )

    bf16_f, q8_f = by_rung["BF16"], by_rung["Q8_0"]
    bf16_r, q8_r = by_res["BF16"], by_res["Q8_0"]
    q8_only = [k for k in sorted(bf16_f) if q8_f[k].resolved and not bf16_f[k].resolved]
    bf16_only = [k for k in sorted(bf16_f) if bf16_f[k].resolved and not q8_f[k].resolved]
    q8_loser = dict(Counter(_stage(bf16_f[k], bf16_r[k]) for k in q8_only))
    bf16_loser = dict(Counter(_stage(q8_f[k], q8_r[k]) for k in bf16_only))
    w(
        f"\nPaired Q8_0-only wins: **{len(q8_only)}** across {len({k[0] for k in q8_only})} "
        f"instances (BF16 loser stage: {q8_loser}). "
        f"BF16-only wins: **{len(bf16_only)}** across {len({k[0] for k in bf16_only})} instances "
        f"(Q8_0 loser stage: {bf16_loser}).\n"
    )

    # 2. Exp 1 instance-cluster bootstrap
    def load_exp1(path: Path) -> dict[str, dict[str, Any]]:
        out = {}
        for ln in path.open(encoding="utf-8"):
            row = json.loads(ln)
            if row.get("error"):
                continue
            iid = row["instance_id"]
            t = official_tally(row, instances[iid].gold_files)
            ge = row["gold_edit_step"]
            t["dist"] = None if ge is None else ge - row["probe_step"]
            t["instance_id"] = iid
            t["state_rung"] = row["state_rung"]
            t["samples"] = row["samples"]
            out[row["probe_id"]] = t
        return out

    ed_bf16 = load_exp1(ROOT / "reports/exp1_state_swap/edit_responder_bf16.jsonl")
    ed_iq2m = load_exp1(ROOT / "reports/exp1_state_swap/edit_responder_iq2m.jsonl")
    nud_iq2m = load_exp1(ROOT / "reports/exp1_state_swap/nudge_responder_iq2m.jsonl")

    def inst_boot(
        ma: dict[str, dict[str, Any]],
        mb: dict[str, dict[str, Any]],
        pids: list[str],
        field: str = "gold_edit",
    ) -> tuple[float, float, float, float, float, float, int]:
        by_i: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for pid in pids:
            by_i[ma[pid]["instance_id"]].append((ma[pid], mb[pid]))
        insts = sorted(by_i)

        def calc(sel: list[str]) -> tuple[float, float]:
            na = sum(x[0]["n"] for i in sel for x in by_i[i])
            nb = sum(x[1]["n"] for i in sel for x in by_i[i])
            return (
                sum(x[0][field] for i in sel for x in by_i[i]) / na,
                sum(x[1][field] for i in sel for x in by_i[i]) / nb,
            )

        ra, rb = calc(insts)
        rng = random.Random(0)
        boots = sorted(
            (lambda ab: ab[0] - ab[1])(calc([insts[rng.randrange(len(insts))] for _ in insts]))
            for _ in range(args.iters)
        )
        return (
            ra,
            rb,
            ra - rb,
            boots[int(0.025 * len(boots))],
            boots[int(0.975 * len(boots))],
            boot_p(boots),
            len(insts),
        )

    w("## 2. Experiment 1 under instance-level cluster bootstrap\n")
    w("| contrast | instances | probes | arm A | arm B | delta [95% CI inst] | p (inst) |")
    w("| --- | --- | --- | --- | --- | --- | --- |")
    shared_ed = sorted(set(ed_bf16) & set(ed_iq2m))
    shared_near = [
        p for p in shared_ed if ed_bf16[p]["dist"] is not None and ed_bf16[p]["dist"] <= 2
    ]
    shared_nud = sorted(set(nud_iq2m) & set(ed_iq2m))
    for label, ma, mb, sub in (
        ("Decision deficit (all edit-anchored)", ed_bf16, ed_iq2m, shared_ed),
        (
            "Decision deficit (BF16 states)",
            ed_bf16,
            ed_iq2m,
            [p for p in shared_ed if ed_bf16[p]["state_rung"] == "BF16"],
        ),
        (
            "Decision deficit (IQ2_M states)",
            ed_bf16,
            ed_iq2m,
            [p for p in shared_ed if ed_bf16[p]["state_rung"] == "IQ2_M"],
        ),
        ("Decision deficit (near-commit d<=2)", ed_bf16, ed_iq2m, shared_near),
        ("Exp 1 Nudge pilot IQ2_M (pooled)", nud_iq2m, ed_iq2m, shared_nud),
        (
            "Exp 1 Nudge pilot IQ2_M (BF16 states)",
            nud_iq2m,
            ed_iq2m,
            [p for p in shared_nud if nud_iq2m[p]["state_rung"] == "BF16"],
        ),
        (
            "Exp 1 Nudge pilot IQ2_M (IQ2_M states)",
            nud_iq2m,
            ed_iq2m,
            [p for p in shared_nud if nud_iq2m[p]["state_rung"] == "IQ2_M"],
        ),
    ):
        ra, rb, d, lo, hi, pv, ni = inst_boot(ma, mb, sub)
        w(
            f"| {label} | {ni} | {len(sub)} | {ra:.4f} | {rb:.4f} | "
            f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] | {pv:.4f} |"
        )

    # 3. Action substitution matrix
    probe_meta: dict[str, dict[str, Any]] = {}
    for ln in (ROOT / "reports/exp1_state_swap/probes_edit.jsonl").open(encoding="utf-8"):
        row = json.loads(ln)
        if row["probe_id"] in shared_near:
            probe_meta[row["probe_id"]] = row

    def sub_dist(rmap: dict[str, dict[str, Any]], pids: list[str]) -> tuple[Counter[str], int]:
        c: Counter[str] = Counter()
        tot = 0
        for pid in pids:
            gold = instances[rmap[pid]["instance_id"]].gold_files
            seen: set[str] = set()
            for m in probe_meta[pid]["prefix_messages"]:
                if m.get("role") == "assistant":
                    for tc in m.get("tool_calls") or []:
                        try:
                            fn = tc.get("function") or {}
                            cmd = json.loads(fn.get("arguments") or "{}").get("command") or ""
                            seen.update(referenced_paths(cmd))
                        except Exception:
                            pass
            for s in rmap[pid]["samples"]:
                tot += 1
                cmds = [x for x in (s.get("commands") or []) if isinstance(x, str) and x.strip()]
                if not cmds:
                    c["no_command"] += 1
                    continue
                cmd = cmds[0]
                ac = classify_action(cmd)
                if ac == ActionClass.EDIT:
                    targs = edit_targets(cmd)
                    tag = (
                        "edit_gold"
                        if any(_matches_gold(t, gold) for t in targs)
                        else "edit_nongold_source"
                    )
                    c[tag] += 1
                elif ac == ActionClass.READ:
                    rp = referenced_paths(cmd)
                    if any(_matches_gold(p, gold) for p in rp) and any(p in seen for p in rp):
                        c["reread_gold_already_seen"] += 1
                    elif any(_matches_gold(p, gold) for p in rp):
                        c["read_gold_new"] += 1
                    elif any(p in seen for p in rp):
                        c["reread_other_seen"] += 1
                    else:
                        c["read_other_new"] += 1
                else:
                    c[ac.value] += 1
        return c, tot

    disc_near = [p for p in shared_near if ed_bf16[p]["gold_edit"] > ed_iq2m[p]["gold_edit"]]
    w(
        f"\n## 3. Action-substitution matrix on discordant near-commit probes "
        f"(BF16 > IQ2_M, n={len(disc_near)})\n"
    )
    cb, tb = sub_dist(ed_bf16, disc_near)
    ci, ti = sub_dist(ed_iq2m, disc_near)
    cn, tn = sub_dist(nud_iq2m, disc_near)
    w("| action | BF16 | IQ2_M | IQ2_M - BF16 | Nudged IQ2_M | Nudged - IQ2_M |")
    w("| --- | --- | --- | --- | --- | --- |")
    for k in sorted(set(cb) | set(ci) | set(cn)):
        pb, pi, pn = cb[k] / tb, ci[k] / ti, cn[k] / tn
        w(f"| `{k}` | {pb:.4f} | {pi:.4f} | {pi - pb:+.4f} | {pn:.4f} | {pn - pi:+.4f} |")

    # 4. Discrete-time hazard closure
    w("\n## 4. Discrete-time hazard closure (Exp 1 single-step deficit -> Board RMST)\n")
    board_rows = [
        json.loads(ln)
        for ln in (ROOT / "reports/final_verified/features.jsonl").open(encoding="utf-8")
        if json.loads(ln)["profile"] == "calls75-wall3600s-tools300"
    ]

    def pairs_of(rung: str) -> list[tuple[float, bool]]:
        out = []
        for r in board_rows:
            if r["rung"] != rung:
                continue
            v, e, n = r["first_gold_view_step"], r["first_gold_edit_step"], r["n_steps"]
            if v is not None:
                out.append((float(e - v) if e is not None else float(max(n - v, 0)), e is not None))
        return out

    bf16_pairs, iq2m_pairs = pairs_of("BF16"), pairs_of("IQ2_M")
    obs_delta = km_rmst(iq2m_pairs, SEGMENT_TAU) - km_rmst(bf16_pairs, SEGMENT_TAU)
    ratio_all = (
        sum(ed_iq2m[p]["gold_edit"] for p in shared_ed) / sum(ed_iq2m[p]["n"] for p in shared_ed)
    ) / (sum(ed_bf16[p]["gold_edit"] for p in shared_ed) / sum(ed_bf16[p]["n"] for p in shared_ed))
    ratio_near = (
        sum(ed_iq2m[p]["gold_edit"] for p in shared_near)
        / sum(ed_iq2m[p]["n"] for p in shared_near)
    ) / (
        sum(ed_bf16[p]["gold_edit"] for p in shared_near)
        / sum(ed_bf16[p]["n"] for p in shared_near)
    )
    w(
        "| hazard source | hazard ratio (IQ2_M/BF16) | predicted RMST delta | "
        "observed RMST delta | share explained |"
    )
    w("| --- | --- | --- | --- | --- |")
    for label, ratio in (
        ("Exp 1 pooled edit-anchored", ratio_all),
        ("Exp 1 near-commit d<=2", ratio_near),
    ):
        s_b = s_p = 1.0
        a_b = a_p = 0.0
        for t in range(int(SEGMENT_TAU)):
            at_risk = sum(1 for d, _ in bf16_pairs if d >= t)
            events = sum(1 for d, ev in bf16_pairs if d == t and ev)
            h = events / at_risk if at_risk else 0.0
            s_b *= 1.0 - h
            s_p *= 1.0 - min(1.0, h * ratio)
            a_b += s_b
            a_p += s_p
        pred = a_p - a_b
        w(f"| {label} | {ratio:.4f} | {pred:+.2f} | {obs_delta:+.2f} | {pred / obs_delta:.1%} |")

    # 5. Pre-action deliberation hedging audit
    w("\n## 5. Pre-action deliberation hedging audit (487 near-commit probes)\n")
    w("| responder | subset | n | truncated (>2500c) | names gold file | fix verb | verify hedge |")
    w("| --- | --- | --- | --- | --- | --- | --- |")
    for name, rmap in (("BF16", ed_bf16), ("IQ2_M", ed_iq2m), ("Nudged IQ2_M", nud_iq2m)):
        ec: Counter[str] = Counter()
        nc: Counter[str] = Counter()
        for pid in shared_near:
            gold = instances[rmap[pid]["instance_id"]].gold_files
            gbase = [Path(g).name for g in gold]
            for s in rmap[pid]["samples"]:
                cmds = [x for x in (s.get("commands") or []) if isinstance(x, str) and x.strip()]
                cmd = cmds[0] if cmds else ""
                ac = classify_action(cmd) if cmd else None
                is_ge = ac == ActionClass.EDIT and any(
                    _matches_gold(t, gold) for t in edit_targets(cmd)
                )
                b = ec if is_ge else nc
                txt = s.get("text") or ""
                b["n"] += 1
                b["trunc"] += int(s.get("pre_action_chars", 0) > 2500)
                b["gold"] += int(any(gb in txt for gb in gbase))
                b["fix"] += int(bool(COMMIT_RE.search(txt)))
                b["ver"] += int(bool(VERIFY_RE.search(txt)))
        for lbl, b in (("GOLD_EDIT", ec), ("NON_EDIT", nc)):
            n = max(b["n"], 1)
            w(
                f"| {name} | {lbl} | {b['n']} | {b['trunc'] / n:.1%} | {b['gold'] / n:.1%} | "
                f"{b['fix'] / n:.1%} | {b['ver'] / n:.1%} |"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
