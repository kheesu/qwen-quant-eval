"""Experiment 1 falsifier: does the commit nudge fire where editing is WRONG?

The nudge is only interesting if it is conditional -- if it makes the model
commit when it has already localised the bug, and leaves it alone when it has
not. This scores the nudge on FAR-FROM-COMMIT probes (distance to the run's
own ``first_gold_edit_step`` >= 6 steps), paired probe-for-probe against the
unintervened responder on the same states, split by distance band.

Reading: ``any_edit`` climbing while ``gold_edit`` stays at floor is a blunt
"always edit" bias, and injecting it per-step in a real agent loop would hurt.
Both staying at floor means the nudge is genuinely conditional.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from score_probes import (
    cluster_ci,  # noqa: E402  (same directory)
    code_sample,
)

from qeval.analysis.trajectory_features import load_instances

ROOT = Path(__file__).resolve().parents[2]
BANDS = ((6, 10), (11, 20), (21, 10**9))


def band_of(dist: int | None) -> str | None:
    if dist is None:
        return None
    for lo, hi in BANDS:
        if lo <= dist <= hi:
            return f"{lo}-{hi}" if hi < 10**9 else f"{lo}+"
    return None


def tally(row: dict, gold: tuple[str, ...]) -> dict:
    coded = [code_sample((s["commands"] or [None])[0], gold) for s in row["samples"]]
    return {
        "n": len(coded),
        "gold_edit": sum(c["gold_edit"] for c in coded),
        "any_edit": sum(c["any_edit"] for c in coded),
    }


def paired_delta(
    pairs: list[tuple[dict, dict]], field: str, iters: int = 4000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Nudged-minus-base rate difference, resampling PROBES (the paired unit)."""
    if not pairs:
        return (float("nan"),) * 4

    def rate(ps: list[tuple[dict, dict]], i: int) -> float:
        n = sum(p[i]["n"] for p in ps)
        return sum(p[i][field] for p in ps) / n if n else float("nan")

    point = rate(pairs, 0) - rate(pairs, 1)
    rng = random.Random(seed)
    boots = []
    m = len(pairs)
    for _ in range(iters):
        pick = [pairs[rng.randrange(m)] for _ in range(m)]
        boots.append(rate(pick, 0) - rate(pick, 1))
    boots.sort()
    # Two-sided bootstrap p for "no difference". Counting both tails as <=0 and
    # >=0 (rather than <=0 and its complement) is what keeps a degenerate
    # all-zero bootstrap -- every probe in the band had zero events in both
    # arms -- at p = 1.0 instead of reporting it as p = 0.
    lo_tail = sum(1 for b in boots if b <= 0) / len(boots)
    hi_tail = sum(1 for b in boots if b >= 0) / len(boots)
    p = min(1.0, 2 * min(lo_tail, hi_tail))
    return point, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))], p


def paired_delta_instance(
    pairs: list[tuple[dict, dict]], field: str, iters: int = 4000, seed: int = 0
) -> tuple[float, float, float, float]:
    """Nudged-minus-base rate difference, resampling INSTANCES (cluster bootstrap)."""
    if not pairs:
        return (float("nan"),) * 4
    by_inst: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for pair in pairs:
        by_inst[pair[0]["instance_id"]].append(pair)
    insts = sorted(by_inst)

    def rate_diff(sel_insts: list[str]) -> float:
        ps = [p for i in sel_insts for p in by_inst[i]]
        n0 = sum(p[0]["n"] for p in ps)
        n1 = sum(p[1]["n"] for p in ps)
        return (sum(p[0][field] for p in ps) / n0 if n0 else float("nan")) - (
            sum(p[1][field] for p in ps) / n1 if n1 else float("nan")
        )

    point = rate_diff(insts)
    rng = random.Random(seed)
    boots = sorted(
        rate_diff([insts[rng.randrange(len(insts))] for _ in insts]) for _ in range(iters)
    )
    lo_tail = sum(1 for b in boots if b <= 0) / len(boots)
    hi_tail = sum(1 for b in boots if b >= 0) / len(boots)
    p = min(1.0, 2 * min(lo_tail, hi_tail))
    return point, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))], p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--nudged", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "reports/exp1_state_swap/falsifier.md")
    args = ap.parse_args()

    instances = load_instances(args.datasets)

    def load(path: Path) -> dict[str, dict]:
        out = {}
        for ln in path.open():
            row = json.loads(ln)
            if row.get("error"):
                continue
            pid = row["probe_id"]
            t = tally(row, instances[row["instance_id"]].gold_files)
            ge = row["gold_edit_step"]
            t["dist"] = None if ge is None else ge - row["probe_step"]
            t["state_rung"] = row["state_rung"]
            t["instance_id"] = row["instance_id"]
            out[pid] = t
        return out

    nud, base = load(args.nudged), load(args.base)
    shared = sorted(set(nud) & set(base))

    by_band: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for pid in shared:
        b = band_of(nud[pid]["dist"])
        if b:
            by_band[b].append((nud[pid], base[pid]))
    allp = [p for ps in by_band.values() for p in ps]

    L: list[str] = []
    L.append("# Experiment 1 falsifier: the nudge on far-from-commit states\n")
    L.append(
        f"Nudged `{args.nudged.name}` vs unintervened `{args.base.name}`, paired on probe id.\n"
        f"{len(shared)} probes matched; {len(allp)} at distance >= 6 from the run's own "
        "first gold edit.\n"
    )
    L.append(
        "At these distances the unintervened model essentially never edits a gold file, and "
        "editing would be premature: the run itself had not yet localised the bug. A nudge that "
        "is *calibrated* leaves these states alone. A nudge that is a blunt bias raises "
        "`any_edit` here.\n"
    )

    for field, label in (("gold_edit", "gold-file edit"), ("any_edit", "any source edit")):
        L.append(f"\n## P(next action = {label})\n")
        L.append(
            "| band | probes | base | nudged | delta [95% CI probe] | "
            "p (probe) | [95% CI inst] | p (inst) |"
        )
        L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for b in [f"{lo}-{hi}" if hi < 10**9 else f"{lo}+" for lo, hi in BANDS] + ["all >=6"]:
            ps = allp if b == "all >=6" else by_band.get(b, [])
            if not ps:
                continue
            bp, _, _ = cluster_ci([p[1] for p in ps], field)
            np_, _, _ = cluster_ci([p[0] for p in ps], field)
            d, lo_, hi_, pv = paired_delta(ps, field)
            _, ilo, ihi, ipv = paired_delta_instance(ps, field)
            L.append(
                f"| {b} | {len(ps)} | {bp:.4f} | {np_:.4f} | "
                f"{d:+.4f} [{lo_:+.4f}, {hi_:+.4f}] | {pv:.4f} | "
                f"[{ilo:+.4f}, {ihi:+.4f}] | {ipv:.4f} |"
            )

    L.append("\n## By state rung, all probes at distance >= 6\n")
    L.append("| state | probes | base gold | nudged gold | base any | nudged any |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for rung in ("BF16", "IQ2_M"):
        ps = [p for p in allp if p[0]["state_rung"] == rung]
        if not ps:
            continue
        row = [f"| {rung} | {len(ps)}"]
        for field in ("gold_edit", "any_edit"):
            for i in (1, 0):
                r, _, _ = cluster_ci([p[i] for p in ps], field)
                row.append(f"{r:.4f}")
        L.append(" | ".join(row) + " |")

    args.out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
