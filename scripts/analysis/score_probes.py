"""Experiment 1, step 3: score the state-swap probe into the 2x2.

Every sample's command is coded with the board's own classifier
(``qeval.analysis.trajectory_steps.classify_action`` / ``edit_targets``) and
the board's own gold matcher, so the probe outcome and the board's
``first_gold_edit_step`` mean the same thing.

Primary outcome: P(the next action edits a gold-patch file) -- "commits to
the fix from this state". Secondary: P(any source edit), the action-class
mix, and deliberation length before acting.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from qeval.analysis.trajectory_features import _matches_gold, load_instances
from qeval.analysis.trajectory_steps import (
    ActionClass,
    classify_action,
    edit_targets,
    script_edit_targets,
)

ROOT = Path(__file__).resolve().parents[2]


# The board's own gold matcher, imported rather than reimplemented: an earlier
# hand-written mirror here was LOOSER (it also accepted ``path.endswith("/" + g)``,
# so a single-component gold file such as ``setup.py`` matched any ``*/setup.py``,
# while the board requires the last TWO components of a gold path and ignores
# single-component gold). Using the real function is what makes "gold_edit" here
# and ``first_gold_edit_step`` on the board the same predicate.
matches_gold = _matches_gold


def code_sample(command: str | None, gold: tuple[str, ...]) -> dict:
    if not command:
        return {"action": None, "gold_edit": False, "any_edit": False}
    _, targets = script_edit_targets(command)
    action = classify_action(command, script_edit_targets=targets)
    edited = edit_targets(command) | targets
    return {
        "action": str(action),
        "any_edit": action == ActionClass.EDIT,
        "gold_edit": action == ActionClass.EDIT and any(matches_gold(p, gold) for p in edited),
    }


def wilson(k: int, n: int) -> tuple[float, float, float]:
    """Point estimate and 95% Wilson interval."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    z = 1.959963985
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def cluster_ci(
    rs: list[dict], field: str, iters: int = 4000, seed: int = 0
) -> tuple[float, float, float]:
    """Rate and a 95% interval that resamples PROBES, not samples.

    The N samples drawn from one probe share a prefix and are far from
    independent -- gold-edit events pile up inside a handful of probes, so a
    per-sample Wilson interval badly overstates precision. This resamples at
    the level the design actually randomises.
    """
    if not rs:
        return (float("nan"),) * 3
    k = sum(r[field] for r in rs)
    n = sum(r["n"] for r in rs)
    point = k / n if n else float("nan")
    rng = random.Random(seed)
    boots = []
    m = len(rs)
    for _ in range(iters):
        pick = [rs[rng.randrange(m)] for _ in range(m)]
        bn = sum(r["n"] for r in pick)
        if bn:
            boots.append(sum(r[field] for r in pick) / bn)
    if not boots:
        return point, float("nan"), float("nan")
    boots.sort()
    return point, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probes", type=Path, default=ROOT / "reports/exp1_state_swap/probes.jsonl")
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument(
        "--responders",
        nargs="+",
        required=True,
        help="rung=path pairs, e.g. BF16=reports/.../responder_bf16.jsonl",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "reports/exp1_state_swap/state_swap.md")
    args = ap.parse_args()

    instances = load_instances(args.datasets)
    probes = {json.loads(line)["probe_id"]: json.loads(line) for line in args.probes.open()}

    # cell -> list of per-probe commit rates, plus flat sample tallies
    cells: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for spec in args.responders:
        rung, _, path = spec.partition("=")
        with Path(path).open() as fh:
            lines = fh.readlines()
        for line in lines:
            row = json.loads(line)
            p = probes.get(row["probe_id"])
            if p is None or row.get("error"):
                continue
            gold = instances[row["instance_id"]].gold_files
            coded = [code_sample((s["commands"] or [None])[0], gold) for s in row["samples"]]
            if not coded:
                continue
            cells[(row["state_rung"], rung)].append(
                {
                    "probe_id": row["probe_id"],
                    "offset": row["offset"],
                    "dist": (
                        None
                        if p.get("gold_edit_step") is None
                        else p["gold_edit_step"] - p["probe_step"]
                    ),
                    "n": len(coded),
                    "gold_edit": sum(c["gold_edit"] for c in coded),
                    "any_edit": sum(c["any_edit"] for c in coded),
                    "actions": Counter(c["action"] for c in coded),
                    "pre_action": [s["pre_action_chars"] for s in row["samples"]],
                    "no_command": sum(1 for c in coded if c["action"] is None),
                }
            )

    lines: list[str] = []
    w = lines.append
    w("# Experiment 1 - state-swap probe\n")
    w(
        "A probe is a board trajectory's own message prefix, cut immediately before one "
        "assistant call inside the delay window (`first_gold_view_step` -> "
        "`first_gold_edit_step`). Both responders answer the identical prefix, so the "
        "contrast is causal: *from this exact state, does the responder commit to the "
        "fix?* Actions are coded with the board's own classifier.\n"
    )
    w("## Primary: P(next action edits a gold file)\n")
    w(
        "`probes w/ event` is the number of DISTINCT probes contributing at least one "
        "gold edit -- the effective sample size. The interval is a probe-level "
        "bootstrap; a per-sample Wilson interval (shown for reference) is invalid here "
        "because events cluster inside a few probes.\n"
    )
    w(
        "| state | responder | probes | samples | gold edits | probes w/ event | "
        "rate | 95% CI (cluster) | Wilson (invalid) |"
    )
    w("|---|---|---|---|---|---|---|---|---|")
    for (state, resp), rs in sorted(cells.items()):
        k = sum(r["gold_edit"] for r in rs)
        n = sum(r["n"] for r in rs)
        ncl = sum(1 for r in rs if r["gold_edit"])
        pt, lo, hi = cluster_ci(rs, "gold_edit")
        _, wlo, whi = wilson(k, n)
        w(
            f"| {state} | {resp} | {len(rs)} | {n} | {k} | {ncl} | {pt:.4f} | "
            f"[{lo:.4f}, {hi:.4f}] | [{wlo:.4f}, {whi:.4f}] |"
        )

    w("\n## Secondary: P(next action is any source edit)\n")
    w("| state | responder | samples | any edits | probes w/ event | rate | 95% CI (cluster) |")
    w("|---|---|---|---|---|---|---|")
    for (state, resp), rs in sorted(cells.items()):
        k = sum(r["any_edit"] for r in rs)
        n = sum(r["n"] for r in rs)
        ncl = sum(1 for r in rs if r["any_edit"])
        pt, lo, hi = cluster_ci(rs, "any_edit")
        w(f"| {state} | {resp} | {n} | {k} | {ncl} | {pt:.4f} | [{lo:.4f}, {hi:.4f}] |")

    w("\n## Action mix\n")
    acts = sorted({a for rs in cells.values() for r in rs for a in r["actions"] if a})
    w("| state | responder | " + " | ".join(acts) + " | no command |")
    w("|---" * (len(acts) + 3) + "|")
    for (state, resp), rs in sorted(cells.items()):
        tot = Counter()
        for r in rs:
            tot.update(r["actions"])
        n = sum(r["n"] for r in rs)
        row = " | ".join(f"{tot.get(a, 0) / n:.3f}" for a in acts)
        w(f"| {state} | {resp} | {row} | {sum(r['no_command'] for r in rs) / n:.3f} |")

    w("\n## Deliberation before acting (chars of pre-action text)\n")
    w("| state | responder | median | mean | p90 |")
    w("|---|---|---|---|---|")
    for (state, resp), rs in sorted(cells.items()):
        v = [x for r in rs for x in r["pre_action"]]
        w(
            f"| {state} | {resp} | {st.median(v):.0f} | {st.mean(v):.0f} | "
            f"{sorted(v)[int(0.9 * len(v))]:.0f} |"
        )

    w("\n## By probe offset from the gold view (primary outcome)\n")
    offs = sorted({r["offset"] for rs in cells.values() for r in rs})
    w("| state | responder | " + " | ".join(f"+{o}" for o in offs) + " |")
    w("|---" * (len(offs) + 2) + "|")
    for (state, resp), rs in sorted(cells.items()):
        parts = []
        for o in offs:
            sel = [r for r in rs if r["offset"] == o]
            k = sum(r["gold_edit"] for r in sel)
            n = sum(r["n"] for r in sel)
            parts.append(f"{k / n:.3f}" if n else "-")
        w(f"| {state} | {resp} | " + " | ".join(parts) + " |")

    def bucket(d: int | None) -> str:
        if d is None:
            return "never edits gold"
        for hi_, lab in ((2, "1-2"), (5, "3-5"), (10, "6-10"), (20, "11-20")):
            if d <= hi_:
                return lab
        return "21+"

    ORDER = ["1-2", "3-5", "6-10", "11-20", "21+", "never edits gold"]

    w("\n## Where the probe has any power\n")
    w(
        "Distance is how many further steps the ORIGINAL trajectory took before it "
        "edited a gold file. Gold edits occur almost only within 1-2 steps of that "
        "point, so probes cut far from it carry no information about committing.\n"
    )
    w("| responder | distance | probes | samples | gold edits | rate |")
    w("|---|---|---|---|---|---|")
    for resp in sorted({r_ for _, r_ in cells}):
        rows = [r for (s_, r_), rs in cells.items() if r_ == resp for r in rs]
        for b in ORDER:
            sel = [r for r in rows if bucket(r["dist"]) == b]
            if not sel:
                continue
            k = sum(r["gold_edit"] for r in sel)
            n = sum(r["n"] for r in sel)
            w(f"| {resp} | {b} | {len(sel)} | {n} | {k} | {k / n:.4f} |")

    w("\n## Matched contrast, near-commit probes only\n")
    w(
        "Restricted to probes answered by BOTH responders and cut within 2 steps of the "
        "real gold edit -- the only states where the outcome can fire. This is the "
        "causal comparison the design was built for; everything else is floor.\n"
    )
    by_probe: dict[str, dict[str, dict]] = defaultdict(dict)
    for (_state, resp), rs in cells.items():
        for r in rs:
            by_probe[r["probe_id"]][resp] = r
    resps = sorted({r_ for _, r_ in cells})
    w("| state | " + " | ".join(f"{r_} responder" for r_ in resps) + " | probes |")
    w("|---" * (len(resps) + 2) + "|")
    for state in sorted({s_ for s_, _ in cells}):
        ids = [
            pid
            for pid, d in by_probe.items()
            if len(d) == len(resps)
            and next(iter(d.values()))["dist"] is not None
            and next(iter(d.values()))["dist"] <= 2
            and probes[pid]["state_rung"] == state
        ]
        if not ids:
            continue
        parts = []
        for r_ in resps:
            sel = [by_probe[pid][r_] for pid in ids]
            pt, lo, hi = cluster_ci(sel, "gold_edit")
            k = sum(x["gold_edit"] for x in sel)
            n = sum(x["n"] for x in sel)
            parts.append(f"{k}/{n} = {pt:.4f} [{lo:.4f}, {hi:.4f}]")
        w(f"| {state} | " + " | ".join(parts) + f" | {len(ids)} |")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
