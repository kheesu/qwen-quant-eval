"""The deck's explore / delay / post decomposition, computed on the FINAL board.

The committed pipeline reports absolute landmarks (first_gold_view_step,
first_gold_edit_step). The deck instead reports a three-segment split, which
no committed table produces. This recomputes that split from
reports/final_verified/features.jsonl under three readings of the
never-edited tail, so the deck's figures can be placed in a stated range.

  explore = first_gold_view_step
  delay   = first_gold_edit_step - first_gold_view_step
  post    = n_steps - first_gold_edit_step

Reading (a) complete cases   - the registered convention (step_stats.py:294).
Reading (b) censored at end  - never edited -> delay = n_steps - view.
Reading (c) Kaplan-Meier RMST on the delay clock, with "run ended without a
            gold edit" as censoring. The only reading that uses the tail as
            data rather than deleting or inventing it.
"""

from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROWS = [json.loads(line) for line in (ROOT / "reports/final_verified/features.jsonl").open()]
BOARD = [r for r in ROWS if r["profile"] == "calls75-wall3600s-tools300"]

RUNGS = ["BF16", "Q8_0", "Q4_K_M", "IQ2_M"]
SEEDS = [42, 43, 44]
TAU = 50  # steps; restriction horizon for the RMST, inside the 75-call budget


def segments(r):
    view, edit, n = r["first_gold_view_step"], r["first_gold_edit_step"], r["n_steps"]
    if view is None:
        return {}
    return {
        "explore": float(view),
        "delay_complete": float(edit - view) if edit is not None else None,
        "delay_censored": float(edit - view) if edit is not None else float(n - view),
        "post": float(n - edit) if edit is not None else None,
        "_dur": float(edit - view) if edit is not None else float(max(n - view, 0)),
        "_event": edit is not None,
    }


cells = defaultdict(list)
for r in BOARD:
    cells[(r["rung"], r["seed"])].append(r)


def km_rmst(pairs, tau):
    """Restricted mean of the delay, by Kaplan-Meier, truncated at tau."""
    pairs = sorted(pairs)
    n_at_risk = len(pairs)
    surv = 1.0
    area = 0.0
    prev_t = 0.0
    i = 0
    while i < len(pairs):
        t = pairs[i][0]
        if t > tau:
            break
        tied = [p for p in pairs if p[0] == t]
        d = sum(1 for p in tied if p[1])
        area += surv * (t - prev_t)
        if n_at_risk > 0 and d > 0:
            surv *= 1.0 - d / n_at_risk
        prev_t = t
        n_at_risk -= len(tied)
        i += len(tied)
    area += surv * (tau - prev_t)
    return area


print("=== paired deltas vs BF16, per seed (mean; n = usable pairs) ===")
print(
    f"{'rung':8} {'seed':>5} {'explore':>16} {'delay complete':>18} "
    f"{'delay censored':>18} {'post':>16}"
)
for rung in RUNGS[1:]:
    for seed in SEEDS:
        ref = {r["instance_id"]: segments(r) for r in cells[("BF16", seed)]}
        cur = {r["instance_id"]: segments(r) for r in cells[(rung, seed)]}
        out = []
        for field in ("explore", "delay_complete", "delay_censored", "post"):
            ds = [
                cur[i][field] - ref[i][field]
                for i in ref.keys() & cur.keys()
                if ref[i].get(field) is not None and cur[i].get(field) is not None
            ]
            out.append(f"{st.mean(ds):+.2f} (n={len(ds)})" if ds else "-")
        print(f"{rung:8} {seed:>5} {out[0]:>16} {out[1]:>18} {out[2]:>18} {out[3]:>16}")

print(f"\n=== Kaplan-Meier restricted mean delay (steps, tau={TAU}), unpaired ===")
print(f"{'rung':8} " + " ".join(f"{('seed ' + str(s)):>10}" for s in SEEDS) + f"{'mean':>10}")
rmst = {}
for rung in RUNGS:
    vals = []
    for seed in SEEDS:
        pairs = [(s["_dur"], s["_event"]) for s in (segments(r) for r in cells[(rung, seed)]) if s]
        vals.append(km_rmst(pairs, TAU))
    rmst[rung] = vals
    print(f"{rung:8} " + " ".join(f"{v:10.2f}" for v in vals) + f"{st.mean(vals):10.2f}")

print(f"\n=== RMST difference vs BF16 (steps, tau={TAU}) ===")
for rung in RUNGS[1:]:
    diffs = [rmst[rung][i] - rmst["BF16"][i] for i in range(3)]
    print(f"{rung:8} " + " ".join(f"{d:+10.2f}" for d in diffs) + f"{st.mean(diffs):+10.2f}")

print("\n=== never edited a gold file (the censored tail) ===")
print(f"{'rung':8} " + " ".join(f"{('seed ' + str(s)):>9}" for s in SEEDS) + f"{'total':>8}")
for rung in RUNGS:
    cnt = [
        sum(1 for r in cells[(rung, seed)] if r["first_gold_edit_step"] is None) for seed in SEEDS
    ]
    print(f"{rung:8} " + " ".join(f"{c:9d}" for c in cnt) + f"{sum(cnt):8d}")
