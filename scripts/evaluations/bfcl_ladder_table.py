#!/usr/bin/env python3
"""Pool BFCL ladder cells into a per-rung table.

Cells are identified by the CONDITION they ran under — the resolved config must
point at a frozen ``ladder_third_*`` id-list AND carry the 16384 thinking budget
— not by run-directory name or item count. The 2026-08-11 timing probe shares
the naming pattern, overlaps the ladder subset by 18 of its 44 items, and ran
with no budget; identifying cells by name or by membership silently mixes it in
and drags that rung down by several points.
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import yaml

BUDGET = 16384
RUNGS = [
    ("BF16", "runs/2026081*bf16*bfcl*"),
    ("Q8_0", "runs/2026081*q8*bfcl*"),
    ("Q4_K_M", "runs/2026081*q4km*bfcl*"),
    ("Q3_K_M", "runs/2026081*q3km*bfcl*"),
    ("IQ3_XS", "runs/2026081*iq3xs*bfcl*"),
    ("IQ2_M", "runs/2026081*iq2m*bfcl*"),
]


def is_ladder_cell(run_dir: str) -> bool:
    path = os.path.join(run_dir, "resolved_config.yaml")
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    ids = str((cfg.get("benchmark") or {}).get("subset_ids_file") or "")
    budget = (cfg.get("generation") or {}).get("reasoning_budget_tokens")
    return "ladder_third_" in ids and budget == BUDGET


def main() -> None:
    meta = {}
    expected = {}
    with open("datasets/prepared/bfcl-v4/examples.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            meta[row["id"]] = row["metadata"]
            expected[row["id"]] = row["expected"]

    print(
        f"{'rung':8s}{'overall':>9s}{'AST':>8s}{'relev':>8s}{'noCall':>8s}{'n':>5s}{'bound':>7s}{'GPU-h':>7s}"
    )
    for rung, pattern in RUNGS:
        vals: dict[str, float] = {}
        bound = 0
        hours = 0.0
        for run_dir in sorted(glob.glob(pattern)):
            # A cell still in flight has no summary.json yet; skip rather than
            # crash, so the table can be read while the campaign is running.
            if not is_ladder_cell(run_dir) or not os.path.exists(
                os.path.join(run_dir, "summary.json")
            ):
                continue
            with open(os.path.join(run_dir, "summary.json"), encoding="utf-8") as fh:
                summary = json.load(fh)
            if summary["status"] != "COMPLETED":
                continue
            start = datetime.fromisoformat(summary["started_at"].replace("Z", "+00:00"))
            end = datetime.fromisoformat(summary["completed_at"].replace("Z", "+00:00"))
            hours += (end - start).total_seconds() / 3600
            with open(os.path.join(run_dir, "metrics.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    if rec["metric"] == "tool_call_correct" and rec["value"] is not None:
                        vals[rec["example_id"]] = rec["value"]
            with open(os.path.join(run_dir, "responses.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    if (json.loads(line)["completion_tokens"] or 0) >= BUDGET * 0.97:
                        bound += 1
        if not vals:
            print(f"{rung:8s}{'-':>9s}")
            continue
        groups = defaultdict(list)
        for example_id, value in vals.items():
            groups[meta[example_id]["scoring"]].append(value)
            if meta[example_id]["scoring"] == "relevance":
                key = "should_call" if expected[example_id]["tool_call_expected"] else "should_not"
                groups[key].append(value)

        def mean(key: str, groups: dict[str, list[float]] = groups) -> float:
            v = groups.get(key) or [float("nan")]
            return sum(v) / len(v)

        overall = sum(vals.values()) / len(vals)
        print(
            f"{rung:8s}{overall:>9.4f}{mean('possible_answer'):>8.3f}"
            f"{mean('relevance'):>8.3f}{mean('should_not'):>8.3f}"
            f"{len(vals):>5d}{bound:>7d}{hours:>7.2f}"
        )


if __name__ == "__main__":
    main()
