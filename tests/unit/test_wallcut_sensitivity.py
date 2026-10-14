"""The raised-wall sensitivity cell of the final SWE-bench Verified board.

It re-runs, per (rung, seed), exactly the tasks that board cut at the 3600 s
wall, under a profile that differs from the main board's ONLY in the wall.
Two things must hold for the cell to be readable against the board:

1. the profile is the main profile with one knob changed, so its
   harness_profile label is a distinct condition and nothing else moved;
2. every id-list names tasks of shard_00 (the board's shard) and records the
   board run it was derived from.
"""

from __future__ import annotations

import json
from pathlib import Path

from qeval.agents.config import load_harness_config

REPO_ROOT = Path(__file__).resolve().parents[2]
HARNESSES = REPO_ROOT / "configs" / "harnesses"
SUBSETS = REPO_ROOT / "datasets" / "prepared" / "swe-bench-verified" / "subsets"


def test_raised_wall_profile_differs_from_the_board_profile_only_in_the_wall() -> None:
    base = load_harness_config(HARNESSES / "mini_swe_agent_swebench.yaml")
    raised = load_harness_config(HARNESSES / "mini_swe_agent_swebench_wall21600.yaml")
    assert raised.budget.wall_time_seconds == 21600
    assert base.budget.wall_time_seconds == 3600
    base_rest = base.budget.model_dump(exclude={"wall_time_seconds"})
    raised_rest = raised.budget.model_dump(exclude={"wall_time_seconds"})
    assert base_rest == raised_rest
    assert raised.harness_id == base.harness_id
    assert raised.adapter == base.adapter


def test_wallcut_id_lists_are_shard_00_tasks_with_provenance() -> None:
    shard_00 = set(json.loads((SUBSETS / "shard_00.json").read_text())["ids"])
    files = sorted((SUBSETS / "wallcut").glob("final-*-seed*.json"))
    assert len(files) == 12, [f.name for f in files]  # 4 rungs x 3 seeds
    for f in files:
        doc = json.loads(f.read_text())
        ids = doc["ids"]
        assert ids and len(set(ids)) == len(ids), f.name
        assert set(ids) <= shard_00, f.name
        prov = doc["provenance"]
        rung, seed = f.stem.split("-")[1], int(f.stem.rsplit("seed", 1)[1])
        assert prov["seed"] == seed, f.name
        assert prov["experiment"] == f"configs/experiments/final_{rung}_llama_cpp.yaml", f.name
        assert f"final-{rung}-llama-cpp" in prov["source_run_id"], f.name
        assert prov["source_harness_profile"] == "calls75-wall3600s-tools300"
