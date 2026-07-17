"""Agent-trajectory export (evaluation suite spec sections 3.4, 25): gathers
every ``trajectory_*.json`` + its matching ``agent_results.jsonl`` entry
across a set of run directories into one JSONL, preserving source run/request
IDs (never re-deriving them).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

from qeval.io import read_jsonl


def gather_trajectories(run_dirs: list[Path]) -> list[dict[str, Any]]:
    records = []
    for run_dir in run_dirs:
        results_path = run_dir / "agent_results.jsonl"
        if not results_path.exists():
            continue
        for result in read_jsonl(results_path):
            trajectory_path = Path(result["trajectory_path"])
            trajectory = (
                orjson.loads(trajectory_path.read_bytes()) if trajectory_path.exists() else None
            )
            records.append({"run_dir": str(run_dir), "result": result, "trajectory": trajectory})
    return records


def write_trajectories_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.write_bytes(
        b"\n".join(orjson.dumps(r) for r in records) + (b"\n" if records else b"")
    )
