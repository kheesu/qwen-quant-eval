#!/usr/bin/env python3
"""Re-score unscored SWE-bench agent tasks from their ARCHIVED patches.

No inference: the agent already ran and its submitted patch is archived in the
run directory (`harness_artifacts_<id>/model_patch.diff`); only the official
evaluation is replayed — the same recovery contract as rescore_run.py. Needed
after the first ladder60 board, where concurrent rungs sharing one evaluation
run_id collided on the harness's container name and 8 evaluations errored out
(the agent-side records are fine).

For each unscored task (passed=None in agent_results.jsonl) whose patch
exists, this runs the official harness sequentially, writes
`validator_<id>.rescore.log` and a `rescore_swebench.jsonl` record into the
run directory, and APPENDS a corrected `task_passed` MetricRecord to
metrics.jsonl (append-only; the correction is marked `rescored: true` and
pool_metric picks up the later, non-null row). Raw rows are never edited.

    uv run python scripts/evaluations/rescore_swebench_unscored.py <run_dir> [...]
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

from qeval.agents.validation import _SWEBENCH_PREDICTION_MODEL, swebench_eval_command
from qeval.run import utc_now_iso


def rescore_run(run_dir: Path) -> int:
    results = [
        json.loads(line)
        for line in (run_dir / "agent_results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    unscored = [r for r in results if r.get("passed") is None]
    if not unscored:
        print(f"{run_dir.name}: nothing unscored")
        return 0

    resolved_config = (run_dir / "resolved_config.yaml").read_text()
    dataset_line = next(line for line in resolved_config.splitlines() if "dataset_path:" in line)
    tasks_path = Path(dataset_line.split("dataset_path:", 1)[1].strip())
    tasks = {
        row["id"]: row
        for row in (
            json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()
        )
    }

    recovered = 0
    for record in unscored:
        task_id = record["task_id"]
        patch_path = run_dir / f"harness_artifacts_{task_id}" / "model_patch.diff"
        if not patch_path.exists():
            print(f"  {task_id}: no archived patch — stays unscored")
            continue
        instances_path = Path(tasks[task_id]["metadata"]["instances_path"])
        eval_run_id = f"qeval-rescore-{uuid.uuid4().hex[:8]}"
        with tempfile.TemporaryDirectory(prefix="qeval-rescore-") as tmp:
            eval_dir = Path(tmp)
            (eval_dir / "preds.jsonl").write_text(
                json.dumps(
                    {
                        "instance_id": task_id,
                        "model_name_or_path": _SWEBENCH_PREDICTION_MODEL,
                        "model_patch": patch_path.read_text(),
                    }
                )
                + "\n"
            )
            command = swebench_eval_command(
                instances_path=instances_path,
                instance_id=task_id,
                predictions_filename="preds.jsonl",
                test_timeout_seconds=1800,
                eval_run_id=eval_run_id,
            )
            proc = subprocess.run(  # noqa: S603
                command, capture_output=True, text=True, timeout=2400, cwd=tmp, check=False
            )
            report_path = eval_dir / f"{_SWEBENCH_PREDICTION_MODEL}.{eval_run_id}.json"
            (run_dir / f"validator_{task_id}.rescore.log").write_text(
                f"# rescore of collision-unscored evaluation ({eval_run_id})\n"
                f"# exit: {proc.returncode}\n\n"
                f"## stdout\n{proc.stdout}\n\n## stderr\n{proc.stderr}\n"
            )
            if proc.returncode != 0 or not report_path.exists():
                print(f"  {task_id}: rescore evaluation failed — stays unscored")
                continue
            report = json.loads(report_path.read_text())
        resolved = task_id in set(report.get("resolved_ids") or [])
        unresolved = task_id in set(report.get("unresolved_ids") or [])
        if not (resolved or unresolved):
            print(f"  {task_id}: harness reported errored — stays unscored")
            continue
        with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "run_id": record.get("run_id", run_dir.name),
                        "request_id": task_id,
                        "example_id": task_id,
                        "metric": "task_passed",
                        "value": 1.0 if resolved else 0.0,
                        "unit": "boolean",
                        "evaluator": "task_validator",
                        "metadata": {
                            "rescored": True,
                            "reason": "eval container-name collision (journal 08-18)",
                            "eval_run_id": eval_run_id,
                        },
                    }
                )
                + "\n"
            )
        with (run_dir / "rescore_swebench.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "task_id": task_id,
                        "resolved": resolved,
                        "eval_run_id": eval_run_id,
                        "rescored_at": utc_now_iso(),
                    }
                )
                + "\n"
            )
        recovered += 1
        print(f"  {task_id}: {'resolved' if resolved else 'unresolved'}")
    print(f"{run_dir.name}: recovered {recovered}/{len(unscored)}")
    return 0


def main() -> int:
    for arg in sys.argv[1:]:
        rescore_run(Path(arg))
    return 0


if __name__ == "__main__":
    main()
