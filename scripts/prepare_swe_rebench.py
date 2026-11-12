#!/usr/bin/env python3
"""Prepare the SWE-rebench **leaderboard** split (Python) as an agent task set
— the second post-release cell (2026-10-18). Benchmark id
`swe-rebench-python` (= the prepared directory name).

Contamination rule (qeval.external.swe_live): keep only tasks created strictly
after Qwen3.6-27B's release date 2026-04-21 → `subsets/post_release.json`,
the CLEAN cell. The April-2026 tasks created on or before the release date are
frozen separately as `subsets/post_cutoff_pre_release_2026-04.json` for an
optional sensitivity cell: they post-date any plausible training cutoff but
NOT the release, so they are labelled as such and never merged into the clean
list.

Phases (none triggered implicitly):

  fetch          Download split `test` at a pinned HF revision; write
                 instances.jsonl (full rows: the harness fork needs
                 install_config / test_patch / FAIL_TO_PASS / PASS_TO_PASS),
                 tasks.jsonl (metadata.validator swe-rebench, metadata.image =
                 the row's `docker_image`, language python) and the manifest.
  freeze         Write the two id-lists above.
  pull-images    `docker pull` + digest-pin (resumable). NOT run now.
  validate-gold  Run the gold patches N times through the vendored harness
                 fork (`--predictions_path gold`) and freeze the instances that
                 pass every time (`<subset>_goldstable.json`). NOT run now.

    python scripts/prepare_swe_rebench.py fetch \\
        --revision 34d5a58864acf91613740a09ec5d205228dcfa39
    python scripts/prepare_swe_rebench.py freeze
    python scripts/prepare_swe_rebench.py pull-images \\
        --subset datasets/prepared/swe-rebench-python/subsets/post_release.json
    python scripts/prepare_swe_rebench.py validate-gold \\
        --subset datasets/prepared/swe-rebench-python/subsets/post_release.json --runs 3
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from swe_live_prepare_common import (  # noqa: E402
    intersect_gold_runs,
    load_manifest,
    pinned_rows_for,
    pull_images,
    read_id_list,
    read_jsonl,
    save_manifest,
    sha256_of,
    write_id_list,
    write_jsonl,
)

from qeval.external.swe_live import (  # noqa: E402
    REBENCH_BENCHMARK_ID,
    REBENCH_HF_REPO,
    REBENCH_HF_SPLIT,
    RELEASE_DATE,
    id_list_document,
    is_on_release_day,
    is_post_release,
    post_release_ids,
    pre_release_ids_in_month,
    rebench_task,
    rule_text,
)

OUT_DIR = Path("datasets/prepared") / REBENCH_BENCHMARK_ID
VENDOR_DIR = Path(".vendor/swe-rebench-fork")
INFRA_DIR = Path("infra/swe_rebench")
GOLD_LOG_ROOT = Path("runs/setup-logs/gold_validation") / REBENCH_BENCHMARK_ID
PRE_RELEASE_MONTH = RELEASE_DATE[:7]  # 2026-04: the month's rows the rule does NOT select
GOLD_TEST_TIMEOUT_SECONDS = 1800


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def fetch(revision: str) -> None:
    try:
        import datasets  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "the `datasets` package is not installed — run `uv sync --group prepare`"
        ) from exc
    ds = datasets.load_dataset(REBENCH_HF_REPO, split=REBENCH_HF_SPLIT, revision=revision)
    rows = sorted((dict(r) for r in ds), key=lambda r: r["instance_id"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    instances_rel = str(OUT_DIR / "instances.jsonl")
    tasks = [rebench_task(row, instances_rel) for row in rows]
    instances_path = OUT_DIR / "instances.jsonl"
    tasks_path = OUT_DIR / "tasks.jsonl"
    write_jsonl(instances_path, rows)
    write_jsonl(tasks_path, tasks)
    post = sum(1 for r in rows if is_post_release(r["created_at"]))
    pre_april = len(pre_release_ids_in_month(rows, PRE_RELEASE_MONTH))
    manifest = {
        "benchmark_id": REBENCH_BENCHMARK_ID,
        "hf_repo": REBENCH_HF_REPO,
        "hf_split": REBENCH_HF_SPLIT,
        "hf_revision": revision,
        "row_count": len(rows),
        "post_release_total": post,
        "pre_release_2026_04_total": pre_april,
        # The literal rule's edge: created ON the release day, included. Listed
        # so a reviewer who wants `>= 2026-04-22` can drop exactly these.
        "release_day_ids_included": sorted(
            r["instance_id"] for r in rows if is_on_release_day(r["created_at"])
        ),
        "created_at_range": [
            min(str(r["created_at"]) for r in rows),
            max(str(r["created_at"]) for r in rows),
        ],
        "date_rule": rule_text(),
        "release_date": RELEASE_DATE,
        "validator": "swe-rebench",
        "evaluation_source": {
            "manifest_id": "swe-rebench-fork",
            "vendor_dir": str(VENDOR_DIR),
            "infra_dir": str(INFRA_DIR),
        },
        "instances_sha256": sha256_of(instances_path),
        "tasks_sha256": sha256_of(tasks_path),
        "image_digests": {},
        "image_size_bytes": {},
        "created_at": datetime.now(UTC).isoformat(),
        "validated_on_hardware": False,
        "gold_validated": False,
    }
    save_manifest(OUT_DIR, manifest)
    print(
        f"wrote {len(rows)} instances -> {instances_path} "
        f"({post} post-release, {pre_april} pre-release in {PRE_RELEASE_MONTH})"
    )
    print(f"wrote {len(tasks)} tasks     -> {tasks_path}")


def freeze() -> None:
    tasks = read_jsonl(OUT_DIR / "tasks.jsonl")
    manifest = load_manifest(OUT_DIR)
    row_like = [{"instance_id": t["id"], "created_at": t["metadata"]["created_at"]} for t in tasks]
    common = {
        "benchmark_id": REBENCH_BENCHMARK_ID,
        "hf_repo": REBENCH_HF_REPO,
        "hf_revision": manifest["hf_revision"],
        "written": _today(),
    }
    clean = post_release_ids(row_like)
    write_id_list(
        OUT_DIR / "subsets" / "post_release.json",
        id_list_document(
            name="post_release", ids=clean, rule=rule_text(), language="python", **common
        ),
    )
    april = pre_release_ids_in_month(row_like, PRE_RELEASE_MONTH)
    write_id_list(
        OUT_DIR / "subsets" / f"post_cutoff_pre_release_{PRE_RELEASE_MONTH}.json",
        id_list_document(
            name=f"post_cutoff_pre_release_{PRE_RELEASE_MONTH}",
            ids=april,
            rule=(
                f"created in {PRE_RELEASE_MONTH} AND NOT ({rule_text()}). "
                "PRE-RELEASE: created before "
                "the Qwen3.6-27B release date; NOT part of the clean post-release subset. Optional "
                "sensitivity cell only."
            ),
            language="python",
            clean=False,
            **common,
        ),
    )
    manifest["subsets"] = {
        "post_release": len(clean),
        f"post_cutoff_pre_release_{PRE_RELEASE_MONTH}": len(april),
    }
    save_manifest(OUT_DIR, manifest)


def validate_gold(subset_path: Path, runs: int, workers: int) -> None:
    ids = read_id_list(subset_path)
    if not (INFRA_DIR / ".venv").exists():
        raise SystemExit(f"{INFRA_DIR}/.venv not synced (prepare_final_live_cells.sh envs rebench)")
    rows = pinned_rows_for(OUT_DIR, ids, ("image_name", "docker_image"))
    GOLD_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    dataset_path = GOLD_LOG_ROOT / f"{subset_path.stem}.pinned.jsonl"
    write_jsonl(dataset_path, rows)
    per_run: list[set[str]] = []
    for k in range(1, runs + 1):
        run_dir = GOLD_LOG_ROOT / f"{subset_path.stem}_run{k}"
        run_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"gold-validate-{k}"
        command = [
            "uv", "run", "--project", str(INFRA_DIR.resolve()), "--",
            "python", "-m", "swebench.harness.run_evaluation",
            "--dataset_name", str(dataset_path.resolve()),
            "--split", "test",
            "--predictions_path", "gold",
            "--run_id", run_id,
            "--max_workers", str(workers),
            "--namespace", "swerebench",
            "--cache_level", "instance",
            "--timeout", str(GOLD_TEST_TIMEOUT_SECONDS),
        ]  # fmt: skip
        print(f"gold run {k}/{runs}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=str(run_dir), check=False)  # noqa: S603
        report_path = run_dir / f"gold.{run_id}.json"
        if not report_path.exists():
            raise SystemExit(f"gold run {k} wrote no {report_path}")
        report = json.loads(report_path.read_text())
        per_run.append(set(report.get("resolved_ids") or []))
        print(f"gold run {k}: {len(per_run[-1])}/{len(ids)} resolved")
    summary = intersect_gold_runs(per_run, ids)
    summary.update({"subset": str(subset_path), "written": _today(), "harness": "swe-rebench"})
    (GOLD_LOG_ROOT / f"{subset_path.stem}_gold_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    manifest = load_manifest(OUT_DIR)
    write_id_list(
        OUT_DIR / "subsets" / f"{subset_path.stem}_goldstable.json",
        id_list_document(
            benchmark_id=REBENCH_BENCHMARK_ID,
            name=f"{subset_path.stem}_goldstable",
            ids=summary["stable_ids"],
            hf_repo=REBENCH_HF_REPO,
            hf_revision=manifest["hf_revision"],
            rule=(
                f"{rule_text()} AND gold patch resolved in all {runs} validation runs on this host"
            ),
            written=_today(),
            source_subset=str(subset_path),
            dropped_ids=summary["dropped_ids"],
            passed_per_run=summary["passed_per_run"],
        ),
    )
    manifest["gold_validated"] = True
    manifest.setdefault("gold_validation", {})[subset_path.stem] = {
        k: v for k, v in summary.items() if k != "stable_ids"
    }
    save_manifest(OUT_DIR, manifest)
    print(f"stable {len(summary['stable_ids'])}/{len(ids)}; dropped {summary['dropped_ids']}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="phase", required=True)
    fetch_p = sub.add_parser("fetch")
    fetch_p.add_argument("--revision", required=True, help="HF dataset revision (commit sha)")
    sub.add_parser("freeze")
    pull_p = sub.add_parser("pull-images")
    sel = pull_p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--instance-ids", nargs="+")
    sel.add_argument("--subset", type=Path)
    sel.add_argument("--all", action="store_true")
    gold_p = sub.add_parser("validate-gold")
    gold_p.add_argument("--subset", type=Path, required=True)
    gold_p.add_argument("--runs", type=int, default=3)
    gold_p.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.phase == "fetch":
        fetch(args.revision)
    elif args.phase == "freeze":
        freeze()
    elif args.phase == "pull-images":
        if args.all:
            ids = [t["id"] for t in read_jsonl(OUT_DIR / "tasks.jsonl")]
        elif args.subset is not None:
            ids = read_id_list(args.subset)
        else:
            ids = list(args.instance_ids)
        pull_images(OUT_DIR, ids)
    elif args.phase == "validate-gold":
        validate_gold(args.subset, args.runs, args.workers)


if __name__ == "__main__":
    main()
