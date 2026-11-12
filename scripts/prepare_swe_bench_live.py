#!/usr/bin/env python3
"""Prepare SWE-bench-Live **MultiLang** as an agent task set — the first of the
two post-release cells (2026-10-18). Benchmark id `swe-bench-live-multilang`
(= the prepared directory name, qeval.agents.base.agent_benchmark_id).

Contamination rule (the user's requirement, qeval.external.swe_live): keep
only tasks created strictly after Qwen3.6-27B's release date 2026-04-21. The
full dataset is still written to tasks.jsonl — like the Verified board, the
subset is a committed id-list passed with `--subset-ids-file`, which keeps one
benchmark id and records the list as the `subset` condition. One id-list per
language (`post_release_<lang>.json`) so a language is a selectable condition
(`select_cells(subset_contains="post_release_rust", ...)`), plus
`post_release_all.json`.

Phases, none triggered by anything else (spec 5: no silent downloads):

  fetch          Download the eight language splits at a *pinned* HF revision
                 and write instances.jsonl (full upstream rows + `language`),
                 tasks.jsonl (AgentTask rows, metadata.validator
                 swe-bench-live, metadata.image = starryzhang/... :latest,
                 metadata.language) and prepare_manifest.json (revision,
                 sha256s, per-language totals and post-release counts, the
                 rule in words). The two .jsonl files are gitignored.
  freeze         Write subsets/post_release_<lang>.json (non-empty languages)
                 and subsets/post_release_all.json from the date rule.
                 Immutable once written.
  pull-images    `docker pull` the per-instance images and pin digests into
                 tasks.jsonl (resumable, persisted after every pull). NOT run
                 at preparation time — 334 images of 0.5–7 GB each.
  validate-gold  The maintainers' recommendation: run the GOLD patch N times
                 (default 3) through the upstream evaluation script and keep
                 only instances that pass every time (tests drift, docker is
                 not fully hermetic, C++ repos may OOM under the script's 16 GB
                 container cap). Writes subsets/<subset>_goldstable.json and a
                 summary under runs/setup-logs/gold_validation/. NOT run at
                 preparation time — needs the images and hours of CPU.

    python scripts/prepare_swe_bench_live.py fetch \\
        --revision 3638632e8153a10ca422c1022bed79023084b5c9
    python scripts/prepare_swe_bench_live.py freeze
    python scripts/prepare_swe_bench_live.py pull-images \\
        --subset datasets/prepared/swe-bench-live-multilang/subsets/post_release_all.json
    python scripts/prepare_swe_bench_live.py validate-gold \\
        --subset datasets/prepared/swe-bench-live-multilang/subsets/post_release_all.json \\
        --runs 3 --workers 4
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
    MULTILANG_BENCHMARK_ID,
    MULTILANG_HF_REPO,
    MULTILANG_LANGUAGES,
    RELEASE_DATE,
    id_list_document,
    is_on_release_day,
    is_post_release,
    multilang_task,
    per_language_counts,
    post_release_ids,
    rule_text,
)

OUT_DIR = Path("datasets/prepared") / MULTILANG_BENCHMARK_ID
VENDOR_DIR = Path(".vendor/swe-bench-live")
INFRA_DIR = Path("infra/swe_bench_live")
GOLD_LOG_ROOT = Path("runs/setup-logs/gold_validation") / MULTILANG_BENCHMARK_ID


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def fetch(revision: str, languages: list[str]) -> None:
    try:
        import datasets  # noqa: PLC0415 - lazy, matching qeval.external.converters
    except ImportError as exc:
        raise SystemExit(
            "the `datasets` package is not installed — run `uv sync --group prepare`"
        ) from exc

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    instances_rel = str(OUT_DIR / "instances.jsonl")
    rows: list[dict] = []
    tasks: list[dict] = []
    per_language: dict[str, dict[str, int]] = {}
    for language in languages:
        ds = datasets.load_dataset(MULTILANG_HF_REPO, split=language, revision=revision)
        split_rows = sorted((dict(r) for r in ds), key=lambda r: r["instance_id"])
        post = sum(1 for r in split_rows if is_post_release(r["created_at"]))
        per_language[language] = {"total": len(split_rows), "post_release": post}
        for row in split_rows:
            row["language"] = language
            rows.append(row)
            tasks.append(multilang_task(row, language, instances_rel))
        print(f"{language}: {len(split_rows)} rows, {post} post-release")
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate instance_id across language splits — refusing to write")

    instances_path = OUT_DIR / "instances.jsonl"
    tasks_path = OUT_DIR / "tasks.jsonl"
    write_jsonl(instances_path, rows)
    write_jsonl(tasks_path, tasks)
    manifest = {
        "benchmark_id": MULTILANG_BENCHMARK_ID,
        "hf_repo": MULTILANG_HF_REPO,
        "hf_splits": list(languages),
        "hf_revision": revision,
        "row_count": len(rows),
        "per_language": per_language,
        "post_release_total": sum(v["post_release"] for v in per_language.values()),
        # The literal rule's edge: created ON the release day, included. Listed
        # so a reviewer who wants `>= 2026-04-22` can drop exactly these.
        "release_day_ids_included": sorted(
            r["instance_id"] for r in rows if is_on_release_day(r["created_at"])
        ),
        "latest_created_at": max(str(r["created_at"]) for r in rows),
        "date_rule": rule_text(),
        "release_date": RELEASE_DATE,
        "validator": "swe-bench-live",
        "evaluation_source": {
            "manifest_id": "swe-bench-live",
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
    print(f"wrote {len(rows)} instances -> {instances_path}")
    print(f"wrote {len(tasks)} tasks     -> {tasks_path}")


def freeze() -> None:
    tasks = read_jsonl(OUT_DIR / "tasks.jsonl")
    manifest = load_manifest(OUT_DIR)
    subsets_dir = OUT_DIR / "subsets"
    common = {
        "benchmark_id": MULTILANG_BENCHMARK_ID,
        "hf_repo": MULTILANG_HF_REPO,
        "hf_revision": manifest["hf_revision"],
        "rule": rule_text(),
        "written": _today(),
    }
    # The date rule is applied to the task rows' own created_at (copied from
    # the dataset into metadata), so the id-lists can be re-derived from the
    # task file alone.
    row_like = [{"instance_id": t["id"], "created_at": t["metadata"]["created_at"]} for t in tasks]
    all_ids = post_release_ids(row_like)
    by_lang: dict[str, list[str]] = {}
    for task in tasks:
        if task["id"] in set(all_ids):
            by_lang.setdefault(task["metadata"]["language"], []).append(task["id"])
    written: dict[str, int] = {}
    for language in MULTILANG_LANGUAGES:
        ids = sorted(by_lang.get(language, []))
        if not ids:
            print(f"{language}: 0 post-release tasks, no id-list written")
            continue
        write_id_list(
            subsets_dir / f"post_release_{language}.json",
            id_list_document(name=f"post_release_{language}", ids=ids, language=language, **common),
        )
        written[language] = len(ids)
    write_id_list(
        subsets_dir / "post_release_all.json",
        id_list_document(
            name="post_release_all",
            ids=all_ids,
            language="all",
            per_language=written,
            **common,
        ),
    )
    manifest["subsets"] = {
        "post_release_all": len(all_ids),
        **{f"post_release_{lang}": n for lang, n in written.items()},
    }
    save_manifest(OUT_DIR, manifest)
    print(
        "post-release per language: "
        f"{per_language_counts([t for t in tasks if t['id'] in set(all_ids)])}"
    )


def validate_gold(subset_path: Path, runs: int, workers: int, collect_only: bool) -> None:
    """Run the gold patches ``runs`` times through the vendored evaluation
    script and freeze the instances that passed every time."""
    ids = read_id_list(subset_path)
    if not (INFRA_DIR / ".venv").exists():
        raise SystemExit(f"{INFRA_DIR}/.venv not synced (prepare_final_live_cells.sh envs live)")
    if not (VENDOR_DIR / "launch" / "launch" / "core" / "runtime.py").exists():
        raise SystemExit(
            f"{VENDOR_DIR}/launch submodule missing (prepare_final_live_cells.sh envs live)"
        )
    rows = pinned_rows_for(OUT_DIR, ids, ("docker_image",))
    GOLD_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    dataset_path = GOLD_LOG_ROOT / f"{subset_path.stem}.pinned.jsonl"
    write_jsonl(dataset_path, rows)
    per_run: list[set[str]] = []
    for k in range(1, runs + 1):
        output_dir = GOLD_LOG_ROOT / f"{subset_path.stem}_run{k}"
        command = [
            "uv", "run", "--project", str(INFRA_DIR.resolve()), "--",
            "python", "-m", "evaluation.evaluation",
            "--dataset", str(dataset_path.resolve()),
            "--patch_dir", "gold",
            "--platform", "linux",
            "--workers", str(workers),
            "--output_dir", str(output_dir.resolve()),
            "--overwrite", "0",
        ]  # fmt: skip
        if collect_only:
            command.append("--collect-only")
        print(f"gold run {k}/{runs}: {' '.join(command)}", flush=True)
        # cwd MUST be the vendored checkout (evaluation.py imports <cwd>/launch).
        subprocess.run(command, cwd=str(VENDOR_DIR.resolve()), check=False)  # noqa: S603
        results_path = output_dir / "results.json"
        if not results_path.exists():
            raise SystemExit(f"gold run {k} wrote no {results_path}")
        results = json.loads(results_path.read_text())
        per_run.append(set(results.get("success_ids") or []))
        print(f"gold run {k}: {len(per_run[-1])}/{len(ids)} passed")
    summary = intersect_gold_runs(per_run, ids)
    summary.update({"subset": str(subset_path), "written": _today(), "harness": "swe-bench-live"})
    (GOLD_LOG_ROOT / f"{subset_path.stem}_gold_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    manifest = load_manifest(OUT_DIR)
    write_id_list(
        OUT_DIR / "subsets" / f"{subset_path.stem}_goldstable.json",
        id_list_document(
            benchmark_id=MULTILANG_BENCHMARK_ID,
            name=f"{subset_path.stem}_goldstable",
            ids=summary["stable_ids"],
            hf_repo=MULTILANG_HF_REPO,
            hf_revision=manifest["hf_revision"],
            rule=f"{rule_text()} AND gold patch passed in all {runs} validation runs on this host",
            written=_today(),
            source_subset=str(subset_path),
            dropped_ids=summary["dropped_ids"],
            passed_per_run=summary["passed_per_run"],
        ),
    )
    # Per-language stable lists too, so the per-language cells (language = the
    # `subset` condition) can run on gold-validated ids without a second pass.
    language_of = {t["id"]: t["metadata"]["language"] for t in read_jsonl(OUT_DIR / "tasks.jsonl")}
    stable = set(summary["stable_ids"])
    for language in sorted({language_of[i] for i in ids}):
        lang_ids = sorted(i for i in ids if language_of[i] == language)
        write_id_list(
            OUT_DIR / "subsets" / f"{subset_path.stem}_{language}_goldstable.json",
            id_list_document(
                benchmark_id=MULTILANG_BENCHMARK_ID,
                name=f"{subset_path.stem}_{language}_goldstable",
                ids=[i for i in lang_ids if i in stable],
                hf_repo=MULTILANG_HF_REPO,
                hf_revision=manifest["hf_revision"],
                rule=(
                    f"{rule_text()} AND language == {language} AND gold patch passed in all "
                    f"{runs} runs"
                ),
                written=_today(),
                language=language,
                source_subset=str(subset_path),
                dropped_ids=[i for i in lang_ids if i not in stable],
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
    fetch_p = sub.add_parser("fetch", help="download the pinned dataset and write task files")
    fetch_p.add_argument("--revision", required=True, help="HF dataset revision (commit sha)")
    fetch_p.add_argument(
        "--languages", nargs="+", default=list(MULTILANG_LANGUAGES), choices=MULTILANG_LANGUAGES
    )
    sub.add_parser("freeze", help="write the post-release id-lists (per language + all)")
    pull_p = sub.add_parser("pull-images", help="pull per-instance images and pin digests")
    sel = pull_p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--instance-ids", nargs="+")
    sel.add_argument("--subset", type=Path, help="a frozen id-list under subsets/")
    sel.add_argument("--all", action="store_true", help="every task in tasks.jsonl")
    gold_p = sub.add_parser(
        "validate-gold", help="run the gold patches N times; freeze the stable set"
    )
    gold_p.add_argument("--subset", type=Path, required=True)
    gold_p.add_argument("--runs", type=int, default=3)
    gold_p.add_argument("--workers", type=int, default=4)
    gold_p.add_argument(
        "--collect-only", action="store_true", help="only re-read existing run outputs"
    )
    args = parser.parse_args()

    if args.phase == "fetch":
        fetch(args.revision, list(args.languages))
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
        validate_gold(args.subset, args.runs, args.workers, args.collect_only)


if __name__ == "__main__":
    main()
