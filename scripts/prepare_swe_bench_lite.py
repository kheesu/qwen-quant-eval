#!/usr/bin/env python3
"""Prepare SWE-bench (Lite or Verified) as an agent task set (spec 21.2).

The file keeps its historical name — every Lite run on disk and the journal
refer to it — but since 2026-10-08 it prepares either split, selected with
``--dataset lite|verified`` (default ``lite``, so every documented Lite
command is unchanged). Each dataset gets its own directory,
``datasets/prepared/swe-bench-<dataset>/``, so a Verified cell can never pool
with a Lite cell: the task file's parent directory IS the benchmark id
(qeval.agents.base.agent_benchmark_id).

Phases, none triggered by anything else (spec 5: no silent downloads):

  fetch        Download the dataset at a *pinned* HF revision and write:
                 instances.jsonl   full upstream rows (evaluation needs
                                   test_patch / FAIL_TO_PASS / PASS_TO_PASS)
                 tasks.jsonl       qeval.agents.base.AgentTask rows for
                                   `qeval agent run`
                 prepare_manifest.json   revision, sha256s, row count
               Both .jsonl files are gitignored (upstream text, mixed
               licenses); the manifest is committed and runs anchor to the
               sha256s, matching every other prepared benchmark.

  pull-images  `docker pull` the per-instance evaluation images (the same
               images mini-SWE-agent runs the agent in) and rewrite the pulled
               tasks' `metadata.image` from a floating `:latest` tag to the
               immutable `repo@sha256:...` digest, so the image is part of the
               recorded run condition. Requires docker-group membership.
               Select by id, by a frozen subset/shard id-list, or --all.

  freeze       Freeze a repo-stratified SUBSET: a committed id-list under
               subsets/ plus a runnable task file whose stem becomes a
               subset-specific benchmark id (pilot30 / ladder60 pattern).

  shard        Split the FULL board into N committed id-lists
               (subsets/shard_00.json ...) by `sorted(ids)[i::N]` — the same
               construction as the code-benchmark thirds. Shards are run with
               `qeval agent run --subset-ids-file`, which keeps the benchmark
               id of the full board and records the shard as the `subset`
               condition, so the shards pool back into one board.

    python scripts/prepare_swe_bench_lite.py fetch \\
        --revision 6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2
    python scripts/prepare_swe_bench_lite.py --dataset verified fetch \\
        --revision c104f840cc67f8b6eec6f759ebc8b2693d585d4a
    python scripts/prepare_swe_bench_lite.py --dataset verified shard --count 10
    python scripts/prepare_swe_bench_lite.py --dataset verified pull-images \\
        --subset datasets/prepared/swe-bench-verified/subsets/shard_00.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

HF_SPLIT = "test"


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    hf_repo: str
    benchmark_id: str  # also the prepared directory name
    task_file_prefix: str  # stem prefix of frozen subset task files

    @property
    def out_dir(self) -> Path:
        return Path("datasets/prepared") / self.benchmark_id


DATASETS: dict[str, DatasetSpec] = {
    "lite": DatasetSpec(
        key="lite",
        hf_repo="princeton-nlp/SWE-bench_Lite",
        benchmark_id="swe-bench-lite",
        task_file_prefix="swe_bench_lite",
    ),
    "verified": DatasetSpec(
        key="verified",
        hf_repo="princeton-nlp/SWE-bench_Verified",
        benchmark_id="swe-bench-verified",
        task_file_prefix="swe_bench_verified",
    ),
}

# Same wall-clock ceiling mini-SWE-agent's own swebench batch runner allows a
# single evaluation; the official harness reports >30-minute instances as
# errors anyway.
VALIDATOR_TIMEOUT_SECONDS = 1800.0


def docker_image_for(instance_id: str) -> str:
    """The official prebuilt per-instance image, exactly as mini-SWE-agent's
    swebench runner derives it (run/benchmarks/swebench.py in the vendored
    checkout): `__` is not a legal docker tag character upstream, so SWE-bench
    publishes with the `_1776_` substitution. Verified is a subset of the full
    SWE-bench test split, so its instances use the same image namespace."""
    return (
        f"docker.io/swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest".lower()
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_agent_task(row: dict, spec: DatasetSpec) -> dict:
    """One AgentTask row. The prompt is the problem statement verbatim —
    mini-SWE-agent's builtin swebench config wraps it in the standard
    <pr_description> instance template, so adding framing here would nest two
    sets of instructions."""
    return {
        "id": row["instance_id"],
        "prompt": row["problem_statement"],
        # No workspace_dir / validator_command: the working tree lives inside
        # the task's container, and scoring goes through the official SWE-bench
        # harness (metadata.validator), not a pytest run on the host.
        "validator_timeout_seconds": VALIDATOR_TIMEOUT_SECONDS,
        "metadata": {
            "validator": "swe-bench",
            "instances_path": str(spec.out_dir / "instances.jsonl"),
            "image": docker_image_for(row["instance_id"]),
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "version": row.get("version", ""),
        },
    }


def _read_tasks(spec: DatasetSpec) -> list[dict]:
    tasks_path = spec.out_dir / "tasks.jsonl"
    if not tasks_path.exists():
        raise SystemExit(f"{tasks_path} not found — run the fetch phase first")
    return [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]


def _read_id_list(path: Path) -> list[str]:
    doc = json.loads(Path(path).read_text())
    ids = doc.get("ids") if isinstance(doc, dict) else None
    if not isinstance(ids, list) or not ids:
        raise SystemExit(f"{path} has no non-empty 'ids' list")
    return [str(i) for i in ids]


def fetch(spec: DatasetSpec, revision: str, max_instances: int | None) -> None:
    try:
        import datasets  # noqa: PLC0415 - lazy, matching qeval.external.converters
    except ImportError as exc:
        raise SystemExit(
            "the `datasets` package is not installed — run `uv sync --group prepare`"
        ) from exc

    ds = datasets.load_dataset(spec.hf_repo, split=HF_SPLIT, revision=revision)
    rows = sorted((dict(r) for r in ds), key=lambda r: r["instance_id"])
    if max_instances is not None:
        rows = rows[:max_instances]

    out_dir = spec.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    instances_path = out_dir / "instances.jsonl"
    tasks_path = out_dir / "tasks.jsonl"
    with instances_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with tasks_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(to_agent_task(row, spec), ensure_ascii=False) + "\n")

    manifest = {
        "benchmark_id": spec.benchmark_id,
        "hf_repo": spec.hf_repo,
        "hf_split": HF_SPLIT,
        "hf_revision": revision,
        "row_count": len(rows),
        "max_instances": max_instances,
        "instances_sha256": sha256_of(instances_path),
        "tasks_sha256": sha256_of(tasks_path),
        "image_digests": {},
        "created_at": datetime.now(UTC).isoformat(),
        "validated_on_hardware": False,
    }
    (out_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(rows)} instances -> {instances_path}")
    print(f"wrote {len(rows)} tasks     -> {tasks_path}")


def pull_images(spec: DatasetSpec, instance_ids: list[str]) -> None:
    out_dir = spec.out_dir
    tasks_path = out_dir / "tasks.jsonl"
    manifest_path = out_dir / "prepare_manifest.json"
    tasks = _read_tasks(spec)
    by_id = {t["id"]: t for t in tasks}
    unknown = [iid for iid in instance_ids if iid not in by_id]
    if unknown:
        raise SystemExit(f"instance ids not in tasks.jsonl: {unknown}")

    manifest = json.loads(manifest_path.read_text())
    for n, iid in enumerate(instance_ids, 1):
        image = by_id[iid]["metadata"]["image"]
        tag = image.split("@", 1)[0]
        print(f"[{n}/{len(instance_ids)}] pulling {tag} ...", flush=True)
        subprocess.run(["docker", "pull", tag], check=True)  # noqa: S603, S607
        inspect = subprocess.run(  # noqa: S603, S607
            ["docker", "image", "inspect", tag, "--format", "{{index .RepoDigests 0}}"],
            check=True,
            capture_output=True,
            text=True,
        )
        pinned = inspect.stdout.strip()
        if "@sha256:" not in pinned:
            raise SystemExit(f"no RepoDigest for {tag}; refusing to record an unpinned image")
        by_id[iid]["metadata"]["image"] = pinned
        manifest["image_digests"][iid] = pinned
        print(f"pinned {iid} -> {pinned}")
        # Persist after EVERY pull: a 500-image pull that dies at image 300
        # must not lose the 299 digests already pinned.
        with tasks_path.open("w", encoding="utf-8") as fh:
            for task in tasks:
                fh.write(json.dumps(task, ensure_ascii=False) + "\n")
        manifest["tasks_sha256"] = sha256_of(tasks_path)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"updated {tasks_path} and {manifest_path}")

    # Frozen subset task files are derived from tasks.jsonl — propagate the
    # digest pins so a freeze taken before the pull doesn't keep floating tags.
    pinned_by_id = {t["id"]: t["metadata"]["image"] for t in tasks}
    for frozen in sorted(out_dir.glob(f"{spec.task_file_prefix}_*.jsonl")):
        rows = [json.loads(line) for line in frozen.read_text().splitlines() if line.strip()]
        changed = False
        for row in rows:
            current = pinned_by_id.get(row["id"])
            if current and row["metadata"]["image"] != current:
                row["metadata"]["image"] = current
                changed = True
        if changed:
            frozen.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print(f"updated {frozen}")


def _stable_key(seed: int, instance_id: str) -> str:
    # Same construction as scripts/freeze_subset.py: a seeded hash sort makes
    # the selection deterministic without an RNG whose ordering could drift.
    return hashlib.sha256(f"{seed}:{instance_id}".encode()).hexdigest()


def freeze(spec: DatasetSpec, name: str, size: int, seed: int) -> None:
    """Freeze a repo-stratified subset: a committed id-list under subsets/
    (immutable, like every other frozen subset) plus a runnable task file
    `<prefix>_<name>.jsonl` whose stem gives the run a subset-specific
    benchmark id — a subset cell must never pool with a full-board cell."""
    out_dir = spec.out_dir
    tasks = _read_tasks(spec)

    by_repo: dict[str, list[dict]] = {}
    for task in tasks:
        by_repo.setdefault(task["metadata"]["repo"], []).append(task)
    for group in by_repo.values():
        group.sort(key=lambda t: _stable_key(seed, t["id"]))

    # Proportional allocation with largest-remainder rounding, at least one per
    # repo so no stratum vanishes from a small subset.
    total = len(tasks)
    quotas = {repo: max(1, round(size * len(group) / total)) for repo, group in by_repo.items()}
    while sum(quotas.values()) > size:
        biggest = max(quotas, key=lambda r: (quotas[r], r))
        quotas[biggest] -= 1
    while sum(quotas.values()) < size:
        # Give the extra slot to the largest still-undersampled stratum.
        candidates = [r for r in quotas if quotas[r] < len(by_repo[r])]
        quotas[max(candidates, key=lambda r: (len(by_repo[r]) - quotas[r], r))] += 1

    picked = sorted(
        (task for repo, group in by_repo.items() for task in group[: quotas[repo]]),
        key=lambda t: t["id"],
    )
    subsets_dir = out_dir / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    id_list_path = subsets_dir / f"{name}.json"
    if id_list_path.exists():
        raise SystemExit(f"{id_list_path} already exists — frozen subsets are immutable")
    id_list_path.write_text(
        json.dumps(
            {
                "benchmark_id": spec.benchmark_id,
                "name": name,
                "size": len(picked),
                "seed": seed,
                "stratify_by": "repo",
                "ids": [t["id"] for t in picked],
            },
            indent=2,
        )
        + "\n"
    )
    task_file = out_dir / f"{spec.task_file_prefix}_{name}.jsonl"
    task_file.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in picked))
    unpinned = [t["id"] for t in picked if "@sha256:" not in t["metadata"]["image"]]
    print(f"froze {len(picked)} ids -> {id_list_path}")
    print(f"wrote task file      -> {task_file}")
    if unpinned:
        print(f"{len(unpinned)} images not yet pulled/pinned; run:")
        print(f"  pull-images --instance-ids {' '.join(unpinned)}")


def shard(spec: DatasetSpec, count: int) -> None:
    """Split the full board into `count` committed id-lists by
    `sorted(ids)[i::count]` — exactly the construction behind the code
    benchmarks' thirds (journal 08-03 §1), so every shard gets the same mix of
    repos and the lists partition the board. Immutable once written."""
    if count < 1:
        raise SystemExit("--count must be >= 1")
    tasks = _read_tasks(spec)
    ids = sorted(t["id"] for t in tasks)
    subsets_dir = spec.out_dir / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    paths = [subsets_dir / f"shard_{i:02d}.json" for i in range(count)]
    existing = [p for p in paths if p.exists()]
    if existing:
        raise SystemExit(f"{existing[0]} already exists — shards are immutable once written")
    for i, path in enumerate(paths):
        picked = ids[i::count]
        path.write_text(
            json.dumps(
                {
                    "benchmark_id": spec.benchmark_id,
                    "name": path.stem,
                    "size": len(picked),
                    "shard_index": i,
                    "shard_count": count,
                    "method": f"sorted(instance_ids)[{i}::{count}]",
                    "ids": picked,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"wrote {path} ({len(picked)} ids)")
    assert sorted(i for p in paths for i in _read_id_list(p)) == ids  # noqa: S101 - partition check
    print(f"{count} shards partition {len(ids)} instances exactly")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS),
        default="lite",
        help="which SWE-bench split to prepare (default: lite)",
    )
    sub = parser.add_subparsers(dest="phase", required=True)
    fetch_p = sub.add_parser("fetch", help="download the pinned dataset and write task files")
    fetch_p.add_argument("--revision", required=True, help="HF dataset revision (commit sha)")
    fetch_p.add_argument("--max-instances", type=int, default=None)
    pull_p = sub.add_parser("pull-images", help="pull per-instance images and pin digests")
    sel = pull_p.add_mutually_exclusive_group(required=True)
    sel.add_argument("--instance-ids", nargs="+")
    sel.add_argument("--subset", type=Path, help="a frozen id-list under subsets/")
    sel.add_argument("--all", action="store_true", help="every task in tasks.jsonl")
    freeze_p = sub.add_parser("freeze", help="freeze a repo-stratified subset + task file")
    freeze_p.add_argument("--name", required=True)
    freeze_p.add_argument("--size", type=int, required=True)
    freeze_p.add_argument("--seed", type=int, default=42)
    shard_p = sub.add_parser("shard", help="split the full board into N committed id-lists")
    shard_p.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    spec = DATASETS[args.dataset]

    if args.phase == "fetch":
        fetch(spec, args.revision, args.max_instances)
    elif args.phase == "pull-images":
        if args.all:
            ids = [t["id"] for t in _read_tasks(spec)]
        elif args.subset is not None:
            ids = _read_id_list(args.subset)
        else:
            ids = list(args.instance_ids)
        pull_images(spec, ids)
    elif args.phase == "freeze":
        freeze(spec, args.name, args.size, args.seed)
    elif args.phase == "shard":
        shard(spec, args.count)
    else:  # pragma: no cover
        parser.error(f"unknown phase {args.phase!r}")
        sys.exit(2)


if __name__ == "__main__":
    main()
