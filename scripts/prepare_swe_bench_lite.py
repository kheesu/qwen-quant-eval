#!/usr/bin/env python3
"""Prepare SWE-bench Lite as an agent task set (spec 21.2).

Two explicit phases, neither triggered by anything else (spec 5: no silent
downloads):

  fetch        Download princeton-nlp/SWE-bench_Lite at a *pinned* HF revision
               and write, under datasets/prepared/swe-bench-lite/:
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

    python scripts/prepare_swe_bench_lite.py fetch \
        --revision 6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2
    python scripts/prepare_swe_bench_lite.py pull-images \
        --instance-ids sympy__sympy-20590 django__django-11039
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

HF_REPO = "princeton-nlp/SWE-bench_Lite"
HF_SPLIT = "test"
OUT_DIR = Path("datasets/prepared/swe-bench-lite")

# Same wall-clock ceiling mini-SWE-agent's own swebench batch runner allows a
# single evaluation; the official harness reports >30-minute instances as
# errors anyway.
VALIDATOR_TIMEOUT_SECONDS = 1800.0


def docker_image_for(instance_id: str) -> str:
    """The official prebuilt per-instance image, exactly as mini-SWE-agent's
    swebench runner derives it (run/benchmarks/swebench.py in the vendored
    checkout): `__` is not a legal docker tag character upstream, so SWE-bench
    publishes with the `_1776_` substitution."""
    return (
        f"docker.io/swebench/sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}:latest".lower()
    )


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_agent_task(row: dict) -> dict:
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
            "instances_path": str(OUT_DIR / "instances.jsonl"),
            "image": docker_image_for(row["instance_id"]),
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "version": row.get("version", ""),
        },
    }


def fetch(revision: str, max_instances: int | None) -> None:
    try:
        import datasets  # noqa: PLC0415 - lazy, matching qeval.external.converters
    except ImportError as exc:
        raise SystemExit(
            "the `datasets` package is not installed — run `uv sync --group prepare`"
        ) from exc

    ds = datasets.load_dataset(HF_REPO, split=HF_SPLIT, revision=revision)
    rows = sorted((dict(r) for r in ds), key=lambda r: r["instance_id"])
    if max_instances is not None:
        rows = rows[:max_instances]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    instances_path = OUT_DIR / "instances.jsonl"
    tasks_path = OUT_DIR / "tasks.jsonl"
    with instances_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with tasks_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(to_agent_task(row), ensure_ascii=False) + "\n")

    manifest = {
        "benchmark_id": "swe-bench-lite",
        "hf_repo": HF_REPO,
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
    (OUT_DIR / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(rows)} instances -> {instances_path}")
    print(f"wrote {len(rows)} tasks     -> {tasks_path}")


def pull_images(instance_ids: list[str]) -> None:
    tasks_path = OUT_DIR / "tasks.jsonl"
    manifest_path = OUT_DIR / "prepare_manifest.json"
    if not tasks_path.exists():
        raise SystemExit(f"{tasks_path} not found — run the fetch phase first")
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
    by_id = {t["id"]: t for t in tasks}
    unknown = [iid for iid in instance_ids if iid not in by_id]
    if unknown:
        raise SystemExit(f"instance ids not in tasks.jsonl: {unknown}")

    manifest = json.loads(manifest_path.read_text())
    for iid in instance_ids:
        image = by_id[iid]["metadata"]["image"]
        tag = image.split("@", 1)[0]
        print(f"pulling {tag} ...", flush=True)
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

    with tasks_path.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(json.dumps(task, ensure_ascii=False) + "\n")
    manifest["tasks_sha256"] = sha256_of(tasks_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"updated {tasks_path} and {manifest_path}")

    # Frozen subset task files are derived from tasks.jsonl — propagate the
    # digest pins so a freeze taken before the pull doesn't keep floating tags.
    pinned_by_id = {t["id"]: t["metadata"]["image"] for t in tasks}
    for frozen in sorted(OUT_DIR.glob("swe_bench_lite_*.jsonl")):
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


def freeze(name: str, size: int, seed: int) -> None:
    """Freeze a repo-stratified subset: a committed id-list under subsets/
    (immutable, like every other frozen subset) plus a runnable task file
    `swe_bench_lite_<name>.jsonl` whose stem gives the run a subset-specific
    benchmark id — a subset cell must never pool with a full-board cell."""
    tasks_path = OUT_DIR / "tasks.jsonl"
    if not tasks_path.exists():
        raise SystemExit(f"{tasks_path} not found — run the fetch phase first")
    tasks = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]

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
    subsets_dir = OUT_DIR / "subsets"
    subsets_dir.mkdir(parents=True, exist_ok=True)
    id_list_path = subsets_dir / f"{name}.json"
    if id_list_path.exists():
        raise SystemExit(f"{id_list_path} already exists — frozen subsets are immutable")
    id_list_path.write_text(
        json.dumps(
            {
                "benchmark_id": "swe-bench-lite",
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
    task_file = OUT_DIR / f"swe_bench_lite_{name}.jsonl"
    task_file.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in picked))
    unpinned = [t["id"] for t in picked if "@sha256:" not in t["metadata"]["image"]]
    print(f"froze {len(picked)} ids -> {id_list_path}")
    print(f"wrote task file      -> {task_file}")
    if unpinned:
        print(f"{len(unpinned)} images not yet pulled/pinned; run:")
        print(f"  pull-images --instance-ids {' '.join(unpinned)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    fetch_p = sub.add_parser("fetch", help="download the pinned dataset and write task files")
    fetch_p.add_argument("--revision", required=True, help="HF dataset revision (commit sha)")
    fetch_p.add_argument("--max-instances", type=int, default=None)
    pull_p = sub.add_parser("pull-images", help="pull per-instance images and pin digests")
    pull_p.add_argument("--instance-ids", nargs="+", required=True)
    freeze_p = sub.add_parser("freeze", help="freeze a repo-stratified subset + task file")
    freeze_p.add_argument("--name", required=True)
    freeze_p.add_argument("--size", type=int, required=True)
    freeze_p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.phase == "fetch":
        fetch(args.revision, args.max_instances)
    elif args.phase == "pull-images":
        pull_images(args.instance_ids)
    elif args.phase == "freeze":
        freeze(args.name, args.size, args.seed)
    else:  # pragma: no cover
        parser.error(f"unknown phase {args.phase!r}")
        sys.exit(2)


if __name__ == "__main__":
    main()
