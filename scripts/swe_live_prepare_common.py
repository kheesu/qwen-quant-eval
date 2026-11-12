"""Shared phase helpers for scripts/prepare_swe_bench_live.py and
scripts/prepare_swe_rebench.py: hashing, task-file IO, the digest-pinning
image pull (resumable; persisted after every pull) and id-list IO.

Kept next to the scripts rather than in the package because it shells out to
docker, exactly like scripts/prepare_swe_bench_lite.py, whose pull-images
phase this generalises. Pure logic (converters, the date rule) lives in
qeval.external.swe_live and is unit-tested there.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(f"{path} not found — run the fetch phase first")
    # Iterate on "\n" only: str.splitlines() also breaks on U+2028/U+2029 and
    # the ASCII separators, which occur inside MultiLang problem statements.
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_id_list(path: Path) -> list[str]:
    doc = json.loads(Path(path).read_text())
    ids = doc.get("ids") if isinstance(doc, dict) else None
    if not isinstance(ids, list) or not ids:
        raise SystemExit(f"{path} has no non-empty 'ids' list")
    return [str(i) for i in ids]


def write_id_list(path: Path, document: dict[str, Any]) -> None:
    """Frozen id-lists are immutable once written (same rule as the Verified
    shards): a changed subset is a new file with a new name."""
    if path.exists():
        existing = json.loads(path.read_text())
        if existing.get("ids") == document.get("ids"):
            print(f"unchanged {path} ({len(document['ids'])} ids)")
            return
        raise SystemExit(f"{path} already exists with different ids — frozen subsets are immutable")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
    print(f"wrote {path} ({len(document['ids'])} ids)")


def load_manifest(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "prepare_manifest.json"
    if not path.exists():
        raise SystemExit(f"{path} not found — run the fetch phase first")
    return json.loads(path.read_text())


def save_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    (out_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def pin_digest(tag: str) -> str:
    """`docker pull` a tag and return its immutable ``repo@sha256:...`` form.
    Refuses to return anything unpinned."""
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
    return pinned


def image_size_bytes(image: str) -> int | None:
    proc = subprocess.run(  # noqa: S603, S607
        ["docker", "image", "inspect", image, "--format", "{{.Size}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(proc.stdout.strip()) if proc.returncode == 0 else None
    except ValueError:
        return None


def pull_images(out_dir: Path, instance_ids: list[str]) -> None:
    """Pull the per-instance images for ``instance_ids`` and rewrite the
    tasks' ``metadata.image`` from the floating ``:latest`` tag to the digest,
    persisting tasks.jsonl + prepare_manifest.json after EVERY pull so a
    300-image pull that dies at image 200 keeps 199 pins. Already-pinned
    tasks are skipped, which is what makes the phase resumable."""
    tasks_path = out_dir / "tasks.jsonl"
    tasks = read_jsonl(tasks_path)
    by_id = {t["id"]: t for t in tasks}
    unknown = [iid for iid in instance_ids if iid not in by_id]
    if unknown:
        raise SystemExit(f"instance ids not in {tasks_path}: {unknown[:5]}")
    manifest = load_manifest(out_dir)
    manifest.setdefault("image_digests", {})
    manifest.setdefault("image_size_bytes", {})
    todo = [iid for iid in instance_ids if "@sha256:" not in by_id[iid]["metadata"]["image"]]
    print(f"{len(instance_ids) - len(todo)} already pinned, {len(todo)} to pull")
    for n, iid in enumerate(todo, 1):
        tag = by_id[iid]["metadata"]["image"]
        print(f"[{n}/{len(todo)}] {iid}", flush=True)
        pinned = pin_digest(tag)
        by_id[iid]["metadata"]["image"] = pinned
        manifest["image_digests"][iid] = pinned
        size = image_size_bytes(pinned)
        if size is not None:
            manifest["image_size_bytes"][iid] = size
        print(f"pinned {iid} -> {pinned}" + (f" ({size / 2**30:.2f} GiB)" if size else ""))
        write_jsonl(tasks_path, tasks)
        manifest["tasks_sha256"] = sha256_of(tasks_path)
        save_manifest(out_dir, manifest)
    print(f"updated {tasks_path} and {out_dir / 'prepare_manifest.json'}")


def pinned_rows_for(
    out_dir: Path, instance_ids: list[str], image_columns: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Upstream rows for ``instance_ids`` with their image column(s) replaced
    by the digest pinned in tasks.jsonl — the dataset the gold-patch
    validation runs on. Refuses unpinned instances: validating the gold patch
    in a different container from the one the agent will get proves nothing."""
    tasks = {t["id"]: t for t in read_jsonl(out_dir / "tasks.jsonl")}
    rows = {r["instance_id"]: r for r in read_jsonl(out_dir / "instances.jsonl")}
    out = []
    for iid in instance_ids:
        image = tasks[iid]["metadata"]["image"]
        if "@sha256:" not in image:
            raise SystemExit(f"{iid}: image not digest-pinned ({image}); run pull-images first")
        row = dict(rows[iid])
        for column in image_columns:
            row[column] = image
        out.append(row)
    return out


def intersect_gold_runs(per_run_passed: list[set[str]], requested: list[str]) -> dict[str, Any]:
    """Instances whose gold patch passed in EVERY run (the maintainers'
    recommendation: run gold three times and drop what flakes), with the
    drop list kept so the denominator change is auditable."""
    if not per_run_passed:
        raise SystemExit("no gold-validation runs to intersect")
    stable = set(requested)
    for passed in per_run_passed:
        stable &= passed
    return {
        "requested": len(requested),
        "runs": len(per_run_passed),
        "passed_per_run": [len(p & set(requested)) for p in per_run_passed],
        "stable_ids": sorted(stable),
        "dropped_ids": sorted(set(requested) - stable),
    }
