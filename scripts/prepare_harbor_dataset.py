#!/usr/bin/env python3
"""Prepare a Harbor Hub dataset as a qeval agent task set.

Harbor datasets are directories of tasks (``task.toml``, ``instruction.md``,
``environment/Dockerfile``, ``tests/``, ``solution/``). qeval needs one
``tasks.jsonl`` row per task (``qeval.agents.base.AgentTask``) plus committed
provenance, so the Harbor cell runs through the same ``qeval agent run``
machinery as every other board and pools by condition.

Phases, none triggered by anything else (spec 5: no silent downloads):

  download     `harbor datasets download <name@version>` (pinned Harbor env,
               infra/harbor) into datasets/raw/harbor/<dataset>/ — task
               definitions only (text + Dockerfiles, ~10–40 MB). Gitignored
               (upstream content, mixed licenses). No image is pulled.

  build        Read every task dir and write datasets/prepared/harbor/<slug>/
                 tasks.jsonl             AgentTask rows (gitignored, sha256'd)
                 prepare_manifest.json   dataset@version, Harbor version,
                                         counts per language, date window,
                                         image list, timeouts, network modes
                 subsets/all.json        committed id-lists (all; per language)
                 subsets/lang_<x>.json
               The task file's parent directory IS the benchmark id
               (qeval.agents.base.agent_benchmark_id), so <slug> must be a
               name that can never be confused with another board's.

  pull-images  `docker pull` the task images (the Dockerfile's FROM image for
               build-from-Dockerfile tasks, task.toml's environment.docker_image
               for prebuilt ones), record the resolved digests in the
               manifest. Harbor references the TAG at run time (the task
               files are not rewritten), so the digest is a record, not a
               pin — see notes/journal/2026-10-18.md. Select by id-list or
               --all. Multi-gigabyte; never run implicitly.

    python scripts/prepare_harbor_dataset.py download \\
        --dataset ibragim-badertdinov/swe-rebench-07-2026@2026-07
    python scripts/prepare_harbor_dataset.py build \\
        --dataset ibragim-badertdinov/swe-rebench-07-2026@2026-07 \\
        --slug swe-rebench-07-2026 --released-after 2026-04-21
    python scripts/prepare_harbor_dataset.py build \\
        --dataset datacurve/deep-swe-1-1 --slug deep-swe-1-1
    python scripts/prepare_harbor_dataset.py pull-images --slug swe-rebench-07-2026 \\
        --subset datasets/prepared/harbor/swe-rebench-07-2026/subsets/lang_python.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = Path("datasets/raw/harbor")
PREPARED_ROOT = Path("datasets/prepared/harbor")
HARBOR_INFRA = Path("infra/harbor")


def _harbor_version() -> str | None:
    text = (REPO_ROOT / HARBOR_INFRA / "pyproject.toml").read_text()
    match = re.search(r'"harbor==([^"]+)"', text)
    return match.group(1) if match else None


def _dataset_dir_name(dataset: str) -> str:
    """Harbor export mode writes <output-dir>/<dataset-name>/<task>/ where
    dataset-name is the registry name without the org and version."""
    name = dataset.split("@", 1)[0]
    return name.split("/", 1)[1] if "/" in name else name


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)  # noqa: S603


# --------------------------------------------------------------------------- #
# download
# --------------------------------------------------------------------------- #
def download(dataset: str, overwrite: bool) -> Path:
    if not (REPO_ROOT / HARBOR_INFRA / ".venv").exists():
        raise SystemExit(
            f"{HARBOR_INFRA}/.venv not synced — `cd {HARBOR_INFRA} && uv sync --locked`"
        )
    (REPO_ROOT / RAW_ROOT).mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv",
        "run",
        "--project",
        str(REPO_ROOT / HARBOR_INFRA),
        "harbor",
        "datasets",
        "download",
        dataset,
        "-o",
        str(REPO_ROOT / RAW_ROOT),
    ]
    if overwrite:
        cmd.append("--overwrite")
    _run(cmd)
    out = RAW_ROOT / _dataset_dir_name(dataset)
    print(f"downloaded task definitions -> {out}")
    return out


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def _dockerfile_from(dockerfile: Path) -> str | None:
    if not dockerfile.exists():
        return None
    for line in dockerfile.read_text().splitlines():
        if line.strip().upper().startswith("FROM "):
            parts = line.split()
            # FROM [--platform=...] image [AS name]
            images = [p for p in parts[1:] if not p.startswith("--")]
            return images[0] if images else None
    return None


def _as_utc(moment: datetime) -> datetime:
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=UTC)


def _created_at(config: dict) -> str | None:
    raw = config.get("created_at")
    if raw is None:
        return None
    if isinstance(raw, int | float):
        # SWE-rebench stores epoch milliseconds.
        seconds = raw / 1000 if raw > 1e11 else raw
        return datetime.fromtimestamp(seconds, tz=UTC).isoformat()
    try:
        return _as_utc(datetime.fromisoformat(str(raw).replace("Z", "+00:00"))).isoformat()
    except ValueError:
        return str(raw)


def to_agent_task(task_dir: Path, dataset: str) -> dict:
    toml = tomllib.loads((task_dir / "task.toml").read_text())
    instruction = (task_dir / "instruction.md").read_text()
    tests_config_path = task_dir / "tests" / "config.json"
    tests_config = json.loads(tests_config_path.read_text()) if tests_config_path.exists() else {}
    meta = toml.get("metadata") or {}
    env = toml.get("environment") or {}
    agent = toml.get("agent") or {}
    verifier = toml.get("verifier") or {}

    prebuilt = env.get("docker_image")
    image = prebuilt or _dockerfile_from(task_dir / "environment" / "Dockerfile")
    language = (meta.get("language") or tests_config.get("language") or "unknown").lower()
    repo = tests_config.get("repo") or meta.get("repository_url")
    base_commit = tests_config.get("base_commit") or meta.get("base_commit_hash")
    return {
        "id": task_dir.name,
        "prompt": instruction,
        # Harbor's verifier timeout from task.toml; the adapter restates it as
        # the job's override so the number that ran is the number recorded.
        "validator_timeout_seconds": float(verifier.get("timeout_sec", 600.0)),
        "metadata": {
            "validator": "harbor",
            "harbor_task_dir": str(task_dir.relative_to(REPO_ROOT)),
            "harbor_task_name": (toml.get("task") or {}).get("name", task_dir.name),
            "dataset": dataset,
            "language": language,
            "created_at": _created_at(tests_config),
            "image": image,
            "image_kind": "prebuilt" if prebuilt else "dockerfile",
            "agent_timeout_sec": agent.get("timeout_sec"),
            "agent_network_mode": agent.get("network_mode") or env.get("network_mode") or "public",
            "verifier_environment_mode": verifier.get("environment_mode"),
            "repo": repo,
            "base_commit": base_commit,
            "category": meta.get("category"),
        },
    }


def _write_subset(
    subsets_dir: Path, benchmark_id: str, name: str, method: str, ids: list[str]
) -> None:
    subsets_dir.mkdir(parents=True, exist_ok=True)
    (subsets_dir / f"{name}.json").write_text(
        json.dumps(
            {
                "benchmark_id": benchmark_id,
                "name": name,
                "size": len(ids),
                "method": method,
                "ids": sorted(ids),
            },
            indent=2,
        )
        + "\n"
    )


def build(dataset: str, slug: str, released_after: str | None) -> None:
    raw_dir = REPO_ROOT / RAW_ROOT / _dataset_dir_name(dataset)
    if not raw_dir.is_dir():
        raise SystemExit(f"{raw_dir} not found — run the download phase first")
    task_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir() and (p / "task.toml").exists())
    if not task_dirs:
        raise SystemExit(f"no task directories (with task.toml) under {raw_dir}")
    rows = [to_agent_task(d, dataset) for d in task_dirs]

    out_dir = REPO_ROOT / PREPARED_ROOT / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = out_dir / "tasks.jsonl"
    with tasks_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    languages = Counter(r["metadata"]["language"] for r in rows)
    dates = sorted(r["metadata"]["created_at"] for r in rows if r["metadata"]["created_at"])
    images = sorted({r["metadata"]["image"] for r in rows if r["metadata"]["image"]})
    too_early: list[str] = []
    if released_after:
        cutoff = _as_utc(datetime.fromisoformat(released_after))
        for r in rows:
            created = r["metadata"]["created_at"]
            if created is None or _as_utc(datetime.fromisoformat(created)) <= cutoff:
                too_early.append(r["id"])

    manifest = {
        "benchmark_id": slug,
        "dataset": dataset,
        "source": "harbor-hub",
        "harbor_version": _harbor_version(),
        "raw_dir": str(raw_dir.relative_to(REPO_ROOT)),
        "task_count": len(rows),
        "tasks_sha256": sha256_of(tasks_path),
        "languages": dict(sorted(languages.items())),
        "date_window": {"min": dates[0] if dates else None, "max": dates[-1] if dates else None},
        "tasks_without_date": sum(1 for r in rows if r["metadata"]["created_at"] is None),
        "released_after_filter": released_after,
        "tasks_violating_released_after": too_early,
        "image_count": len(images),
        "images": images,
        "image_kinds": dict(Counter(r["metadata"]["image_kind"] for r in rows)),
        "agent_timeout_sec": dict(Counter(str(r["metadata"]["agent_timeout_sec"]) for r in rows)),
        "verifier_timeout_sec": dict(Counter(str(r["validator_timeout_seconds"]) for r in rows)),
        "agent_network_mode": dict(Counter(r["metadata"]["agent_network_mode"] for r in rows)),
        "image_digests": {},
        "created_at": datetime.now(UTC).isoformat(),
        "validated_on_hardware": False,
    }
    (out_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    subsets_dir = out_dir / "subsets"
    _write_subset(subsets_dir, slug, "all", "every task in the dataset", [r["id"] for r in rows])
    for language in languages:
        _write_subset(
            subsets_dir,
            slug,
            f"lang_{language}",
            f"tasks whose language is {language}",
            [r["id"] for r in rows if r["metadata"]["language"] == language],
        )

    print(f"wrote {len(rows)} tasks -> {tasks_path}")
    print(f"languages: {dict(languages)}")
    print(f"date window: {manifest['date_window']} (no date: {manifest['tasks_without_date']})")
    if released_after:
        if too_early:
            print(
                f"WARNING: {len(too_early)} task(s) are not strictly after {released_after} "
                f"(or undated): {too_early[:5]}{' ...' if len(too_early) > 5 else ''}"
            )
        else:
            print(f"all {len(rows)} tasks post-date {released_after}")


# --------------------------------------------------------------------------- #
# pull-images
# --------------------------------------------------------------------------- #
def _read_tasks(slug: str) -> tuple[Path, list[dict]]:
    out_dir = REPO_ROOT / PREPARED_ROOT / slug
    tasks_path = out_dir / "tasks.jsonl"
    if not tasks_path.exists():
        raise SystemExit(f"{tasks_path} not found — run the build phase first")
    rows = [json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()]
    return out_dir, rows


def pull_images(slug: str, ids: list[str] | None) -> None:
    out_dir, rows = _read_tasks(slug)
    manifest_path = out_dir / "prepare_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    wanted = {r["id"] for r in rows} if ids is None else set(ids)
    images = sorted(
        {r["metadata"]["image"] for r in rows if r["id"] in wanted and r["metadata"]["image"]}
    )
    print(f"{len(images)} image(s) for {len(wanted)} task(s)")
    digests: dict[str, str] = manifest.get("image_digests") or {}
    for image in images:
        _run(["docker", "pull", image])
        proc = subprocess.run(  # noqa: S603, S607
            ["docker", "image", "inspect", image, "--format", "{{index .RepoDigests 0}}"],
            capture_output=True,
            text=True,
            check=True,
        )
        digests[image] = proc.stdout.strip()
        print(f"  {image} -> {digests[image]}")
    manifest["image_digests"] = digests
    manifest["images_pulled_at"] = datetime.now(UTC).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def _read_id_list(path: Path) -> list[str]:
    doc = json.loads(path.read_text())
    ids = doc.get("ids") if isinstance(doc, dict) else None
    if not isinstance(ids, list) or not ids:
        raise SystemExit(f"{path} has no non-empty 'ids' list")
    return [str(i) for i in ids]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="phase", required=True)
    dl = sub.add_parser("download", help="download task definitions (no images)")
    dl.add_argument("--dataset", required=True, help="Harbor Hub name@version")
    dl.add_argument("--overwrite", action="store_true")
    bd = sub.add_parser("build", help="write tasks.jsonl, manifest and subsets")
    bd.add_argument("--dataset", required=True)
    bd.add_argument("--slug", required=True, help="prepared dir name = benchmark id")
    bd.add_argument(
        "--released-after",
        default=None,
        help="ISO date; warn about tasks created on/before it (model release date)",
    )
    pl = sub.add_parser("pull-images", help="docker pull task images, record digests")
    pl.add_argument("--slug", required=True)
    sel = pl.add_mutually_exclusive_group(required=True)
    sel.add_argument("--subset", type=Path, help="committed id-list JSON")
    sel.add_argument("--ids", nargs="+")
    sel.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.phase == "download":
        download(args.dataset, args.overwrite)
    elif args.phase == "build":
        build(args.dataset, args.slug, args.released_after)
    elif args.phase == "pull-images":
        ids = None if args.all else (_read_id_list(args.subset) if args.subset else args.ids)
        pull_images(args.slug, ids)


if __name__ == "__main__":
    sys.exit(main())
