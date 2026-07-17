#!/usr/bin/env python3
"""Freeze a fixed, stratified example-id subset from a prepared dataset.

Writes a JSON id-list to datasets/prepared/<benchmark>/subsets/<name>.json — an
immutable subset that can never drift with the upstream benchmark (spec 8.5).
Deterministic: selection is a seeded shuffle within each stratum, so the same
inputs always produce the same subset.

    python scripts/freeze_subset.py \
        --benchmark mmlu-pro --name screen_200 --size 200 \
        --stratify-by category --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def _stable_key(seed: int, example_id: str) -> str:
    return hashlib.sha256(f"{seed}:{example_id}".encode()).hexdigest()


def freeze(benchmark: str, name: str, size: int, stratify_by: str | None, seed: int) -> Path:
    base = Path("datasets/prepared") / benchmark
    examples_path = base / "examples.jsonl"
    if not examples_path.exists():
        raise SystemExit(f"{examples_path} not found — run `qeval benchmark prepare` first")

    by_stratum: dict[str, list[str]] = defaultdict(list)
    # Iterate on physical "\n" lines only. str.splitlines() also breaks on
    # U+2028/U+2029, which are valid unescaped inside JSON strings (some MMLU-Pro
    # questions contain them) and would corrupt a row mid-parse.
    with examples_path.open(encoding="utf-8") as fh:
        lines = fh.read().split("\n")
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        stratum = str(row.get("metadata", {}).get(stratify_by, "_all")) if stratify_by else "_all"
        by_stratum[stratum].append(row["id"])

    # Sort each stratum by a seeded stable key, then round-robin across strata
    # until we hit the target size — keeps the subset balanced across strata.
    for ids in by_stratum.values():
        ids.sort(key=lambda i: _stable_key(seed, i))
    strata = sorted(by_stratum)
    selected: list[str] = []
    idx = 0
    while len(selected) < size and any(by_stratum[s] for s in strata):
        s = strata[idx % len(strata)]
        if by_stratum[s]:
            selected.append(by_stratum[s].pop(0))
        idx += 1
    selected.sort()

    out_dir = base / "subsets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{name}.json"
    out_path.write_text(json.dumps(selected, indent=2) + "\n")
    print(f"wrote {out_path} ({len(selected)} ids, {len(strata)} strata, seed {seed})")
    return out_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--stratify-by", default=None, help="metadata key to balance across")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    freeze(args.benchmark, args.name, args.size, args.stratify_by, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
