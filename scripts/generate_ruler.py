#!/usr/bin/env python3
"""Generate the repository-owned RULER-style synthetic long-context dataset.

No network, no external mirror: task shapes are produced deterministically by
qeval.benchmarks.ruler_synthetic (project map §6 / §12.1). Writes
datasets/prepared/ruler/examples.jsonl (gitignored) plus a committed
prepare_manifest.json recording exactly how it was generated.

    uv run python scripts/generate_ruler.py
    uv run python scripts/generate_ruler.py --lengths 4096 16384 32768 --samples-per-task 4

NOTE on lengths: the haystack is sized by a word-count estimate, not the Qwen
tokenizer (which is a download, out of scope for this offline generator). The
nominal target is recorded per example; an exact-tokenizer re-alignment is a
deliberate follow-up before quoting precise context-length figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from qeval.benchmarks.ruler_synthetic import generate_ruler_examples
from qeval.schemas import Example

DEFAULT_LENGTHS = [4096, 16384, 32768, 65536, 131072]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lengths", type=int, nargs="+", default=DEFAULT_LENGTHS)
    parser.add_argument("--samples-per-task", type=int, default=2)
    parser.add_argument("--seed", type=str, default="ruler-v1")
    parser.add_argument("--out", type=Path, default=Path("datasets/prepared/ruler"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    examples_path = args.out / "examples.jsonl"

    written = 0
    h = hashlib.sha256()
    with examples_path.open("w", encoding="utf-8") as fh:
        for record in generate_ruler_examples(
            lengths=args.lengths, samples_per_task=args.samples_per_task, seed=args.seed
        ):
            Example.model_validate(record)  # fail loud on a malformed example
            line = json.dumps(record, ensure_ascii=False)
            fh.write(line + "\n")
            h.update((line + "\n").encode("utf-8"))
            written += 1

    manifest = {
        "benchmark_id": "ruler",
        "generator": "qeval.benchmarks.ruler_synthetic.generate_ruler_examples",
        "source": "repository-owned (RULER-style, offline synthetic)",
        "design_reference": "NVIDIA/RULER",
        "license": "repository-owned",
        "seed": args.seed,
        "lengths": args.lengths,
        "samples_per_task": args.samples_per_task,
        "examples_path": str(examples_path),
        "examples_sha256": h.hexdigest(),
        "row_count": written,
        "length_basis": "word_estimate",
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        "validated_on_hardware": False,
    }
    (args.out / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {written} examples to {examples_path}")
    print(f"sha256={h.hexdigest()}")


if __name__ == "__main__":
    main()
