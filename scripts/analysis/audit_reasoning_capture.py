"""Did vLLM's qwen3 reasoning parser ever discard recorded deliberation?

Experiment 1's probe server returned ``reasoning_content=''`` on every sample
while the model was demonstrably thinking: ``--reasoning-parser qwen3`` needs an
opening ``<think>`` tag, the chat template pre-opens one as the generation
prompt, so the parser stripped the deliberation and dropped it. Every recorded
vLLM ``server_command.json`` in the results tree carries that flag, which raised
the question of whether any committed reasoning-length number was measured
through the same hole.

This answers it by direct measurement rather than by reading flags: for each
engine, the fraction of recorded assistant messages that actually carry
non-empty ``reasoning_content``, on the same harness and benchmark.

Answer on this tree: no. vLLM-served trajectories carry reasoning on 99.9% of
assistant messages, llama.cpp on 100%, with near-identical length
distributions. The probe's loss was specific to the probe's serving
configuration, and no committed number is affected. The final board is
llama.cpp throughout and has no zero-reasoning rows at all.

    python scripts/analysis/audit_reasoning_capture.py [--sample N]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
RESULTS = Path("/mnt/dsc_capstone_shared/team3/results")


def message_stats(paths: list[Path]) -> tuple[int, int, list[int], int]:
    """(assistant messages, those with reasoning, their lengths, unreadable files)."""
    n_assistant = n_with = unreadable = 0
    lengths: list[int] = []
    for path in paths:
        try:
            native = json.loads(path.read_text()).get("native_trajectory")
        except (OSError, json.JSONDecodeError):
            unreadable += 1
            continue
        if not isinstance(native, dict):
            unreadable += 1
            continue
        for msg in native.get("messages", []):
            if msg.get("role") != "assistant":
                continue
            n_assistant += 1
            text = (msg.get("reasoning_content") or "").strip()
            if text:
                n_with += 1
                lengths.append(len(text))
    return n_assistant, n_with, lengths, unreadable


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=int, default=150, help="trajectories per engine")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = ap.parse_args()

    rng = random.Random(0)
    groups = {
        # every recorded vLLM server command carries --reasoning-parser qwen3
        "vLLM (parser on)": sorted(args.results.glob("*vllm*/**/trajectory_*.json")),
        # same harness and benchmark, llama.cpp-served
        "llama.cpp (mini)": sorted(args.runs.glob("*llama-cpp*mini-swe-agent*/trajectory_*.json")),
    }

    print(
        f"{'engine':20s} {'files':>6} {'sampled':>8} {'assistant':>10} "
        f"{'with reasoning':>15} {'median':>8} {'p90':>8}"
    )
    for label, paths in groups.items():
        if not paths:
            print(f"{label:20s} {'0':>6}   no trajectories found")
            continue
        sample = rng.sample(paths, min(args.sample, len(paths)))
        n_assistant, n_with, lengths, unreadable = message_stats(sample)
        pct = 100 * n_with / n_assistant if n_assistant else float("nan")
        ordered = sorted(lengths)
        p90 = ordered[int(0.9 * (len(ordered) - 1))] if ordered else 0
        note = f"  ({unreadable} unreadable)" if unreadable else ""
        print(
            f"{label:20s} {len(paths):6d} {len(sample):8d} {n_assistant:10d} "
            f"{n_with:10d} ({pct:4.1f}%) {median(ordered) if ordered else 0:8.0f} {p90:8d}{note}"
        )


if __name__ == "__main__":
    main()
