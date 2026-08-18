#!/usr/bin/env python3
"""Drive the LLM judge over the blinded trace-pair pack.

Rebuilds the pack deterministically (same specs, salt and controls as
trace_annotation_pack.py — the documents on disk are never re-read), then:

1. codes every unique trace once against the rubric (per-trace prompts carry
   no pairing, so no position bias; traces shared between comparisons are
   judged once and reused),
2. runs each pair's forced choice twice with A/B swapped; only
   order-consistent verdicts count,
3. writes `judge_coding.<model>.csv` (blind rows, rubric column order),
   `judge_raw.<model>.jsonl` (every raw call, append-only — reruns resume
   from it) and `judge_report.<model>.md` (the pre-registered analysis,
   unblinded). Outputs are namespaced by judge model so one judge's resume
   log can never replay another's verdicts, and two judges' sheets can
   coexist for agreement checks.

The preferred judge is an INDEPENDENT API model (rubric amendment 2026-08-17)
— it is not a party to the comparison:

    export OPENAI_API_KEY=...   # read from the environment, never from config
    uv run python scripts/evaluations/judge_trace_pack.py \
      --api-style openai --endpoint https://api.openai.com/v1 --model gpt-4.1

The fallback, when no API access is available, is a local rung served on
llama.cpp (a stated limitation the report header then carries):

    CUDA_VISIBLE_DEVICES=5 .vendor/llama.cpp/build-cuda/bin/llama-server \
      -m models/qwen36-27b-gguf-bf16/BF16/Qwen3.6-27B-BF16-00001-of-00002.gguf \
      --port 8090 -ngl 99 -c 65536 --parallel 2
    uv run python scripts/evaluations/judge_trace_pack.py

`--api-style openai` sends `max_completion_tokens`, drops the llama.cpp-only
`reasoning_budget_tokens`, and authenticates with the key named by
`--api-key-env`. Reasoning-tier API models that reject a temperature can be
accommodated with `--temperature -1` (omit the field).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from qeval.analysis.paper_pack import ALL_SPECS, REFERENCE_RUNG, RUNGS
from qeval.analysis.trace_pairs import DEFAULT_SALT, TracePair, build_pairs
from qeval.judges.client import JudgeClient
from qeval.judges.trace_pack import (
    csv_columns,
    enumerate_calls,
    judge_pairs,
    render_judge_report,
)


def judge_pack(args: argparse.Namespace) -> None:
    spec = next((s for s in ALL_SPECS if s.benchmark_id == args.benchmark), None)
    if spec is None:
        raise SystemExit(f"no condition spec for {args.benchmark!r}")
    run_dirs = sorted(p for p in args.runs.iterdir() if p.is_dir())
    out_dir = args.output / spec.benchmark_id
    out_dir.mkdir(parents=True, exist_ok=True)

    comparisons = args.comparison or [r for r in RUNGS if r != args.reference]
    pairs: list[TracePair] = []
    for rung in comparisons:
        built, _ = build_pairs(
            run_dirs,
            spec,
            reference_rung=args.reference,
            comparison_rung=rung,
            controls_per_category=args.controls,
            salt=args.salt,
        )
        pairs.extend(built)
    print(f"{len(pairs)} pairs to judge")

    api_key = None
    if args.api_style == "openai":
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise SystemExit(
                f"--api-style openai needs the key in ${args.api_key_env} — keys are "
                "read from the environment, never from config or flags"
            )
    # Every output is namespaced by the judge model: a resume log must never
    # replay one judge's verdicts as another's, and two judges' sheets must be
    # able to coexist for agreement checks.
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    client = JudgeClient(
        args.endpoint,
        args.model,
        out_dir / f"judge_raw.{slug}.jsonl",
        api_style=args.api_style,
        api_key=api_key,
        max_tokens=args.max_tokens,
        reasoning_budget=args.reasoning_budget,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    annotator = f"judge:{args.model}@{args.endpoint}"
    today = datetime.now(UTC).date().isoformat()

    # Enumerate every call, resolve them concurrently, then assemble — the
    # assembly (shared with the paper pack) consumes pure cache hits.
    trace_calls, pair_calls = enumerate_calls(
        pairs, trace_chars=args.trace_chars, pair_chars=args.pair_chars
    )
    client.prefetch({**trace_calls, **pair_calls}, args.workers, "judging")
    rows, judged = judge_pairs(
        pairs,
        client.complete,
        trace_chars=args.trace_chars,
        pair_chars=args.pair_chars,
        annotator=annotator,
        date=today,
    )

    coding_path = out_dir / f"judge_coding.{slug}.csv"
    with coding_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns())
        writer.writeheader()
        writer.writerows(rows)

    judge_note = (
        "The judge is an independent API model — not a rung of this ladder."
        if args.api_style == "openai"
        else "The judge model is the reference rung itself, a stated limitation: "
        "it may prefer traces that resemble its own."
    )
    report = render_judge_report(
        judged,
        target_comparison=f"{args.reference}-vs-{args.target}",
        judge_identity=annotator,
        judge_note=judge_note,
    )
    report_path = out_dir / f"judge_report.{slug}.md"
    report_path.write_text(report)
    print(f"wrote {coding_path} ({len(rows)} rows) and {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--model", default="qwen36-27b-gguf-bf16")
    parser.add_argument(
        "--api-style",
        choices=["local", "openai"],
        default="local",
        help="openai: Authorization header, max_completion_tokens, no llama.cpp extras",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="name of the environment variable holding the API key (openai style only)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature; negative omits the field (reasoning-tier API models)",
    )
    parser.add_argument("--benchmark", default="livecodebench")
    parser.add_argument("--reference", default=REFERENCE_RUNG)
    parser.add_argument("--comparison", action="append")
    parser.add_argument("--target", default="IQ2_M", help="the significant comparison rung")
    parser.add_argument("--controls", type=int, default=6)
    parser.add_argument("--salt", default=DEFAULT_SALT)
    parser.add_argument("--trace-chars", type=int, default=24000)
    parser.add_argument("--pair-chars", type=int, default=16000)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-budget", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="concurrent judge calls (1 = sequential; calls are independent by construction)",
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/trace_pairs"))
    judge_pack(parser.parse_args())


if __name__ == "__main__":
    main()
