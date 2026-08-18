#!/usr/bin/env python3
"""Drive the LLM judge over the blinded AGENT trajectory-pair pack.

The agent sibling of judge_trace_pack.py, against the pre-registered rubric
notes/agent_trace_rubric.md (2026-08-19). Rebuilds the pack deterministically
from the ladder60 runs (selection by condition), judges per-trajectory codes
once per side and pair-level choices twice with A/B swapped, and writes
`judge_agent_coding.<model>.csv`, `judge_agent_raw.<model>.jsonl` (append-only
resume log — the one non-regenerable artifact) and
`judge_agent_report.<model>.md` under reports/agent_trace_pairs/. The unblind
key and pack counts are written once alongside.

    export OPENAI_API_KEY=...
    uv run python scripts/evaluations/judge_agent_trace_pack.py \
      --api-style openai --endpoint https://api.openai.com/v1 \
      --model gpt-5.6-sol --temperature -1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

from qeval.analysis.agent_trace_pairs import (
    AGENT_SALT,
    AgentTracePair,
    build_agent_pairs,
    pack_key,
)
from qeval.judges.agent_trace_pack import (
    csv_columns,
    enumerate_calls,
    judge_pairs,
    render_agent_judge_report,
)
from qeval.judges.client import JudgeClient

REFERENCE = "BF16"
TARGET = "IQ2_M"
CONTROL = "Q4_K_M"


def build_pack(
    runs_root: Path, salt: str
) -> tuple[list[AgentTracePair], dict[str, dict[str, int]]]:
    """The registered pack: all IQ2_M both-resolved + discordant + 6 both-failed,
    and 15 Q4_K_M both-resolved control pairs."""
    run_dirs = sorted(p for p in runs_root.iterdir() if p.is_dir())
    target_pairs, target_counts = build_agent_pairs(
        run_dirs,
        reference_rung=REFERENCE,
        comparison_rung=TARGET,
        both_pass_count=None,
        both_fail_count=6,
        include_discordant=True,
        salt=salt,
    )
    control_pairs, control_counts = build_agent_pairs(
        run_dirs,
        reference_rung=REFERENCE,
        comparison_rung=CONTROL,
        both_pass_count=15,
        both_fail_count=0,
        include_discordant=False,
        salt=salt,
    )
    counts = {
        f"{REFERENCE}-vs-{TARGET}": target_counts,
        f"{REFERENCE}-vs-{CONTROL}": control_counts,
    }
    return [*target_pairs, *control_pairs], counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://api.openai.com/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-style", choices=["local", "openai"], default="openai")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=-1.0)
    parser.add_argument("--salt", default=AGENT_SALT)
    parser.add_argument("--trace-chars", type=int, default=36000)
    parser.add_argument("--pair-chars", type=int, default=30000)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-budget", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/agent_trace_pairs"))
    args = parser.parse_args()

    pairs, counts = build_pack(args.runs, args.salt)
    print(f"{len(pairs)} pairs to judge; category counts: {json.dumps(counts)}")
    args.output.mkdir(parents=True, exist_ok=True)
    key_path = args.output / "UNBLIND_KEY.json"
    if not key_path.exists():
        key_path.write_text(json.dumps({"counts": counts, "pairs": pack_key(pairs)}, indent=2))

    api_key = None
    if args.api_style == "openai":
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise SystemExit(
                f"--api-style openai needs the key in ${args.api_key_env} — keys are "
                "read from the environment, never from config or flags"
            )
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    client = JudgeClient(
        args.endpoint,
        args.model,
        args.output / f"judge_agent_raw.{slug}.jsonl",
        api_style=args.api_style,
        api_key=api_key,
        max_tokens=args.max_tokens,
        reasoning_budget=args.reasoning_budget,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    annotator = f"judge:{args.model}@{args.endpoint}"
    today = datetime.now(UTC).date().isoformat()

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

    coding_path = args.output / f"judge_agent_coding.{slug}.csv"
    with coding_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns())
        writer.writeheader()
        writer.writerows(rows)

    judge_note = (
        "The judge is an independent API model — not a rung of this ladder."
        if args.api_style == "openai"
        else "The judge model is the reference rung itself, a stated limitation."
    )
    report = render_agent_judge_report(
        judged,
        target_comparison=f"{REFERENCE}-vs-{TARGET}",
        control_comparison=f"{REFERENCE}-vs-{CONTROL}",
        judge_identity=annotator,
        judge_note=judge_note,
    )
    report_path = args.output / f"judge_agent_report.{slug}.md"
    report_path.write_text(report)
    print(f"wrote {coding_path} ({len(rows)} rows) and {report_path}")


if __name__ == "__main__":
    main()
