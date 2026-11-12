#!/usr/bin/env python3
"""Drive the LLM judge over the blinded failure-attribution pack of the final
SWE-bench Verified board (rubric notes/failure_attribution_rubric.md).

Builds the pack deterministically from Part A's `reports/final_verified/`
artifacts plus the trajectory files, writes `UNBLIND_KEY.json` once, judges
each item in the requested conditions (one call each; bisect is sequential),
and writes `judge_failure_sheet.<model>.csv`, `judge_failure_judged.<model>.jsonl`
and `judge_failure_report.<model>.md` under reports/final_verified/judge/.
`judge_failure_raw.<model>.jsonl` is the append-only resume log — the one
non-regenerable artifact.

    uv run python scripts/evaluations/judge_failure_attribution.py --dry-run --limit 2
    uv run python scripts/evaluations/judge_failure_attribution.py --export-human-sheet
    export OPENAI_API_KEY=...
    uv run python scripts/evaluations/judge_failure_attribution.py \
      --model gpt-5.6-luna --conditions main,blind
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from datetime import UTC, datetime
from pathlib import Path

from qeval.analysis.failure_pack import (
    FAILURE_SALT,
    PackItem,
    build_failure_pack,
    pack_key,
)
from qeval.analysis.final_board import BOARD_PROFILE
from qeval.analysis.step_pipeline import validation_log_dir
from qeval.judges.failure_attribution import (
    CONDITIONS,
    enumerate_calls,
    failure_prompt,
    judge_pack,
    sheet_columns,
    sheet_rows,
)
from qeval.judges.failure_stats import render_failure_report, unblind

HUMAN_COLUMNS = [
    "pack_id",
    "annotator",
    "date",
    "critical_step",
    "root_cause",
    "recoverable_at_cut",
    "localization_reached",
    "confidence",
    "outcome_guess",
    "evidence",
    "secondary",
    "notes",
    "minutes",
]


def _human_item_markdown(item: PackItem) -> str:
    """Exactly the judge's blind-condition view, for the human annotator."""
    return failure_prompt(item, condition="blind").split("Respond with ONLY a JSON object", 1)[0]


def export_human_pack(items: list[PackItem], output: Path) -> None:
    pack_dir = output / "human_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    chosen = sorted((it for it in items if "calibration" in it.sets), key=lambda it: it.pack_id)
    for it in chosen:
        (pack_dir / f"{it.pack_id}.md").write_text(_human_item_markdown(it))
    sheet = output / "human_calibration_sheet.csv"
    if not sheet.exists():
        with sheet.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=HUMAN_COLUMNS)
            writer.writeheader()
            for it in chosen:
                writer.writerow({"pack_id": it.pack_id})
    (pack_dir / "README.md").write_text(
        "# Human calibration pack\n\n"
        f"{len(chosen)} items, blinded exactly like the judge's blind condition (no outcome, no "
        "reference patch, no gold-derived hints). Fill `../human_calibration_sheet.csv`: one row "
        "per pack_id with critical_step (1-based step; 0 = no decisive model error), root_cause "
        "(a taxonomy leaf from notes/failure_attribution_rubric.md), recoverable_at_cut and "
        "localization_reached (y/n/na), confidence (low/medium/high), outcome_guess "
        "(resolved/failed), evidence (a verbatim "
        "quote), secondary (`step:code:impact|step:code:impact`), notes, minutes. Annotate "
        "before reading any judge output.\n"
    )
    print(f"human pack: {len(chosen)} items under {pack_dir}, sheet {sheet}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://api.openai.com/v1")
    parser.add_argument("--model", default="gpt-5.6-luna")
    parser.add_argument("--api-style", choices=["local", "openai"], default="openai")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--temperature", type=float, default=-1.0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-budget", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--salt", default=FAILURE_SALT)
    parser.add_argument("--transcript-chars", type=int, default=72_000)
    parser.add_argument("--conditions", default="main,blind")
    parser.add_argument("--limit", type=int, default=0, help="smoke test: judge only N items")
    parser.add_argument("--only-pack-ids", default="")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--datasets", type=Path, default=Path("datasets"))
    parser.add_argument(
        "--features", type=Path, default=Path("reports/final_verified/features.jsonl")
    )
    parser.add_argument(
        "--validation-logs", type=Path, default=Path("reports/final_verified/validation_logs")
    )
    parser.add_argument("--output", type=Path, default=None, help="default: judge dir per profile")
    parser.add_argument(
        "--profile",
        default=BOARD_PROFILE,
        help="harness profile to judge; never pooled, so a non-board profile gets its own "
        "validation logs and output directory",
    )
    parser.add_argument("--dry-run", action="store_true", help="write prompts, make no calls")
    parser.add_argument("--export-human-sheet", action="store_true")
    args = parser.parse_args()
    board = args.profile == BOARD_PROFILE
    if args.output is None:
        args.output = Path("reports/final_verified") / (
            "judge" if board else f"judge.{args.profile}"
        )
    elif not board and args.output.resolve() == Path("reports/final_verified/judge").resolve():
        raise SystemExit("a non-board profile must not write into the board's judge directory")
    if not board and args.validation_logs == Path("reports/final_verified/validation_logs"):
        args.validation_logs = validation_log_dir(Path("reports/final_verified"), args.profile)

    conditions = [c for c in args.conditions.split(",") if c]
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}; choose from {CONDITIONS}")

    items = build_failure_pack(
        args.features,
        runs_root=args.runs,
        datasets_root=args.datasets,
        validation_root=args.validation_logs if args.validation_logs.exists() else None,
        salt=args.salt,
        profile=args.profile,
        budget_chars=args.transcript_chars,
    )
    counts = {
        name: sum(1 for it in items if name in it.sets)
        for name in ("main", "blind", "nolog", "bisect", "retest", "calibration")
    }
    print(f"{len(items)} items; set sizes {json.dumps(counts)}")
    args.output.mkdir(parents=True, exist_ok=True)
    key_path = args.output / "UNBLIND_KEY.json"
    if not key_path.exists():
        key_path.write_text(json.dumps({"counts": counts, "items": pack_key(items)}, indent=1))

    if args.export_human_sheet:
        export_human_pack(items, args.output)

    if args.only_pack_ids:
        wanted = set(args.only_pack_ids.split(","))
        items = [it for it in items if it.pack_id in wanted]
    items = [it for it in items if any(c in it.sets for c in conditions)]
    if args.limit:
        items = items[: args.limit]
    # One shuffled call list: nothing positional leaks across conditions.
    random.Random(args.salt).shuffle(items)

    if args.dry_run:
        dry = args.output / "dry_run"
        dry.mkdir(parents=True, exist_ok=True)
        calls = enumerate_calls(items, conditions=conditions)
        for cid, prompt in calls.items():
            (dry / f"{cid.replace(':', '_')}.txt").write_text(prompt)
        print(f"dry run: wrote {len(calls)} prompts under {dry}")
        return
    if not conditions:
        return

    from qeval.judges.client import JudgeClient

    api_key = None
    if args.api_style == "openai":
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise SystemExit(
                f"--api-style openai needs the key in ${args.api_key_env} — keys are read "
                "from the environment, never from config or flags"
            )
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", args.model)
    client = JudgeClient(
        args.endpoint,
        args.model,
        args.output / f"judge_failure_raw.{slug}.jsonl",
        api_style=args.api_style,
        api_key=api_key,
        max_tokens=args.max_tokens,
        reasoning_budget=args.reasoning_budget,
        temperature=args.temperature,
        timeout=args.timeout,
    )
    annotator = f"judge:{args.model}@{args.endpoint}"
    today = datetime.now(UTC).date().isoformat()

    client.prefetch(enumerate_calls(items, conditions=conditions), args.workers, "judging")
    judged = judge_pack(items, client.complete, conditions=conditions)

    rows = sheet_rows(judged, annotator=annotator, date=today)
    sheet_path = args.output / f"judge_failure_sheet.{slug}.csv"
    with sheet_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sheet_columns())
        writer.writeheader()
        writer.writerows(rows)
    judged_path = args.output / f"judge_failure_judged.{slug}.jsonl"
    judged_path.write_text("".join(j.model_dump_json() + "\n" for j in judged))

    key = json.loads(key_path.read_text())["items"]
    report = render_failure_report(unblind(judged, key), judge_identity=annotator)
    report_path = args.output / f"judge_failure_report.{slug}.md"
    report_path.write_text(report)
    print(f"wrote {sheet_path} ({len(rows)} rows), {judged_path}, {report_path}")


if __name__ == "__main__":
    main()
