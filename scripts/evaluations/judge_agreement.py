#!/usr/bin/env python3
"""Per-code agreement between two judges' coding sheets.

    uv run python scripts/evaluations/judge_agreement.py \
      reports/trace_pairs/livecodebench/judge_coding.gpt-5.6-sol.csv \
      reports/trace_pairs/livecodebench/judge_coding.gpt-5.6-luna.csv

Writes agreement.<a>__vs__<b>.md next to the first sheet.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from qeval.judges.agreement import compare_sheets, render_agreement


def _read(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


def _judge_name(path: Path) -> str:
    # judge[_agent]_coding.<model>.csv -> <model>
    name = path.name.removeprefix("judge_agent_coding.").removeprefix("judge_coding.")
    return name.removesuffix(".csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet_a", type=Path)
    parser.add_argument("sheet_b", type=Path)
    parser.add_argument(
        "--agent",
        action="store_true",
        help="sheets are agent-trajectory packs (notes/agent_trace_rubric.md codes)",
    )
    args = parser.parse_args()

    rows_a, rows_b = _read(args.sheet_a), _read(args.sheet_b)
    shared = {r["pack_id"] for r in rows_a} & {r["pack_id"] for r in rows_b}
    if args.agent:
        from qeval.judges.agent_trace_pack import AgentTraceCodes

        results = compare_sheets(
            rows_a,
            rows_b,
            categorical_codes=list(AgentTraceCodes.model_fields),
            numeric_codes=[],
            pair_codes=["more_efficient", "stronger_engineering", "lower_precision_guess"],
        )
    else:
        results = compare_sheets(rows_a, rows_b)
    report = render_agreement(
        results,
        judge_a=_judge_name(args.sheet_a),
        judge_b=_judge_name(args.sheet_b),
        n_pairs=len(shared),
    )
    out = args.sheet_a.parent / (
        f"agreement.{_judge_name(args.sheet_a)}__vs__{_judge_name(args.sheet_b)}.md"
    )
    out.write_text(report)
    print(report)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
