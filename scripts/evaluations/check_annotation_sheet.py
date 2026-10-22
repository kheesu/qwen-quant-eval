#!/usr/bin/env python3
"""Validate a filled human annotation sheet against the item files it annotates.

Standalone on purpose: annotators run it outside this repository, so it uses the
standard library only and carries its own copy of the taxonomy (kept equal to
``qeval.judges.failure_attribution.LEAVES`` by a unit test).

    python3 check_sheet.py annotation_sheet.csv items/
"""

from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

LEAVES = (
    "wrong_localization",
    "wrong_fix",
    "misread_output",
    "hallucinated_reference",
    "malformed_action",
    "repeat_loop",
    "dither_drift",
    "runaway_generation",
    "unverified_or_abandoned",
    "no_model_error",
)
YNA = ("y", "n", "na")
CONFIDENCE = ("low", "medium", "high")
OUTCOME = ("resolved", "failed")
IMPACT = ("low", "medium", "high")
REQUIRED = (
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
)
_STEPS_RE = re.compile(r"## Transcript \((\d+) recorded steps\)")
_CUT_RE = re.compile(r"^### (?:End — |Step \d+ — CALL NEVER RETURNED)", re.MULTILINE)


def item_facts(items_dir: Path) -> dict[str, tuple[int, bool]]:
    """pack_id -> (n_steps, was_cut) read from each item file."""
    facts: dict[str, tuple[int, bool]] = {}
    for path in sorted(items_dir.glob("*.md")):
        if path.name.upper().startswith("README"):
            continue
        text = path.read_text(encoding="utf-8")
        m = _STEPS_RE.search(text)
        if m is None:
            continue
        facts[path.stem] = (int(m.group(1)), _CUT_RE.search(text) is not None)
    return facts


def _int(value: str) -> int | None:
    try:
        return int(value.strip())
    except ValueError:
        return None


def check_row(row: dict[str, str], facts: dict[str, tuple[int, bool]]) -> list[str]:
    """Problems with one filled row (empty list = clean). Blank rows are reported as unfilled."""
    pid = row.get("pack_id", "").strip()
    problems: list[str] = []
    if pid not in facts:
        return [f"{pid or '(blank id)'}: pack_id not among the items"]
    n_steps, was_cut = facts[pid]
    step = _int(row.get("critical_step", ""))
    leaf = row.get("root_cause", "").strip()
    if row.get("critical_step", "").strip() == "" and leaf == "":
        return [f"{pid}: unfilled"]
    if step is None:
        problems.append(f"{pid}: critical_step {row.get('critical_step')!r} is not an integer")
    elif not 0 <= step <= n_steps + 1:
        problems.append(f"{pid}: critical_step {step} outside 0..{n_steps + 1}")
    if leaf not in LEAVES:
        problems.append(f"{pid}: root_cause {leaf!r} is not a taxonomy leaf")
    if step is not None and leaf in LEAVES and (step == 0) != (leaf == "no_model_error"):
        problems.append(f"{pid}: critical_step 0 and no_model_error must go together")
    for col, allowed in (
        ("recoverable_at_cut", YNA),
        ("localization_reached", YNA),
        ("confidence", CONFIDENCE),
        ("outcome_guess", OUTCOME),
    ):
        value = row.get(col, "").strip().lower()
        if value not in allowed:
            problems.append(f"{pid}: {col} {row.get(col)!r} not in {'/'.join(allowed)}")
    rec = row.get("recoverable_at_cut", "").strip().lower()
    if not was_cut and rec in ("y", "n"):
        problems.append(f"{pid}: run submitted, so recoverable_at_cut should be na")
    if was_cut and rec == "na":
        problems.append(f"{pid}: run was cut, so recoverable_at_cut should be y or n")
    if step not in (None, 0) and not row.get("evidence", "").strip():
        problems.append(f"{pid}: evidence is empty but critical_step > 0")
    if not row.get("annotator", "").strip():
        problems.append(f"{pid}: annotator is empty")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row.get("date", "").strip()):
        problems.append(f"{pid}: date must be YYYY-MM-DD")
    if _int(row.get("minutes", "") or "x") is None:
        problems.append(f"{pid}: minutes must be an integer")
    secondary = row.get("secondary", "").strip()
    seen: set[int] = set()
    entries = [p for p in secondary.split("|") if p.strip()] if secondary else []
    if len(entries) > 5:
        problems.append(f"{pid}: more than 5 secondary entries")
    for part in entries:
        bits = [b.strip() for b in part.split(":")]
        if len(bits) != 3:
            problems.append(f"{pid}: secondary entry {part!r} is not step:leaf:impact")
            continue
        s_step = _int(bits[0])
        if s_step is None or not 1 <= s_step <= n_steps + 1:
            problems.append(f"{pid}: secondary step {bits[0]!r} outside 1..{n_steps + 1}")
        elif s_step == step:
            problems.append(f"{pid}: secondary entry repeats the decisive step {step}")
        elif s_step in seen:
            problems.append(f"{pid}: secondary step {s_step} listed twice")
        seen.add(s_step) if s_step is not None else None
        if bits[1] not in LEAVES or bits[1] == "no_model_error":
            problems.append(f"{pid}: secondary leaf {bits[1]!r} invalid")
        if bits[2] not in IMPACT:
            problems.append(f"{pid}: secondary impact {bits[2]!r} not low/medium/high")
    return problems


def check_sheet(sheet: Path, items_dir: Path) -> tuple[list[str], int, int]:
    """(problems, filled rows, items without a row)."""
    facts = item_facts(items_dir)
    with sheet.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing_cols = [c for c in REQUIRED if c not in (reader.fieldnames or [])]
        rows = list(reader)
    if missing_cols:
        return [f"sheet is missing columns: {', '.join(missing_cols)}"], 0, len(facts)
    problems: list[str] = []
    filled = 0
    seen_ids: set[str] = set()
    for row in rows:
        pid = row.get("pack_id", "").strip()
        if pid in seen_ids:
            problems.append(f"{pid}: duplicate row")
        seen_ids.add(pid)
        row_problems = check_row(row, facts)
        if row_problems == [f"{pid}: unfilled"]:
            continue
        filled += 1
        problems.extend(row_problems)
    missing = len(set(facts) - seen_ids)
    return problems, filled, missing


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    sheet, items_dir = Path(argv[1]), Path(argv[2])
    problems, filled, missing = check_sheet(sheet, items_dir)
    n_items = len(item_facts(items_dir))
    print(f"{filled}/{n_items} items annotated; {missing} items have no row")
    for p in problems:
        print(f"  - {p}")
    if problems:
        print(f"{len(problems)} problem(s); please fix and re-run")
        return 1
    if filled < n_items:
        print(f"no problems in filled rows; {n_items - filled} item(s) still unfilled")
        return 1
    print("sheet is complete and valid")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
