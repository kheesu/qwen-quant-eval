#!/usr/bin/env python3
"""Assemble the hand-off package for the human calibration annotators.

Takes the exported human pack (``judge_failure_attribution.py --export-human-sheet``),
the annotation guide, and the standalone sheet checker, and writes a self-contained
directory plus a zip:

    annotator_package/
      README.md              what to do, in one page
      GUIDE.md               taxonomy, decision rules, column spec (notes/annotation_guide.md)
      ITEMS.csv              pack_id, steps, how the run ended, size — for planning
      items/<pack_id>.md     the blinded transcripts (all 36, or --pack-ids), the judge's blind view
      annotation_sheet.csv   blank sheet (one per annotator with --annotators)
      check_sheet.py         validator the annotator runs before returning the sheet

Nothing in the package names a rung, seed, run, model, or outcome.

    uv run python scripts/evaluations/build_annotator_package.py --annotators heesu,alice
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import shutil
import sys
import zipfile
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
_STEPS_RE = re.compile(r"## Transcript \((\d+) recorded steps\)")
_LEAK_RE = re.compile(
    r"bf16|q8_0|q4_k_m|iq2_m|tok/s|predicted_per_second|t/s,|seed ?4[234]\b"
    r"|resolved: (?:true|false)",
    re.IGNORECASE,
)


def load_checker(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_sheet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ended_by(text: str) -> str:
    if "CALL NEVER RETURNED" in text:
        return "wall_limit_mid_call"
    if "the 3600 s wall-clock limit was reached" in text:
        return "wall_limit"
    if "the 75-step limit was reached" in text:
        return "step_limit"
    if "## Submitted patch" in text:
        return "submitted"
    return "unknown"


def readme(n_items: int, sheets: list[str]) -> str:
    sheet_list = ", ".join(f"`{s}`" for s in sheets)
    return f"""# Annotation package: decisive-step attribution

Thank you for annotating. This package is self-contained; nothing else is needed.

## What is in it

- `GUIDE.md`: the taxonomy, the decision rules, and the meaning of every column.
  Read it fully before the first item, and keep it open.
- `items/`: {n_items} transcripts, one Markdown file each, named by an opaque id.
  Any Markdown viewer works; a plain text editor works too.
- `ITEMS.csv`: the list of items with their step counts and how each run ended,
  so you can plan sessions. Short items are a good warm-up.
- {sheet_list}: the sheet to fill, one row per item, `pack_id` pre-filled.
- `check_sheet.py`: run it before returning the sheet (Python 3.10+, no packages).

## How to work

1. Read `GUIDE.md`.
2. Annotate items in any order. Keep each item's time in the `minutes` column.
   Plan on 10 to 25 minutes per item.
3. Save the sheet as CSV (UTF-8). Spreadsheet programs are fine; keep the header
   row and the `pack_id` values exactly as they are.
4. Validate:

   ```
   python3 check_sheet.py annotation_sheet.csv items/
   ```

5. Return the sheet file.

## Please do not

- look up the issue, the repository, or its fix online, or in your own checkout;
- consult any automatic rating of these runs, now or before you finish;
- discuss individual items with other annotators before everyone has finished.

The runs come from several configurations of the same system, and some of them
succeeded. The package does not say which is which, and your judgement must not
depend on guessing it.
"""


def build(
    *,
    judge_dir: Path,
    guide: Path,
    checker: Path,
    output: Path,
    annotators: list[str],
    force: bool,
    pack_ids: list[str] | None = None,
) -> Path:
    pack_dir = judge_dir / "human_pack"
    items = sorted(p for p in pack_dir.glob("*.md") if not p.name.upper().startswith("README"))
    if not items:
        raise SystemExit(f"no items under {pack_dir}; export the human pack first")
    if pack_ids:
        unknown = sorted(set(pack_ids) - {p.stem for p in items})
        if unknown:
            raise SystemExit(f"not in {pack_dir}: {', '.join(unknown)}")
        items = [p for p in items if p.stem in set(pack_ids)]
    if output.exists():
        filled = [
            p
            for p in output.glob("annotation_sheet*.csv")
            if any(r.get("critical_step", "").strip() for r in csv.DictReader(p.open()))
        ]
        if filled and not force:
            raise SystemExit(
                f"{output} contains a filled sheet ({filled[0].name}); pass --force to rebuild"
            )
        shutil.rmtree(output)
    (output / "items").mkdir(parents=True)

    mod = load_checker(checker)
    index_rows: list[dict[str, object]] = []
    for path in items:
        text = path.read_text(encoding="utf-8")
        leak = _LEAK_RE.search(text)
        if leak:
            raise SystemExit(f"{path.name}: possible blinding leak {leak.group(0)!r}")
        m = _STEPS_RE.search(text)
        if m is None:
            raise SystemExit(f"{path.name}: no transcript header")
        shutil.copy(path, output / "items" / path.name)
        index_rows.append(
            {
                "pack_id": path.stem,
                "steps": int(m.group(1)),
                "ended_by": ended_by(text),
                "kchars": round(len(text) / 1000),
            }
        )
    with (output / "ITEMS.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pack_id", "steps", "ended_by", "kchars"])
        writer.writeheader()
        writer.writerows(index_rows)

    sheet_names = (
        [f"annotation_sheet.{a}.csv" for a in annotators]
        if annotators
        else ["annotation_sheet.csv"]
    )
    for name, annotator in zip(sheet_names, annotators or [""], strict=False):
        with (output / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(mod.REQUIRED))
            writer.writeheader()
            for row in index_rows:
                writer.writerow({"pack_id": row["pack_id"], "annotator": annotator})

    shutil.copy(guide, output / "GUIDE.md")
    shutil.copy(checker, output / "check_sheet.py")
    (output / "README.md").write_text(readme(len(items), sheet_names), encoding="utf-8")

    archive = output.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                zf.write(path, Path(output.name) / path.relative_to(output))
    return archive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-dir", type=Path, default=ROOT / "reports/final_verified/judge")
    parser.add_argument("--guide", type=Path, default=ROOT / "notes/annotation_guide.md")
    parser.add_argument(
        "--checker", type=Path, default=ROOT / "scripts/evaluations/check_annotation_sheet.py"
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="default: <judge-dir>/annotator_package"
    )
    parser.add_argument("--annotators", default="", help="comma list; one blank sheet each")
    parser.add_argument("--force", action="store_true", help="rebuild over a filled sheet")
    parser.add_argument("--pack-ids", default="", help="comma list; package only these items")
    args = parser.parse_args()
    output = args.output or args.judge_dir / "annotator_package"
    annotators = [a.strip() for a in args.annotators.split(",") if a.strip()]
    archive = build(
        judge_dir=args.judge_dir,
        guide=args.guide,
        checker=args.checker,
        output=output,
        annotators=annotators,
        force=args.force,
        pack_ids=[p.strip() for p in args.pack_ids.split(",") if p.strip()],
    )
    n = len(list((output / "items").glob("*.md")))
    print(
        f"package: {n} items under {output}; "
        f"archive {archive} ({archive.stat().st_size // 1024} KiB)"
    )


if __name__ == "__main__":
    sys.exit(main())
