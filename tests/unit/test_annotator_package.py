"""The human-annotator package: the standalone sheet checker agrees with the
judge module's taxonomy and sheet columns, catches the rule violations it
promises to, and the builder assembles a leak-free package."""

from __future__ import annotations

import csv
import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from qeval.judges.failure_attribution import LEAVES

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "evaluations"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checker = _load("check_annotation_sheet")
builder = _load("build_annotator_package")
driver = _load("judge_failure_attribution")

ITEM = """You are attributing the outcome of ONE run.

## Issue given to the agent
Something is broken.

## Transcript (4 recorded steps)
### Step 1
$ ls
-> rc=0: setup.py
### Step 2
$ sed -i 's/a/b/' pkg/mod.py
-> rc=0:
### Step 3
$ pytest -q
-> rc=1: 1 failed
### Step 4
$ echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt
-> rc=-1: action was not executed

## Submitted patch
diff --git a/pkg/mod.py b/pkg/mod.py
"""
CUT_ITEM = ITEM.split("### Step 4")[0] + "### End — the 75-step limit was reached; no submission.\n"


def _facts() -> dict[str, tuple[int, bool]]:
    return {"aaaa": (4, False), "bbbb": (3, True)}


def _row(**over: str) -> dict[str, str]:
    base = {
        "pack_id": "aaaa",
        "annotator": "hs",
        "date": "2026-10-19",
        "critical_step": "2",
        "root_cause": "wrong_fix",
        "recoverable_at_cut": "na",
        "localization_reached": "y",
        "confidence": "high",
        "outcome_guess": "failed",
        "evidence": "sed -i 's/a/b/' pkg/mod.py",
        "secondary": "3:misread_output:low",
        "notes": "",
        "minutes": "14",
    }
    base.update(over)
    return base


def test_checker_taxonomy_and_columns_match_the_judge_module() -> None:
    assert tuple(LEAVES) == checker.LEAVES
    assert list(checker.REQUIRED) == list(driver.HUMAN_COLUMNS)


def test_checker_accepts_a_clean_row_and_a_clean_no_error_row() -> None:
    assert checker.check_row(_row(), _facts()) == []
    clean_zero = _row(
        pack_id="bbbb",
        critical_step="0",
        root_cause="no_model_error",
        recoverable_at_cut="y",
        evidence="",
        secondary="",
    )
    assert checker.check_row(clean_zero, _facts()) == []
    assert checker.check_row(
        {"pack_id": "aaaa", "critical_step": "", "root_cause": ""}, _facts()
    ) == ["aaaa: unfilled"]


@pytest.mark.parametrize(
    ("over", "fragment"),
    [
        ({"critical_step": "0"}, "must go together"),
        ({"root_cause": "no_model_error"}, "must go together"),
        ({"critical_step": "6"}, "outside 0..5"),
        ({"critical_step": "5", "evidence": ""}, "evidence is empty"),
        ({"root_cause": "wrong-fix"}, "not a taxonomy leaf"),
        ({"outcome_guess": "na"}, "outcome_guess"),
        ({"recoverable_at_cut": "y"}, "should be na"),
        ({"pack_id": "bbbb", "critical_step": "2", "recoverable_at_cut": "na"}, "should be y or n"),
        ({"secondary": "2:misread_output:low"}, "repeats the decisive step"),
        ({"secondary": "3:no_model_error:low"}, "secondary leaf"),
        ({"secondary": "3:misread_output"}, "not step:leaf:impact"),
        ({"secondary": "|".join(f"{3}:misread_output:low" for _ in range(6))}, "more than 5"),
        ({"date": "19/10/2026"}, "YYYY-MM-DD"),
        ({"minutes": "ten"}, "minutes"),
        ({"pack_id": "zzzz"}, "not among the items"),
    ],
)
def test_checker_rejects_each_rule_violation(over: dict[str, str], fragment: str) -> None:
    problems = checker.check_row(_row(**over), _facts())
    assert any(fragment in p for p in problems), problems


def test_item_facts_read_steps_and_cut_from_item_files(tmp_path: Path) -> None:
    (tmp_path / "aaaa.md").write_text(ITEM)
    (tmp_path / "bbbb.md").write_text(CUT_ITEM)
    (tmp_path / "README.md").write_text("ignored")
    # CUT_ITEM keeps the 4-step header; the cut notice is what flips the flag.
    assert checker.item_facts(tmp_path) == {"aaaa": (4, False), "bbbb": (4, True)}


def test_builder_assembles_package_and_refuses_leaks(tmp_path: Path) -> None:
    judge = tmp_path / "judge"
    (judge / "human_pack").mkdir(parents=True)
    (judge / "human_pack" / "aaaa.md").write_text(ITEM)
    (judge / "human_pack" / "bbbb.md").write_text(CUT_ITEM)
    (judge / "human_pack" / "README.md").write_text("not an item")
    guide = tmp_path / "guide.md"
    guide.write_text("# guide\n")
    out = tmp_path / "pkg"
    archive = builder.build(
        judge_dir=judge,
        guide=guide,
        checker=SCRIPTS / "check_annotation_sheet.py",
        output=out,
        annotators=["hs", "al"],
        force=False,
    )
    assert sorted(p.name for p in (out / "items").glob("*.md")) == ["aaaa.md", "bbbb.md"]
    index = {r["pack_id"]: r for r in csv.DictReader((out / "ITEMS.csv").open())}
    assert index["aaaa"]["ended_by"] == "submitted" and index["bbbb"]["ended_by"] == "step_limit"
    sheet = list(csv.DictReader((out / "annotation_sheet.hs.csv").open()))
    assert [r["pack_id"] for r in sheet] == ["aaaa", "bbbb"]
    assert all(r["annotator"] == "hs" for r in sheet)
    assert (out / "annotation_sheet.al.csv").exists()
    assert (out / "GUIDE.md").read_text() == "# guide\n"
    assert "check_sheet.py" in {p.name for p in out.iterdir()}
    assert "look up the issue" in (out / "README.md").read_text()
    with zipfile.ZipFile(archive) as zf:
        assert "pkg/items/aaaa.md" in zf.namelist()
    # The blank sheets pass the checker's column test.
    problems, filled, missing = checker.check_sheet(out / "annotation_sheet.hs.csv", out / "items")
    assert (problems, filled, missing) == ([], 0, 0)

    # --pack-ids keeps only the named items and refuses unknown ids.
    builder.build(
        judge_dir=judge,
        guide=guide,
        checker=SCRIPTS / "check_annotation_sheet.py",
        output=tmp_path / "sub",
        annotators=[],
        force=False,
        pack_ids=["bbbb"],
    )
    assert [p.name for p in (tmp_path / "sub" / "items").glob("*.md")] == ["bbbb.md"]
    with pytest.raises(SystemExit, match="not in"):
        builder.build(
            judge_dir=judge,
            guide=guide,
            checker=SCRIPTS / "check_annotation_sheet.py",
            output=tmp_path / "sub2",
            annotators=[],
            force=False,
            pack_ids=["zzzz"],
        )

    # A filled sheet blocks a rebuild unless forced.
    with (out / "annotation_sheet.hs.csv").open("a") as handle:
        handle.write("aaaa,hs,2026-10-19,2,wrong_fix,na,y,high,failed,x,,,5\n")
    with pytest.raises(SystemExit, match="filled sheet"):
        builder.build(
            judge_dir=judge,
            guide=guide,
            checker=SCRIPTS / "check_annotation_sheet.py",
            output=out,
            annotators=[],
            force=False,
        )

    # A rung name anywhere in an item aborts the build.
    (judge / "human_pack" / "aaaa.md").write_text(ITEM + "\nmodel: IQ2_M\n")
    with pytest.raises(SystemExit, match="blinding leak"):
        builder.build(
            judge_dir=judge,
            guide=guide,
            checker=SCRIPTS / "check_annotation_sheet.py",
            output=tmp_path / "pkg2",
            annotators=[],
            force=True,
        )
