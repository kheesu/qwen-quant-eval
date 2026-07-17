"""Offline tests for the conversion write path and the subset-freezing script.

The network-touching load is monkeypatched, so these run with no HF access and
no `prepare` dependency group installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qeval.external.converters import base


def _spec() -> base.ConverterSpec:
    def map_row(raw: dict) -> dict | None:
        if raw.get("skip"):
            return None
        return {
            "id": f"fake-{raw['n']}",
            "benchmark_id": "fake",
            "messages": [{"role": "user", "content": f"q{raw['n']}"}],
            "expected": {"answer": str(raw["n"])},
            "metadata": {"group": raw.get("group", "a")},
        }

    return base.ConverterSpec(
        benchmark_id="fake",
        hf_repo="fake/repo",
        hf_split="test",
        map_row=map_row,
        evaluator="exact_match",
        license="MIT",
    )


def test_run_conversion_writes_examples_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [{"n": 1, "group": "a"}, {"n": 2, "group": "b"}, {"skip": True, "n": 3}]
    monkeypatch.setattr(base, "load_raw", lambda spec, revision, token: rows)

    report = base.run_conversion(_spec(), tmp_path)
    assert report.row_count == 2
    assert report.skipped_count == 1
    assert len(report.examples_sha256) == 64

    examples = (tmp_path / "examples.jsonl").read_text().splitlines()
    assert len(examples) == 2
    manifest = json.loads((tmp_path / "prepare_manifest.json").read_text())
    assert manifest["row_count"] == 2
    assert manifest["hf_repo"] == "fake/repo"


def test_run_conversion_fails_closed_on_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "load_raw", lambda spec, revision, token: [{"skip": True, "n": 1}])
    with pytest.raises(base.ConverterUnavailable):
        base.run_conversion(_spec(), tmp_path)
    assert not (tmp_path / "examples.jsonl").exists()


def test_run_conversion_max_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"n": i, "group": "a"} for i in range(10)]
    monkeypatch.setattr(base, "load_raw", lambda spec, revision, token: rows)
    report = base.run_conversion(_spec(), tmp_path, max_samples=4)
    assert report.row_count == 4
    assert report.max_samples == 4


def test_freeze_subset_is_deterministic_and_stratified(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import freeze_subset  # type: ignore[import-not-found]

    prepared = tmp_path / "datasets" / "prepared" / "fake"
    prepared.mkdir(parents=True)
    rows = [
        {"id": f"fake-{i}", "metadata": {"group": "a" if i % 2 == 0 else "b"}} for i in range(20)
    ]
    (prepared / "examples.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    monkey_cwd = tmp_path
    import os

    old = os.getcwd()
    os.chdir(monkey_cwd)
    try:
        p1 = freeze_subset.freeze("fake", "screen", 6, "group", 42)
        ids1 = json.loads(p1.read_text())
        p2 = freeze_subset.freeze("fake", "screen", 6, "group", 42)
        ids2 = json.loads(p2.read_text())
    finally:
        os.chdir(old)
    assert ids1 == ids2  # deterministic
    assert len(ids1) == 6
    groups = {"a" if int(i.split("-")[1]) % 2 == 0 else "b" for i in ids1}
    assert groups == {"a", "b"}  # balanced across strata
