"""apply_subset: frozen id-list (deterministic, stratified) + max_samples,
fail-closed on a missing list."""
import json

import pytest

from qeval.benchmarks.base import apply_subset
from qeval.errors import ConfigError
from qeval.schemas import BenchmarkSection, Example


def _ex(i):
    return Example(id=f"q-{i}", messages=[{"role": "user", "content": "x"}], expected={})


def _sec(**kw):
    return BenchmarkSection(id="b", dataset_path="d.jsonl", **kw)


def test_id_list_filters_to_listed_ids(tmp_path):
    ids = tmp_path / "sub.json"
    ids.write_text(json.dumps(["q-2", "q-5", "q-nonexistent"]))
    out = apply_subset([_ex(i) for i in range(10)], _sec(subset_ids_file=str(ids)))
    assert [e.id for e in out] == ["q-2", "q-5"]


def test_id_list_applied_before_max_samples(tmp_path):
    ids = tmp_path / "sub.json"
    ids.write_text(json.dumps(["q-1", "q-3", "q-7"]))
    out = apply_subset([_ex(i) for i in range(10)], _sec(subset_ids_file=str(ids), max_samples=2))
    assert [e.id for e in out] == ["q-1", "q-3"]  # filtered to 3, then first 2


def test_max_samples_only():
    out = apply_subset([_ex(i) for i in range(10)], _sec(max_samples=3))
    assert len(out) == 3


def test_no_subset_returns_all():
    out = apply_subset([_ex(i) for i in range(5)], _sec())
    assert len(out) == 5


def test_missing_id_list_fails_closed():
    with pytest.raises(ConfigError):
        apply_subset([_ex(0)], _sec(subset_ids_file="/no/such/file.json"))
