from pathlib import Path

from qeval.io import append_jsonl, atomic_write_json, atomic_write_text, read_jsonl


def test_atomic_write_text_creates_parents(tmp_path: Path) -> None:
    p = tmp_path / "nested" / "dir" / "f.txt"
    atomic_write_text(p, "hello")
    assert p.read_text() == "hello"


def test_atomic_write_json_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "f.json"
    atomic_write_json(p, {"a": 1, "b": [1, 2, 3]})
    import orjson

    assert orjson.loads(p.read_bytes()) == {"a": 1, "b": [1, 2, 3]}


def test_atomic_write_leaves_no_tmp_file_behind(tmp_path: Path) -> None:
    p = tmp_path / "f.txt"
    atomic_write_text(p, "x")
    leftovers = [f for f in tmp_path.iterdir() if f.name != "f.txt"]
    assert leftovers == []


def test_append_jsonl_never_truncates(tmp_path: Path) -> None:
    p = tmp_path / "f.jsonl"
    append_jsonl(p, {"n": 1})
    append_jsonl(p, {"n": 2})
    append_jsonl(p, {"n": 3})
    records = read_jsonl(p)
    assert [r["n"] for r in records] == [1, 2, 3]


def test_read_jsonl_missing_file_returns_empty_list(tmp_path: Path) -> None:
    assert read_jsonl(tmp_path / "does_not_exist.jsonl") == []
