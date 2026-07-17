from pathlib import Path

from qeval.hashing import canonical_json_bytes, file_fingerprint, sha256_config, sha256_file


def test_sha256_file_matches_known_digest(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello world")
    # sha256("hello world")
    assert sha256_file(p) == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"


def test_canonical_json_is_key_order_independent() -> None:
    a = {"b": 1, "a": 2}
    b = {"a": 2, "b": 1}
    assert canonical_json_bytes(a) == canonical_json_bytes(b)


def test_sha256_config_is_deterministic() -> None:
    obj = {"x": [1, 2, {"y": "z"}]}
    assert sha256_config(obj) == sha256_config(obj)


def test_sha256_config_differs_for_different_values() -> None:
    assert sha256_config({"a": 1}) != sha256_config({"a": 2})


def test_sha256_config_path_normalization() -> None:
    assert sha256_config({"p": Path("a/b")}) == sha256_config({"p": "a/b"})


def test_file_fingerprint_changes_after_write(tmp_path: Path) -> None:
    p = tmp_path / "f.bin"
    p.write_bytes(b"one")
    fp1 = file_fingerprint(p)
    p.write_bytes(b"two-longer")
    fp2 = file_fingerprint(p)
    assert fp1 != fp2
