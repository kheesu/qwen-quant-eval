"""File and configuration hashing.

Model files are hashed with a cheap size+mtime cache so multi-gigabyte weights are
not re-read on every invocation; pass ``full=True`` to force a real re-hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

CHUNK_SIZE = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file's contents, streamed in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path) -> dict[str, Any]:
    """Cheap, non-content-reading fingerprint used to decide whether a cached
    verification result is still trustworthy."""
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def canonicalize(obj: Any) -> Any:
    """Recursively sort mapping keys and normalize types so that semantically
    identical configurations serialize identically before hashing."""
    if isinstance(obj, dict):
        return {str(k): canonicalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [canonicalize(v) for v in obj]
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic JSON serialization of a canonicalized object."""
    canonical = canonicalize(obj)
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )


def sha256_config(obj: Any) -> str:
    """Hash a resolved configuration object deterministically.

    Callers must strip runtime-only fields (e.g. creation timestamps) before
    calling this — the hash only reflects what's passed in.
    """
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()
