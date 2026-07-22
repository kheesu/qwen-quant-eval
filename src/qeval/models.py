"""Model registry lookup and hash verification (spec section 7).

Model files are registered in ``manifests/models.yaml`` (id -> manifest config
path) and described in detail by a ``configs/models/*.yaml`` file validated
against :class:`qeval.schemas.ModelManifest`. Verification results are cached
by file size + mtime so a multi-gigabyte weight file is not re-hashed on every
invocation; pass ``full=True`` to force a real re-hash regardless of the cache.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from qeval.config import load_model_manifest
from qeval.errors import ConfigError, ModelVerificationError
from qeval.hashing import file_fingerprint, sha256_file
from qeval.io import atomic_write_json
from qeval.run import utc_now_iso
from qeval.schemas import ModelManifest

DEFAULT_REGISTRY_PATH = Path("manifests/models.yaml")
DEFAULT_CACHE_DIR = Path(".cache/model_verification")

# Where model weights live when QEVAL_MODEL_ROOT is unset: a `models/` directory
# in the repo working directory. It is gitignored (`.gitignore` anchors
# `/models/`) so weights are never accidentally committed. Weights are still
# never downloaded implicitly (spec 2.5); this only decides *where* a deliberate
# download is expected to land.
DEFAULT_MODEL_ROOT = Path("models")


def model_root() -> Path:
    """The effective model root: $QEVAL_MODEL_ROOT if set, else `models/`."""
    env = os.environ.get("QEVAL_MODEL_ROOT")
    return Path(env) if env else DEFAULT_MODEL_ROOT


def resolve_model_path(path: str | Path) -> Path:
    """Resolve a manifest's declared file path to an on-disk location.

    Absolute paths are used verbatim. A relative path resolves under the model
    root (``model_root()``); if it isn't there but *does* exist relative to the
    current directory (e.g. the committed smoke fixture under ``tests/``), that
    location is used for backward compatibility. When neither exists, the
    model-root location is returned so "file does not exist" errors point the
    user at where the download is expected to land.
    """
    p = Path(path)
    if p.is_absolute():
        return p
    rooted = model_root() / p
    if rooted.exists():
        return rooted
    if p.exists():
        return p
    return rooted


class FileVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    exists: bool
    readable: bool
    size_matches: bool | None
    sha256_matches: bool | None
    sha256_checked: bool
    checked_at: str


class ModelVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_id: str
    ok: bool
    files: list[FileVerificationResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def load_models_registry(registry_path: Path = DEFAULT_REGISTRY_PATH) -> dict[str, str]:
    if not registry_path.exists():
        raise ConfigError(f"model registry not found: {registry_path}")
    with registry_path.open("r", encoding="utf-8") as fh:
        doc = yaml.safe_load(fh) or {}
    entries = doc.get("models", [])
    registry = {}
    for entry in entries:
        if "id" not in entry or "config" not in entry:
            raise ConfigError(f"malformed entry in {registry_path}: {entry}")
        registry[entry["id"]] = entry["config"]
    return registry


def resolve_registered_model_manifest(
    manifest_id: str, registry_path: Path = DEFAULT_REGISTRY_PATH
) -> ModelManifest:
    registry = load_models_registry(registry_path)
    if manifest_id not in registry:
        raise ConfigError(
            f"model '{manifest_id}' is not registered in {registry_path}. "
            "Every model must be registered before use (spec section 2.5)."
        )
    return load_model_manifest(Path(registry[manifest_id]))


def _cache_path(cache_dir: Path, path: Path) -> Path:
    import hashlib

    key = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()[:16]
    return cache_dir / f"{key}.json"


def _load_cache(cache_dir: Path, path: Path) -> dict[str, Any] | None:
    cache_file = _cache_path(cache_dir, path)
    if not cache_file.exists():
        return None
    import orjson

    loaded: dict[str, Any] = orjson.loads(cache_file.read_bytes())
    return loaded


def _save_cache(cache_dir: Path, path: Path, record: dict[str, Any]) -> None:
    atomic_write_json(_cache_path(cache_dir, path), record)


def verify_model_file(
    file_path: Path,
    expected_sha256: str,
    expected_size_bytes: int,
    full: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> FileVerificationResult:
    checked_at = utc_now_iso()
    if not file_path.exists():
        return FileVerificationResult(
            path=str(file_path),
            exists=False,
            readable=False,
            size_matches=None,
            sha256_matches=None,
            sha256_checked=False,
            checked_at=checked_at,
        )
    readable = True
    try:
        file_path.open("rb").close()
    except OSError:
        readable = False

    fingerprint = file_fingerprint(file_path)
    size_matches = fingerprint["size_bytes"] == expected_size_bytes

    cached = _load_cache(cache_dir, file_path)
    use_cache = (
        not full
        and cached is not None
        and cached.get("fingerprint") == fingerprint
        and cached.get("expected_sha256") == expected_sha256
    )
    if use_cache:
        assert cached is not None
        sha256_matches = cached["sha256_matches"]
        sha256_checked = True
    elif readable:
        actual_hash = sha256_file(file_path)
        sha256_matches = actual_hash == expected_sha256
        sha256_checked = True
        _save_cache(
            cache_dir,
            file_path,
            {
                "fingerprint": fingerprint,
                "expected_sha256": expected_sha256,
                "actual_sha256": actual_hash,
                "sha256_matches": sha256_matches,
                "checked_at": checked_at,
            },
        )
    else:
        sha256_matches = None
        sha256_checked = False

    return FileVerificationResult(
        path=str(file_path),
        exists=True,
        readable=readable,
        size_matches=size_matches,
        sha256_matches=sha256_matches,
        sha256_checked=sha256_checked,
        checked_at=checked_at,
    )


def verify_model_manifest(
    manifest: ModelManifest,
    full: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    required_engine: str | None = None,
) -> ModelVerificationResult:
    errors: list[str] = []
    if required_engine is not None and required_engine not in manifest.compatible_engines:
        errors.append(
            f"engine '{required_engine}' is not listed in compatible_engines "
            f"{manifest.compatible_engines} for model '{manifest.id}'"
        )
    file_results = []
    for declared_file in manifest.files:
        resolved = resolve_model_path(declared_file.path)
        result = verify_model_file(
            resolved,
            declared_file.sha256,
            declared_file.size_bytes,
            full,
            cache_dir,
        )
        file_results.append(result)
        if not result.exists:
            errors.append(f"file does not exist: {resolved}")
        elif not result.readable:
            errors.append(f"file is not readable: {resolved}")
        elif result.size_matches is False:
            errors.append(f"file size mismatch: {resolved}")
        elif result.sha256_checked and result.sha256_matches is False:
            errors.append(f"sha256 mismatch: {resolved}")
    return ModelVerificationResult(
        manifest_id=manifest.id, ok=not errors, files=file_results, errors=errors
    )


def verify_or_raise(
    manifest: ModelManifest,
    full: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    required_engine: str | None = None,
) -> ModelVerificationResult:
    result = verify_model_manifest(manifest, full, cache_dir, required_engine)
    if not result.ok:
        raise ModelVerificationError(
            f"model verification failed for '{manifest.id}': {'; '.join(result.errors)}"
        )
    return result
