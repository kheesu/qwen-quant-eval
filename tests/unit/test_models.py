from pathlib import Path

import pytest

from qeval.config import load_model_manifest
from qeval.errors import ConfigError, ModelVerificationError
from qeval.models import (
    load_models_registry,
    resolve_registered_model_manifest,
    verify_model_manifest,
    verify_or_raise,
)
from qeval.schemas import (
    ModelChatTemplate,
    ModelFile,
    ModelManifest,
    ModelQuantization,
    ModelSource,
    ModelTokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_MANIFEST = REPO_ROOT / "configs" / "models" / "example_model.yaml"
REGISTRY = REPO_ROOT / "manifests" / "models.yaml"


def test_load_example_model_manifest() -> None:
    manifest = load_model_manifest(EXAMPLE_MANIFEST)
    assert manifest.id == "qeval-mock-smoke-model"
    assert manifest.format == "mock"
    assert "mock" in manifest.compatible_engines


def test_model_manifest_rejects_unknown_field(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(EXAMPLE_MANIFEST.read_text() + "\nsurprise_field: 1\n")
    with pytest.raises(ConfigError):
        load_model_manifest(bad)


def test_registry_resolves_example_model() -> None:
    manifest = resolve_registered_model_manifest("qeval-mock-smoke-model", REGISTRY)
    assert manifest.id == "qeval-mock-smoke-model"


def test_registry_rejects_unknown_id() -> None:
    with pytest.raises(ConfigError, match="not registered"):
        resolve_registered_model_manifest("does-not-exist", REGISTRY)


def test_load_models_registry_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_models_registry(tmp_path / "nope.yaml")


def _manifest_for(tmp_path: Path, content: bytes) -> ModelManifest:
    f = tmp_path / "model.bin"
    f.write_bytes(content)
    import hashlib

    return ModelManifest(
        id="test-model",
        family="test",
        parameter_count="0",
        source=ModelSource(repository="local", revision="v1"),
        format="mock",
        quantization=ModelQuantization(family="none", name="none"),
        files=[
            ModelFile(
                path=str(f), sha256=hashlib.sha256(content).hexdigest(), size_bytes=len(content)
            )
        ],
        tokenizer=ModelTokenizer(source="embedded"),
        chat_template=ModelChatTemplate(source="embedded"),
        compatible_engines=["mock"],
    )


def test_verify_model_manifest_ok(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello")
    result = verify_model_manifest(manifest, cache_dir=tmp_path / "cache")
    assert result.ok
    assert result.files[0].sha256_matches is True


def test_verify_model_manifest_hash_mismatch(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello")
    # corrupt the file after the manifest was built with the original hash
    Path(manifest.files[0].path).write_bytes(b"tampered")
    result = verify_model_manifest(manifest, cache_dir=tmp_path / "cache")
    assert not result.ok
    assert result.files[0].sha256_matches is False


def test_verify_model_manifest_missing_file(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello")
    Path(manifest.files[0].path).unlink()
    result = verify_model_manifest(manifest, cache_dir=tmp_path / "cache")
    assert not result.ok
    assert result.files[0].exists is False


def test_verify_model_manifest_engine_incompatible(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello")
    result = verify_model_manifest(manifest, cache_dir=tmp_path / "cache", required_engine="vllm")
    assert not result.ok
    assert any("vllm" in e for e in result.errors)


def test_verify_or_raise_raises_on_failure(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello")
    Path(manifest.files[0].path).unlink()
    with pytest.raises(ModelVerificationError):
        verify_or_raise(manifest, cache_dir=tmp_path / "cache")


def test_verify_uses_cache_on_second_call(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello" * 1000)
    cache_dir = tmp_path / "cache"
    first = verify_model_manifest(manifest, cache_dir=cache_dir)
    assert first.files[0].sha256_checked is True
    # Second call should hit the cache (fingerprint unchanged) rather than re-hash.
    second = verify_model_manifest(manifest, cache_dir=cache_dir)
    assert second.files[0].sha256_matches is True


def test_verify_full_forces_rehash(tmp_path: Path) -> None:
    manifest = _manifest_for(tmp_path, b"hello")
    cache_dir = tmp_path / "cache"
    verify_model_manifest(manifest, cache_dir=cache_dir)
    result = verify_model_manifest(manifest, full=True, cache_dir=cache_dir)
    assert result.files[0].sha256_matches is True


def test_model_root_defaults_to_gitignored_models_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    from qeval.models import DEFAULT_MODEL_ROOT, model_root

    monkeypatch.delenv("QEVAL_MODEL_ROOT", raising=False)
    assert model_root() == DEFAULT_MODEL_ROOT == Path("models")


def test_model_root_honors_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    from qeval.models import model_root

    monkeypatch.setenv("QEVAL_MODEL_ROOT", "/data/weights")
    assert model_root() == Path("/data/weights")


def test_resolve_model_path_absolute_is_verbatim(monkeypatch: pytest.MonkeyPatch) -> None:
    from qeval.models import resolve_model_path

    monkeypatch.setenv("QEVAL_MODEL_ROOT", "/data/weights")
    assert resolve_model_path("/abs/model.gguf") == Path("/abs/model.gguf")


def test_resolve_model_path_prefers_model_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qeval.models import resolve_model_path

    root = tmp_path / "models"
    (root / "q4").mkdir(parents=True)
    (root / "q4" / "w.gguf").write_bytes(b"x")
    monkeypatch.setenv("QEVAL_MODEL_ROOT", str(root))
    assert resolve_model_path("q4/w.gguf") == root / "q4" / "w.gguf"


def test_resolve_model_path_falls_back_to_cwd_then_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from qeval.models import resolve_model_path

    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    # exists relative to CWD only (like the committed smoke fixture) -> used
    (tmp_path / "fixture.bin").write_bytes(b"x")
    monkeypatch.delenv("QEVAL_MODEL_ROOT", raising=False)
    assert resolve_model_path("fixture.bin") == Path("fixture.bin")
    # exists nowhere -> the model-root location (so errors point at models/)
    assert resolve_model_path("q4/w.gguf") == Path("models") / "q4" / "w.gguf"
