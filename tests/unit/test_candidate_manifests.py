"""Every frozen Qwen3.6 candidate manifest must be valid and registered.

These are metadata-only checks (no network, no weights): the manifests record
expected sha256/size for a later deliberate download, so here we only assert
they parse against ModelManifest and that manifests/models.yaml points at real
files with matching ids.
"""

from __future__ import annotations

from pathlib import Path

from qeval.config import load_model_manifest
from qeval.models import load_models_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "configs" / "models"
CANDIDATES = sorted(MODELS_DIR.glob("qwen36-*.yaml"))


def test_candidate_manifests_exist() -> None:
    # 22 frozen candidates were authored in W2; guard against silent loss.
    assert len(CANDIDATES) >= 22


def test_every_candidate_manifest_is_valid() -> None:
    for path in CANDIDATES:
        manifest = load_model_manifest(path)
        assert manifest.id == path.stem, f"{path}: id must match filename"
        assert manifest.files, f"{path}: no files listed"
        for f in manifest.files:
            assert len(f.sha256) == 64, f"{path}: {f.path} sha256 is not a 64-hex digest"
            assert f.size_bytes > 0, f"{path}: {f.path} has non-positive size"
        # Engine compatibility must be consistent with the checkpoint format.
        if manifest.format == "gguf":
            assert manifest.compatible_engines == ["llama_cpp"], path
        if "mlx" in manifest.id:
            assert manifest.compatible_engines == ["mlx_lm"], path


def test_all_candidates_registered() -> None:
    registry = load_models_registry(REPO_ROOT / "manifests" / "models.yaml")
    for path in CANDIDATES:
        assert path.stem in registry, f"{path.stem} missing from manifests/models.yaml"
        assert registry[path.stem] == f"configs/models/{path.name}"


def test_registry_configs_all_resolve() -> None:
    registry = load_models_registry(REPO_ROOT / "manifests" / "models.yaml")
    for manifest_id, config_rel in registry.items():
        config_path = REPO_ROOT / config_rel
        assert config_path.exists(), f"{manifest_id} -> {config_rel} does not exist"
        loaded = load_model_manifest(config_path)
        assert loaded.id == manifest_id
