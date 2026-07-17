from pathlib import Path

import pytest

from qeval.config import apply_overrides, config_hash, resolve_experiment_config
from qeval.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_CONFIG = REPO_ROOT / "configs" / "experiments" / "smoke.yaml"


@pytest.fixture(autouse=True)
def _chdir_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    # `includes:` and dataset paths are resolved relative to cwd, matching how
    # `uv run qeval` is invoked from the repo root.
    monkeypatch.chdir(REPO_ROOT)


def test_resolve_smoke_config_succeeds() -> None:
    resolved = resolve_experiment_config(SMOKE_CONFIG)
    assert resolved.experiment.name == "smoke-qwen36"
    assert resolved.engine.engine_kind == "mock"
    assert resolved.benchmark.id == "smoke-exact-match"


def test_resolve_is_deterministic() -> None:
    a = resolve_experiment_config(SMOKE_CONFIG)
    b = resolve_experiment_config(SMOKE_CONFIG)
    assert config_hash(a) == config_hash(b)


def test_override_changes_hash() -> None:
    a = resolve_experiment_config(SMOKE_CONFIG)
    b = resolve_experiment_config(SMOKE_CONFIG, ["generation.temperature=0.7"])
    assert config_hash(a) != config_hash(b)
    assert b.generation.temperature == 0.7


def test_unknown_top_level_key_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text(SMOKE_CONFIG.read_text() + "\nnot_a_real_section: 1\n")
    with pytest.raises(ConfigError):
        resolve_experiment_config(bad)


def test_unknown_nested_key_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    text = SMOKE_CONFIG.read_text().replace("seed: 42", "seed: 42\n  surprise_field: 1", 1)
    bad.write_text(text)
    with pytest.raises(ConfigError):
        resolve_experiment_config(bad)


def test_cross_field_validation_rejects_max_tokens_over_context() -> None:
    with pytest.raises(ConfigError, match="max_output_tokens"):
        resolve_experiment_config(
            SMOKE_CONFIG,
            ["generation.max_output_tokens=999999"],
        )


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        resolve_experiment_config(tmp_path / "nope.yaml")


def test_apply_overrides_parses_yaml_scalars() -> None:
    merged = apply_overrides(
        {"generation": {}}, ["generation.temperature=0.5", "generation.seed=7"]
    )
    assert merged["generation"]["temperature"] == 0.5
    assert merged["generation"]["seed"] == 7


def test_apply_overrides_rejects_malformed_entry() -> None:
    with pytest.raises(ConfigError):
        apply_overrides({}, ["not-a-key-value-pair"])


def test_interpolation_rejected_outside_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOME_VAR", "value")
    bad = tmp_path / "bad.yaml"
    text = SMOKE_CONFIG.read_text().replace("name: smoke-qwen36", 'name: "${SOME_VAR}"')
    bad.write_text(text)
    with pytest.raises(ConfigError, match="interpolation"):
        resolve_experiment_config(bad)


def test_missing_env_var_for_allowed_field_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    text = SMOKE_CONFIG.read_text().replace("root: runs", "root: ${QEVAL_DEFINITELY_UNSET_VAR}")
    bad.write_text(text)
    with pytest.raises(ConfigError):
        resolve_experiment_config(bad)
