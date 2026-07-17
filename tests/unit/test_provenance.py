import pytest

from qeval import provenance


def test_secret_looking_env_vars_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QEVAL_MODEL_ROOT", "/data/models")
    monkeypatch.setenv("QEVAL_SECRET_KEY", "sk-super-secret-value")
    result = provenance.collect_software_provenance()
    assert result["environment_variables"]["QEVAL_MODEL_ROOT"] == "/data/models"
    assert result["environment_variables"]["QEVAL_SECRET_KEY"] == "<redacted>"


def test_unrelated_env_vars_are_not_captured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SOME_UNRELATED_VAR", "value")
    result = provenance.collect_software_provenance()
    assert "SOME_UNRELATED_VAR" not in result["environment_variables"]


def test_git_provenance_reports_commit() -> None:
    result = provenance.collect_git_provenance(".")
    assert len(result["commit"]) == 40
    assert isinstance(result["dirty"], bool)


def test_hardware_provenance_has_required_fields() -> None:
    result = provenance.collect_hardware_provenance()
    for field in ("os", "machine_architecture", "hostname", "total_ram_bytes", "gpus"):
        assert field in result
