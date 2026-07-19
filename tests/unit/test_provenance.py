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


def test_gpu_provenance_handles_na_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    # DGX Spark (unified memory) reports memory.total as '[N/A]'. It must be
    # recorded as a missing value (None), never crash provenance collection.
    monkeypatch.setattr(provenance.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        provenance, "_run", lambda *_a, **_k: "0, NVIDIA GB10, [N/A], 580.00"
    )
    gpus = provenance._gpu_provenance()
    assert len(gpus) == 1
    assert gpus[0]["index"] == 0
    assert gpus[0]["name"] == "NVIDIA GB10"
    assert gpus[0]["memory_total_mib"] is None
    assert gpus[0]["driver_version"] == "580.00"


def test_gpu_provenance_parses_normal_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(provenance.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(
        provenance,
        "_run",
        lambda *_a, **_k: "0, NVIDIA A100, 81920, 550.00\n1, NVIDIA A100, 81920, 550.00",
    )
    gpus = provenance._gpu_provenance()
    assert [g["index"] for g in gpus] == [0, 1]
    assert gpus[0]["memory_total_mib"] == 81920


def test_gpu_provenance_falls_back_to_position_on_bad_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provenance.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(provenance, "_run", lambda *_a, **_k: "[N/A], NVIDIA GB10, [N/A], 580.00")
    gpus = provenance._gpu_provenance()
    assert gpus[0]["index"] == 0  # position fallback
    assert gpus[0]["memory_total_mib"] is None
