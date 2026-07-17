from qeval.engines.capabilities import EngineCapabilities, check_generation_requirements


def test_no_violations_when_nothing_special_requested() -> None:
    caps = EngineCapabilities()
    violations = check_generation_requirements(
        caps, mtp_enabled=False, kv_cache_precision=None, concurrency=1, seed=None
    )
    assert violations == []


def test_mtp_violation_when_unsupported() -> None:
    caps = EngineCapabilities(mtp=False)
    violations = check_generation_requirements(
        caps, mtp_enabled=True, kv_cache_precision=None, concurrency=1, seed=None
    )
    assert any("mtp" in v for v in violations)


def test_kv_cache_violation_when_unsupported() -> None:
    caps = EngineCapabilities(kv_cache_selection=False)
    violations = check_generation_requirements(
        caps, mtp_enabled=False, kv_cache_precision="fp8", concurrency=1, seed=None
    )
    assert any("kv_cache_selection" in v for v in violations)


def test_concurrency_violation_when_unsupported() -> None:
    caps = EngineCapabilities(concurrent_requests=False)
    violations = check_generation_requirements(
        caps, mtp_enabled=False, kv_cache_precision=None, concurrency=4, seed=None
    )
    assert any("concurrent_requests" in v for v in violations)


def test_seed_violation_when_unsupported() -> None:
    caps = EngineCapabilities(seed_control=False)
    violations = check_generation_requirements(
        caps, mtp_enabled=False, kv_cache_precision=None, concurrency=1, seed=42
    )
    assert any("seed_control" in v for v in violations)


def test_capabilities_reject_unknown_field() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        EngineCapabilities(made_up_capability=True)
