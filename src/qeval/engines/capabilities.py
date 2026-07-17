"""Engine capability declarations.

An experiment that requires a capability an engine doesn't declare must fail
before submitting any requests (spec section 2.7, 9.1).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class EngineCapabilities(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    chat_completion: bool = False
    text_completion: bool = False
    log_probabilities: bool = False
    seed_control: bool = False
    json_schema_constraints: bool = False
    tool_calls: bool = False
    mtp: bool = False
    kv_cache_selection: bool = False
    managed_launch: bool = False
    streaming: bool = False
    concurrent_requests: bool = False


REQUIRED_CAPABILITY_FIELDS: dict[str, str] = {
    "mtp_enabled": "mtp",
    "kv_cache_precision": "kv_cache_selection",
}


def check_generation_requirements(
    capabilities: EngineCapabilities,
    mtp_enabled: bool,
    kv_cache_precision: str | None,
    concurrency: int,
    seed: int | None,
) -> list[str]:
    """Return a list of human-readable violations, empty if all requirements
    are satisfied. Callers should raise UnsupportedCapabilityError if non-empty."""
    violations = []
    if mtp_enabled and not capabilities.mtp:
        violations.append("generation.mtp_enabled=true but engine does not declare mtp support")
    if kv_cache_precision is not None and not capabilities.kv_cache_selection:
        violations.append(
            "generation.kv_cache_precision is set but engine does not declare "
            "kv_cache_selection support"
        )
    if concurrency > 1 and not capabilities.concurrent_requests:
        violations.append(
            f"generation.concurrency={concurrency} but engine does not declare "
            "concurrent_requests support"
        )
    if seed is not None and not capabilities.seed_control:
        violations.append("generation.seed is set but engine does not declare seed_control support")
    return violations
