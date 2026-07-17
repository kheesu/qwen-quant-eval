"""KV-cache sweep conditions (evaluation suite spec section 16). Configuration
constants plus a thin wrapper around the engine-confirmation check already
built in ``qeval.suites.validation`` — this module doesn't duplicate that
logic, it just names the conditions.
"""

from __future__ import annotations

from typing import Any

from qeval.suites.validation import validate_kv_cache_confirmed

LLAMA_CPP_KV_CACHE_CONDITIONS: list[str] = ["f16_f16", "q8_q8", "q4_q4"]
VLLM_KV_CACHE_CONDITIONS: list[str] = ["bf16", "fp8"]


def confirm_kv_cache(requested: str, engine_inspection_extra: dict[str, Any]) -> list[str]:
    """Returns violations (empty = confirmed). Reject configurations where
    the engine cannot confirm the requested cache format, per spec 16."""
    return validate_kv_cache_confirmed(requested, engine_inspection_extra)
