"""LLM-as-a-judge request/response records and the required output schema
(spec sections 17.2, 17.3, 17.4).

Judge results are never overwritten when rerun with a newer API model — each
judge invocation is its own immutable record (spec 17.5).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

# The rubric output schema every judge provider must be able to produce.
REQUIRED_JUDGE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "trace_valid": {"type": "boolean"},
        "first_error_step": {"type": ["integer", "null"]},
        "error_type": {"type": ["string", "null"]},
        "severity": {"type": "string", "enum": ["none", "minor", "major", "critical"]},
        "later_recovery": {"type": "boolean"},
        "answer_supported_by_trace": {"type": "boolean"},
        "looping": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
    "required": [
        "trace_valid",
        "first_error_step",
        "error_type",
        "severity",
        "later_recovery",
        "answer_supported_by_trace",
        "looping",
        "confidence",
    ],
    "additionalProperties": False,
}


class JudgeVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    trace_valid: bool
    first_error_step: int | None
    error_type: str | None
    severity: Literal["none", "minor", "major", "critical"]
    later_recovery: bool
    answer_supported_by_trace: bool
    looping: bool
    confidence: float


class JudgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_request_id: str
    problem: str
    candidate_trace: str
    candidate_final_answer: str
    reference_answer: str | None = None
    rubric_version: str
    output_json_schema: dict[str, Any] = Field(default_factory=lambda: REQUIRED_JUDGE_OUTPUT_SCHEMA)
    provider_id: str
    api_model: str
    temperature: float = 0.0
    content_hash: str


class JudgeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    judge_request_id: str
    provider_request_id: str | None
    raw_response: dict[str, Any]
    parsed: JudgeVerdict | None
    parsing_status: Literal["ok", "malformed", "refused", "error"]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_estimate_usd: float | None = None
    retry_history: list[str] = Field(default_factory=list)
    model_identifier_returned: str | None = None
    timestamp: str
