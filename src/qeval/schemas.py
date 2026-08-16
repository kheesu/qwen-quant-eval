"""Pydantic schemas for resolved configuration and run-pipeline records.

Every model here uses ``extra="forbid"`` so that unknown configuration keys or
malformed records are rejected immediately rather than silently ignored (see
AGENTS.md, "fail closed" and "no hidden experimental defaults").
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer


class Strict(BaseModel):
    """Base class: reject unknown fields, forbid mutation after construction."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- #
# Resolved experiment configuration sections (see spec section 6.2)
# --------------------------------------------------------------------------- #


class ExperimentSection(Strict):
    name: str
    description: str = ""
    seed: int
    tags: list[str] = Field(default_factory=list)


class ModelSection(Strict):
    manifest_id: str
    local_path: str
    expected_sha256: str
    format: Literal["safetensors", "gguf", "pytorch", "mock"]
    quantization: str
    tokenizer_source: Literal["model", "embedded", "external"] = "model"
    revision: str


class EngineSection(Strict):
    manifest_id: str
    engine_kind: Literal["llama_cpp", "vllm", "mlx_lm", "mock"]
    endpoint: str
    launch_managed: bool = False
    request_timeout_seconds: float = 300.0
    launch_args: list[str] = Field(default_factory=list)
    api_model: str = "local"
    engine_version_pin: str | None = None
    source_commit: str | None = None


class GenerationSection(Strict):
    mode: Literal["chat", "completion"] = "chat"
    temperature: float = 0.0
    top_p: float = 1.0
    # Truncation/penalty samplers. None means "omit from the request" so the
    # engine's own default applies — an explicit 0 is a real value and is sent.
    # Model cards specify these (Qwen3.6 coding: temp 0.6 / top_p 0.95 /
    # top_k 20), and greedy decoding on reasoning models provokes endless
    # repetition, so they are part of the condition, not incidental tuning.
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    repetition_penalty: float | None = None
    seed: int
    max_output_tokens: int
    stop: list[str] = Field(default_factory=list)
    context_length: int
    concurrency: int = 1
    kv_cache_precision: str | None = None
    mtp_enabled: bool = False
    mtp_num_speculative_tokens: int | None = None
    # Token budget for a reasoning model's chain-of-thought (llama.cpp
    # ``reasoning_budget_tokens``): None/-1 = unrestricted, 0 = end thinking
    # immediately, N>0 = at most N thinking tokens. Unlike max_output_tokens —
    # which cuts mid-thought and yields NO answer (a spurious 0) — this makes the
    # model close its reasoning and commit an answer. Hold it constant across
    # quantizations, since lower-bit models inflate chain-of-thought length.
    reasoning_budget_tokens: int | None = None


class BenchmarkSection(Strict):
    id: str
    dataset_path: str
    split: str = "test"
    max_samples: int | None = None
    # Path to a frozen JSON id-list (from scripts/freeze_subset.py). When set,
    # only examples whose id is in the list are loaded — a deterministic,
    # stratified subset, applied before max_samples.
    subset_ids_file: str | None = None


class EvaluationSection(Strict):
    evaluators: list[str]
    retain_logprobs: bool = False


class TelemetrySection(Strict):
    enabled: bool = True
    interval_seconds: float = 1.0


class RepetitionsSection(Strict):
    """How many times each example is evaluated.

    Repetitions exist to measure sampler variance, which is the cheapest way to
    lift the resolution ceiling that made most comparisons in this project
    null. That only works if repeats are *independent draws*: with a single
    fixed seed, llama.cpp seeds per request and N repetitions return N
    near-identical completions, so they add cost and no information.

    The seed for repetition k is therefore ``generation.seed + k`` (see
    :func:`seed_for_repetition`). Repetition 0 keeps the configured seed
    exactly, so every run recorded before repeats existed remains the
    ``count=1`` special case of this rule and stays comparable.
    """

    count: int = 1


def seed_for_repetition(base_seed: int, repetition_index: int) -> int:
    """The sampler seed used for one repetition.

    Deliberately a plain offset rather than a hash: the per-request seed is
    recorded in ``requests.jsonl``, and a reader who wants to know which
    repetition a request came from should be able to work it out by hand.
    """
    return base_seed + repetition_index


class OutputSection(Strict):
    root: str = "runs"


class JudgeSection(Strict):
    provider_id: str
    api_model: str
    api_key_env_var: str
    base_url: str
    temperature: float = 0.0
    rubric_version: str
    output_schema_path: str


class PerformanceSection(Strict):
    measure_throughput: bool = False
    measure_ttft: bool = True
    warmup_requests: int = 0


class ResolvedExperimentConfig(Strict):
    """The complete, fully-expanded configuration written to
    ``runs/<run-id>/resolved_config.yaml``. If it isn't in here, it wasn't
    considered part of the experiment."""

    schema_version: Literal[1] = 1
    experiment: ExperimentSection
    model: ModelSection
    engine: EngineSection
    generation: GenerationSection
    benchmark: BenchmarkSection
    evaluation: EvaluationSection
    telemetry: TelemetrySection
    repetitions: RepetitionsSection
    output: OutputSection
    judge: JudgeSection | None = None
    performance: PerformanceSection | None = None
    # Set only by `agent run`: the harness the tasks were driven through. Part
    # of the recorded condition because the same task set under two harnesses
    # is two experiments.
    harness: str | None = None
    # Also agent-only: the harness *budget* the tasks ran under (step/wall/tool
    # limits), as a readable summary string. A limit change alters what the
    # agent can do, so two runs with different limits are two conditions — the
    # BF16 pilot and a step_limit=3 probe shared an identity until this existed
    # (the fifth instance of the probe-contamination shape).
    harness_profile: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="wrap")
    def _omit_unset_agent_fields(self, handler: Any) -> dict[str, Any]:
        # `config_hash` covers the full dump, so a new field that serializes as
        # `harness: null` would silently change the hash of every single-shot
        # config ever resolved (the golden fixture guards exactly this). Unset
        # means absent: old configs keep their hash and their byte-identical
        # resolved_config.yaml; readers use .get("harness") and see None either
        # way.
        data: dict[str, Any] = handler(self)
        for field in ("harness", "harness_profile"):
            if data.get(field) is None:
                data.pop(field, None)
        return data


# --------------------------------------------------------------------------- #
# Dataset / benchmark record schemas (see spec section 8.1)
# --------------------------------------------------------------------------- #


class ChatMessage(Strict):
    role: Literal["system", "user", "assistant"]
    content: str


class ToolDefinition(Strict):
    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)  # JSON Schema


class Example(Strict):
    """The canonical example record, extended (evaluation suite spec section 6)
    to cover every benchmark family added on top of the bootstrap smoke
    benchmark. Fields irrelevant to a given family are simply left at their
    default. ``expected`` stays a free-form dict — its shape (answer,
    choice_index, numeric_answer, program_tests, json_schema, tool_calls,
    retrieval_targets, validator_command, reference_trajectory, ...) is
    determined by which evaluator(s) read it, not by this schema."""

    id: str
    benchmark_id: str | None = None
    split: str = "test"
    messages: list[ChatMessage] | None = None
    prompt: str | None = None
    expected: dict[str, Any] = Field(default_factory=dict)
    choices: list[str] | None = None
    tools: list[ToolDefinition] | None = None
    context_tokens: int | None = None
    target_output_tokens: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Generation request / response records (see spec sections 9.2, 13.1, 13.2)
# --------------------------------------------------------------------------- #


class GenerationRequest(Strict):
    run_id: str
    request_id: str
    example_id: str
    repetition_index: int
    seed: int
    messages: list[ChatMessage] | None = None
    prompt: str | None = None
    generation: GenerationSection
    submitted_at: str
    content_hash: str


class ResponseError(Strict):
    type: str
    message: str
    retryable: bool = False


class GenerationResponse(Strict):
    request_id: str
    engine_request_id: str | None = None
    text: str
    # Chain-of-thought from a reasoning model's separate channel
    # (``reasoning_content``). Kept apart from ``text`` so evaluators only ever
    # score the committed answer, while trace analysis (project map Sections
    # H/I) still has the reasoning. None when the engine reports no such channel.
    reasoning_text: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    started_at: str
    first_token_at: str | None = None
    completed_at: str
    latency_seconds: float
    time_to_first_token_seconds: float | None = None
    raw_response: dict[str, Any] = Field(default_factory=dict)
    error: ResponseError | None = None
    content_hash: str = ""


# --------------------------------------------------------------------------- #
# Metric records (see spec section 13.3)
# --------------------------------------------------------------------------- #


class MetricRecord(Strict):
    run_id: str
    request_id: str
    example_id: str
    metric: str
    value: float | None
    unit: str
    evaluator: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Model manifest contract (see spec section 7)
# --------------------------------------------------------------------------- #


class ModelSource(Strict):
    repository: str
    revision: str


class ModelQuantization(Strict):
    family: str
    name: str


class ModelFile(Strict):
    path: str
    sha256: str
    size_bytes: int


class ModelTokenizer(Strict):
    source: Literal["embedded", "model", "external"] = "embedded"
    path: str | None = None


class ModelChatTemplate(Strict):
    source: Literal["embedded", "external", "none"] = "embedded"
    path: str | None = None


class ModelMTP(Strict):
    present: bool = False
    num_speculative_tokens: int | None = None


class ModelManifest(Strict):
    id: str
    family: str
    parameter_count: str
    source: ModelSource
    format: Literal["safetensors", "gguf", "pytorch", "mock"]
    quantization: ModelQuantization
    files: list[ModelFile]
    tokenizer: ModelTokenizer
    chat_template: ModelChatTemplate
    mtp: ModelMTP = Field(default_factory=ModelMTP)
    compatible_engines: list[Literal["llama_cpp", "vllm", "mlx_lm", "mock"]]
    notes: str = ""


# --------------------------------------------------------------------------- #
# Canonical per-example result (evaluation suite spec section 23.1). The
# example schema itself (`Example`, above) was extended in place rather than
# duplicated — see its docstring.
# --------------------------------------------------------------------------- #


class EvaluationResult(Strict):
    """Canonical per-example benchmark result (evaluation suite spec 23.1)."""

    run_id: str
    benchmark_id: str
    benchmark_revision: str
    example_id: str
    repetition: int = 0
    request_id: str
    parsed_answer: str | None = None
    expected_answer: str | None = None
    correct: bool | None = None
    parse_valid: bool
    metrics: dict[str, float | None] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    failure_category: (
        Literal[
            "model_output_failure",
            "parse_failure",
            "evaluator_failure",
            "sandbox_failure",
            "engine_failure",
            "benchmark_runner_failure",
            "harness_failure",
            "infrastructure_failure",
        ]
        | None
    ) = None
