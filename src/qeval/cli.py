"""qeval command-line interface (spec section 18)."""

from __future__ import annotations

import contextlib
import os
import platform
import shutil
import sys
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console
from rich.table import Table

from qeval import config as config_mod
from qeval import models as models_mod
from qeval import provenance
from qeval.benchmarks.registry import get_benchmark
from qeval.engines import build_engine_adapter
from qeval.engines.capabilities import check_generation_requirements
from qeval.errors import (
    ConfigError,
    EngineError,
    ModelVerificationError,
    QEvalError,
    UnsupportedCapabilityError,
)
from qeval.hashing import sha256_config
from qeval.io import append_jsonl, atomic_write_json, read_jsonl
from qeval.run import Run, RunState, make_run_id, utc_now_iso
from qeval.schemas import GenerationRequest, GenerationResponse, seed_for_repetition
from qeval.telemetry.base import TelemetryCollector
from qeval.telemetry.common import CommonTelemetryCollector
from qeval.telemetry.nvidia import NvidiaTelemetryCollector

console = Console()
err_console = Console(stderr=True)

app = typer.Typer(
    name="qeval", help="Reproducible evaluation harness for Qwen3.6.", no_args_is_help=True
)
config_app = typer.Typer(help="Configuration commands.")
model_app = typer.Typer(help="Model manifest commands.")
engine_app = typer.Typer(help="Engine adapter commands.")
run_app = typer.Typer(
    help="Run experiments and validate run directories.", invoke_without_command=True
)
suite_app = typer.Typer(help="Plan and run benchmark suites.")
agent_app = typer.Typer(help="Validate and run agent harnesses.")
judge_app = typer.Typer(help="Run and calibrate LLM-as-a-judge providers.")
sweep_app = typer.Typer(help="Plan (and, eventually, run) parameter sweeps.")
export_app = typer.Typer(help="Export normalized analysis tables from run directories.")
benchmark_app = typer.Typer(help="Prepare, verify, and smoke-test benchmark definitions.")
divergence_app = typer.Typer(help="Compare responses for teacher-forced/free-running divergence.")
teacher_forced_app = typer.Typer(help="Teacher-forced logprob traces and comparisons.")
fidelity_app = typer.Typer(help="Fidelity metrics: perplexity and logprob scoring.")
analyze_app = typer.Typer(help="Statistics over exported long-format tables.")
app.add_typer(config_app, name="config")
app.add_typer(model_app, name="model")
app.add_typer(engine_app, name="engine")
app.add_typer(run_app, name="run")
app.add_typer(suite_app, name="suite")
app.add_typer(agent_app, name="agent")
app.add_typer(judge_app, name="judge")
app.add_typer(sweep_app, name="sweep")
app.add_typer(export_app, name="export")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(divergence_app, name="divergence")
divergence_app.add_typer(teacher_forced_app, name="teacher-forced")
app.add_typer(fidelity_app, name="fidelity")
app.add_typer(analyze_app, name="analyze")


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key and key not in os.environ:
            os.environ[key] = value.strip()


_load_dotenv()


# --------------------------------------------------------------------------- #
# doctor
# --------------------------------------------------------------------------- #


class DoctorCheck:
    def __init__(self, name: str, ok: bool, required: bool, detail: str) -> None:
        self.name = name
        self.ok = ok
        self.required = required
        self.detail = detail


def _check(name: str, ok: bool, detail: str, required: bool = True) -> DoctorCheck:
    return DoctorCheck(name, ok, required, detail)


def _doctor_core() -> list[DoctorCheck]:
    checks = []
    py_ok = sys.version_info[:2] in ((3, 11), (3, 12))
    checks.append(_check("python_version", py_ok, sys.version.split()[0]))
    uv_path = shutil.which("uv")
    checks.append(_check("uv_present", uv_path is not None, uv_path or "not found"))
    git_path = shutil.which("git")
    checks.append(_check("git_present", git_path is not None, git_path or "not found"))
    env_root = os.environ.get("QEVAL_MODEL_ROOT")
    root = models_mod.model_root()
    try:
        root.mkdir(parents=True, exist_ok=True)
        root_ok = True
    except OSError:
        root_ok = False
    source = "from QEVAL_MODEL_ROOT" if env_root else "default, gitignored"
    checks.append(
        _check(
            "model_root_configured",
            root_ok,
            f"{root} ({source})",
            required=False,
        )
    )
    disk = shutil.disk_usage(".")
    checks.append(
        _check(
            "storage_available",
            disk.free > 1024 * 1024 * 1024,
            f"{disk.free / (1024**3):.1f} GiB free",
        )
    )
    checks.append(
        _check(
            "architecture_detected",
            True,
            f"{platform.system()}/{platform.machine()}",
            required=False,
        )
    )
    return checks


def _doctor_llama_cpp(backend: str) -> list[DoctorCheck]:
    checks = []
    cmake_path = shutil.which("cmake")
    checks.append(_check("cmake_present", cmake_path is not None, cmake_path or "not found"))
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    checks.append(_check("c_compiler_present", compiler is not None, compiler or "not found"))
    build_dir = Path(f".vendor/llama.cpp/build-{backend}")
    manifest_path = build_dir / "build_manifest.json"
    checks.append(
        _check(
            "build_manifest_present",
            manifest_path.exists(),
            str(manifest_path) if manifest_path.exists() else f"not built yet: {manifest_path}",
        )
    )
    if backend == "cuda":
        nvidia_smi = shutil.which("nvidia-smi")
        checks.append(
            _check("nvidia_smi_present", nvidia_smi is not None, nvidia_smi or "not found")
        )
        nvcc = shutil.which("nvcc")
        checks.append(
            _check("cuda_toolkit_present", nvcc is not None, nvcc or "nvcc not found on PATH")
        )
    else:
        is_macos_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
        checks.append(
            _check("apple_silicon_macos", is_macos_arm, f"{platform.system()}/{platform.machine()}")
        )
        checks.append(
            _check(
                "xcode_clt_present",
                shutil.which("xcrun") is not None,
                "xcrun found" if shutil.which("xcrun") else "Xcode command line tools not found",
            )
        )
    return checks


def _doctor_vllm() -> list[DoctorCheck]:
    checks = []
    env_lock = Path("infra/vllm/env.lock.yaml")
    checks.append(
        _check(
            "env_lock_present", env_lock.exists(), str(env_lock) if env_lock.exists() else "missing"
        )
    )
    uv_lock = Path("infra/vllm/uv.lock")
    checks.append(
        _check("uv_lock_present", uv_lock.exists(), str(uv_lock) if uv_lock.exists() else "missing")
    )
    venv_path = Path("infra/vllm/.venv")
    checks.append(
        _check(
            "vllm_env_synced",
            venv_path.exists(),
            str(venv_path)
            if venv_path.exists()
            else "not synced yet — run `cd infra/vllm && uv sync --locked`",
        )
    )
    nvidia_smi = shutil.which("nvidia-smi")
    checks.append(_check("nvidia_smi_present", nvidia_smi is not None, nvidia_smi or "not found"))
    return checks


def _doctor_mlx_lm() -> list[DoctorCheck]:
    checks = []
    is_macos_arm = platform.system() == "Darwin" and platform.machine() == "arm64"
    checks.append(
        _check("apple_silicon_macos", is_macos_arm, f"{platform.system()}/{platform.machine()}")
    )
    env_lock = Path("infra/mlx_lm/env.lock.yaml")
    checks.append(
        _check(
            "env_lock_present", env_lock.exists(), str(env_lock) if env_lock.exists() else "missing"
        )
    )
    uv_lock = Path("infra/mlx_lm/uv.lock")
    checks.append(
        _check("uv_lock_present", uv_lock.exists(), str(uv_lock) if uv_lock.exists() else "missing")
    )
    venv_path = Path("infra/mlx_lm/.venv")
    checks.append(
        _check(
            "mlx_lm_env_synced",
            venv_path.exists(),
            str(venv_path)
            if venv_path.exists()
            else "not synced yet — run `cd infra/mlx_lm && uv sync --locked` (macOS arm64 only)",
        )
    )
    return checks


_PROFILES: dict[str, Callable[[], list[DoctorCheck]]] = {
    "core": _doctor_core,
    "llama-cpp-cuda": lambda: _doctor_core() + _doctor_llama_cpp("cuda"),
    "llama-cpp-metal": lambda: _doctor_core() + _doctor_llama_cpp("metal"),
    "vllm-dgx": lambda: _doctor_core() + _doctor_vllm(),
    "mlx-lm-metal": lambda: _doctor_core() + _doctor_mlx_lm(),
}


@app.command()
def doctor(profile: str = typer.Option("core", help=f"One of: {', '.join(_PROFILES)}")) -> None:
    """Collect and display platform provenance; exit nonzero if a required check fails."""
    if profile not in _PROFILES:
        err_console.print(f"[red]unknown profile '{profile}'. choices: {list(_PROFILES)}[/red]")
        raise typer.Exit(code=2)
    checks = _PROFILES[profile]()
    table = Table(title=f"qeval doctor --profile {profile}")
    table.add_column("check")
    table.add_column("status")
    table.add_column("required")
    table.add_column("detail")
    all_required_ok = True
    for c in checks:
        status = "[green]OK[/green]" if c.ok else "[red]FAIL[/red]"
        if c.required and not c.ok:
            all_required_ok = False
        table.add_row(c.name, status, "yes" if c.required else "no", c.detail)
    console.print(table)
    hw = provenance.collect_hardware_provenance()
    console.print(
        f"hardware: {hw['os']} {hw['machine_architecture']}, {len(hw['gpus'])} GPU(s) detected"
    )
    if not all_required_ok:
        err_console.print(f"[red]profile '{profile}' is not ready[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]profile '{profile}' is ready[/green]")


# --------------------------------------------------------------------------- #
# config resolve
# --------------------------------------------------------------------------- #


@config_app.command("resolve")
def config_resolve(
    config: Path = typer.Option(
        ..., "--config", exists=True, help="Path to an experiment YAML file."
    ),
    set_: list[str] = typer.Option([], "--set", help="Override, e.g. generation.temperature=0.5"),
    output: Path | None = typer.Option(
        None, "--output", help="Write resolved YAML here instead of stdout."
    ),
) -> None:
    """Resolve, validate, and print an experiment configuration and its hash."""
    try:
        resolved = config_mod.resolve_experiment_config(config, set_)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    digest = sha256_config(resolved.model_dump(mode="json"))
    resolved_yaml = yaml.safe_dump(
        resolved.model_dump(mode="json"), sort_keys=True, default_flow_style=False
    )
    if output:
        output.write_text(resolved_yaml)
        console.print(f"wrote resolved config to {output}")
    else:
        console.print(resolved_yaml)
    console.print(f"[bold]config_hash:[/bold] {digest}")


# --------------------------------------------------------------------------- #
# model verify
# --------------------------------------------------------------------------- #


@model_app.command("verify")
def model_verify(
    config: Path = typer.Option(
        ..., "--config", exists=True, help="Path to a model manifest YAML file."
    ),
    full: bool = typer.Option(
        False, "--full", help="Force a full re-hash instead of using the cache."
    ),
) -> None:
    """Verify a registered model's files: existence, size, hash, permissions, format."""
    try:
        manifest = config_mod.load_model_manifest(config)
        result = models_mod.verify_model_manifest(manifest, full=full)
    except (ConfigError, ModelVerificationError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    table = Table(title=f"model verify: {manifest.id}")
    table.add_column("file")
    table.add_column("exists")
    table.add_column("size_ok")
    table.add_column("sha256_ok")
    for f in result.files:
        table.add_row(f.path, str(f.exists), str(f.size_matches), str(f.sha256_matches))
    console.print(table)
    if result.errors:
        for e in result.errors:
            err_console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]model '{manifest.id}' verified OK[/green]")


# --------------------------------------------------------------------------- #
# engine inspect / health
# --------------------------------------------------------------------------- #


def _load_engine_section_from_config(config_path: Path) -> Any:
    from qeval.schemas import EngineSection

    doc = config_mod.load_yaml(config_path)
    try:
        return EngineSection.model_validate(doc)
    except Exception as exc:  # noqa: BLE001 - surfaced as ConfigError below
        raise ConfigError(f"invalid engine config {config_path}: {exc}") from exc


@engine_app.command("inspect")
def engine_inspect(config: Path = typer.Option(..., "--config", exists=True)) -> None:
    """Print engine version/build identity. Fails if version cannot be determined."""
    try:
        engine_section = _load_engine_section_from_config(config)
        adapter = build_engine_adapter(engine_section)
        inspection = adapter.inspect()
    except QEvalError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(inspection.model_dump())


@engine_app.command("health")
def engine_health(config: Path = typer.Option(..., "--config", exists=True)) -> None:
    """Check whether an engine's health endpoint reports healthy."""
    try:
        engine_section = _load_engine_section_from_config(config)
        adapter = build_engine_adapter(engine_section)
        status = adapter.healthcheck()
    except QEvalError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(status.model_dump())
    if not status.healthy:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# run / run validate
# --------------------------------------------------------------------------- #


class _TelemetryRecorder:
    def __init__(self, run_dir: Path, interval_seconds: float) -> None:
        self.run_dir = run_dir
        self.interval_seconds = max(interval_seconds, 0.1)
        self._collectors: list[TelemetryCollector] = [
            CommonTelemetryCollector(),
            NvidiaTelemetryCollector(),
        ]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self) -> None:
        while not self._stop.is_set():
            for collector in self._collectors:
                if collector.is_available() or collector.source == "common":
                    try:
                        sample = collector.sample()
                        append_jsonl(self.run_dir / "telemetry.jsonl", sample.model_dump())
                    except Exception:  # noqa: BLE001 - telemetry must never crash a run
                        pass
            self._stop.wait(self.interval_seconds)


def _build_request(
    run_id: str, example: Any, rendered: Any, generation: Any, repetition_index: int
) -> GenerationRequest:
    from qeval.hashing import sha256_config

    content_hash = sha256_config(
        {
            "messages": [m.model_dump() for m in rendered.messages] if rendered.messages else None,
            "prompt": rendered.prompt,
            "generation": generation.model_dump(),
            "repetition_index": repetition_index,
        }
    )
    return GenerationRequest(
        run_id=run_id,
        request_id=str(uuid.uuid4()),
        example_id=example.id,
        repetition_index=repetition_index,
        # `generation` is already the per-repetition section (see the run loop),
        # so its seed is the derived one and the record stays self-consistent:
        # request.seed is what the engine is sent, request.generation.seed is
        # what the request says it asked for.
        seed=generation.seed,
        messages=rendered.messages,
        prompt=rendered.prompt,
        generation=generation,
        submitted_at=utc_now_iso(),
        content_hash=content_hash,
    )


def _execute_run(config_path: Path, overrides: list[str], previous_run_id: str | None) -> None:
    try:
        resolved = config_mod.resolve_experiment_config(config_path, overrides)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    execute_resolved_run(resolved, previous_run_id)


def execute_resolved_run(resolved: Any, previous_run_id: str | None = None) -> Run:
    """The run body shared by `qeval run` and `qeval suite run` — everything
    after config resolution. Callers pass in an already-resolved
    ``ResolvedExperimentConfig`` so a suite can synthesize one per benchmark
    without going through a YAML file on disk."""
    digest = config_mod.config_hash(resolved)
    run_id = make_run_id(resolved.experiment.name, digest)
    run_root = Path(os.environ.get("QEVAL_RUN_ROOT", resolved.output.root))
    run = Run(run_root, run_id, resolved.experiment.name)
    run.create_directory(previous_run_id=previous_run_id)
    console.print(f"[bold]run directory:[/bold] {run.dir}")

    stdout_log = (run.dir / "stdout.log").open("a", encoding="utf-8")
    stderr_log = (run.dir / "stderr.log").open("a", encoding="utf-8")

    def _out(msg: str) -> None:
        console.print(msg)
        print(msg, file=stdout_log, flush=True)

    def _err(msg: str) -> None:
        err_console.print(msg)
        print(msg, file=stderr_log, flush=True)

    telemetry_recorder: _TelemetryRecorder | None = None
    engine = None
    try:
        run.install_signal_handlers()
        run.transition(RunState.VALIDATING)
        config_mod.write_resolved_config(resolved, run.dir)

        atomic_write_json(run.dir / "git.json", provenance.collect_git_provenance())
        atomic_write_json(run.dir / "hardware.json", provenance.collect_hardware_provenance())
        atomic_write_json(run.dir / "environment.json", provenance.collect_software_provenance())

        manifest = models_mod.resolve_registered_model_manifest(resolved.model.manifest_id)
        matching_file = next(
            (
                f
                for f in manifest.files
                if Path(f.path).resolve() == Path(resolved.model.local_path).resolve()
            ),
            None,
        )
        if matching_file is None:
            raise ConfigError(
                f"experiment model.local_path '{resolved.model.local_path}' is not listed in "
                f"the registered manifest for '{resolved.model.manifest_id}'"
            )
        if matching_file.sha256 != resolved.model.expected_sha256:
            raise ConfigError(
                "experiment model.expected_sha256 does not match the registered manifest's "
                f"declared hash for '{resolved.model.local_path}'"
            )
        model_result = models_mod.verify_or_raise(
            manifest, required_engine=resolved.engine.engine_kind
        )
        atomic_write_json(
            run.dir / "model.json",
            {"manifest": manifest.model_dump(), "verification": model_result.model_dump()},
        )

        dataset_path = Path(resolved.benchmark.dataset_path)
        from qeval.hashing import sha256_file

        atomic_write_json(
            run.dir / "dataset.json",
            {
                "benchmark_id": resolved.benchmark.id,
                "dataset_path": str(dataset_path),
                "dataset_sha256": sha256_file(dataset_path),
            },
        )

        benchmark = get_benchmark(resolved.benchmark.id)
        examples = list(benchmark.load_examples(resolved.benchmark))
        # The mock engine has no model to run, so it echoes canned answers taken
        # straight from the dataset's `expected`/`metadata.mock_response` fields.
        # This is a smoke-test convenience, not something a real adapter does.
        mock_responses = {
            example.id: str(
                example.metadata.get("mock_response", example.expected.get("answer", ""))
            )
            for example in examples
        }

        if run.interrupted:
            run.transition(RunState.INTERRUPTED)
            return run

        run.transition(RunState.STARTING_ENGINE)
        engine_section = resolved.engine
        if engine_section.launch_managed and engine_section.launch_args:
            from qeval.engines import render_launch_command

            engine_section = engine_section.model_copy(
                update={
                    "launch_args": render_launch_command(
                        engine_section.launch_args,
                        model_path=str(models_mod.resolve_model_path(resolved.model.local_path)),
                        context_length=resolved.generation.context_length,
                        concurrency=resolved.generation.concurrency,
                        endpoint=engine_section.endpoint,
                    )
                }
            )
        engine = build_engine_adapter(
            engine_section,
            run_dir=run.dir,
            mock_responses=mock_responses,
            concurrency=resolved.generation.concurrency,
        )
        capabilities = engine.capabilities()
        violations = check_generation_requirements(
            capabilities,
            mtp_enabled=resolved.generation.mtp_enabled,
            kv_cache_precision=resolved.generation.kv_cache_precision,
            concurrency=resolved.generation.concurrency,
            seed=resolved.generation.seed,
        )
        if violations:
            raise UnsupportedCapabilityError("; ".join(violations))
        engine.start()
        health = engine.healthcheck()
        if not health.healthy:
            raise EngineError(f"engine failed health check: {health.detail}")
        atomic_write_json(run.dir / "engine.json", engine.inspect().model_dump())
        run.transition(RunState.READY)

        if resolved.telemetry.enabled:
            telemetry_recorder = _TelemetryRecorder(run.dir, resolved.telemetry.interval_seconds)
            telemetry_recorder.start()

        run.transition(RunState.RUNNING)
        responses: list[GenerationResponse] = []
        examples_by_request: dict[str, Any] = {}
        for repetition_index in range(resolved.repetitions.count):
            if run.interrupted:
                break
            # Each repetition draws with its own seed. A fixed seed would make
            # repeats near-duplicates of one another, so `repetitions.count`
            # would cost N times as much and measure nothing new.
            repetition_generation = resolved.generation.model_copy(
                update={"seed": seed_for_repetition(resolved.generation.seed, repetition_index)}
            )
            batch_requests = []
            for example in examples:
                rendered = benchmark.build_request(example, repetition_generation)
                request = _build_request(
                    run.run_id, example, rendered, repetition_generation, repetition_index
                )
                append_jsonl(run.dir / "requests.jsonl", request.model_dump())
                batch_requests.append(request)
                examples_by_request[request.request_id] = example
            batch_responses = engine.generate(batch_requests)
            for response in batch_responses:
                append_jsonl(run.dir / "responses.jsonl", response.model_dump())
                responses.append(response)

        if run.interrupted:
            run.transition(RunState.INTERRUPTED)
            return run

        run.transition(RunState.EVALUATING)
        for response in responses:
            example = examples_by_request[response.request_id]
            metric_records = benchmark.evaluate(
                run.run_id, example, response, resolved.evaluation.evaluators
            )
            for record in metric_records:
                append_jsonl(run.dir / "metrics.jsonl", record.model_dump())

        run.transition(RunState.FINALIZING)
        summary = _build_summary(run, resolved, examples, responses)
        atomic_write_json(run.dir / "summary.json", summary)
        run.transition(RunState.COMPLETED)
        _out(f"[green]run completed:[/green] {run.dir} (state={run.state.value})")
    except Exception as exc:
        # Any exception — expected (QEvalError) or not — must still leave the run
        # directory in a terminal failure state rather than stuck mid-run (fail
        # closed, spec section 2.7).
        failure_state = {
            RunState.VALIDATING: RunState.VALIDATION_FAILED,
            RunState.STARTING_ENGINE: RunState.ENGINE_START_FAILED,
            RunState.RUNNING: RunState.RUN_FAILED,
            RunState.EVALUATING: RunState.EVALUATION_FAILED,
        }.get(run.state, RunState.RUN_FAILED)
        run.log_event("error", {"message": str(exc), "type": type(exc).__name__})
        run.transition(failure_state)
        _err(f"[red]run failed ({failure_state.value}):[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        if telemetry_recorder is not None:
            telemetry_recorder.stop()
        if engine is not None:
            with contextlib.suppress(Exception):  # never let cleanup mask the real failure
                engine.stop()
            close = getattr(engine, "close", None)
            if callable(close):
                close()
        run.restore_signal_handlers()
        _out(f"final run state: {run.state.value}")
        stdout_log.close()
        stderr_log.close()
    return run


def _build_summary(
    run: Run, resolved: Any, examples: list[Any], responses: list[GenerationResponse]
) -> dict[str, Any]:
    import statistics

    metrics_records = read_jsonl(run.dir / "metrics.jsonl")
    by_metric: dict[str, list[float]] = {}
    for record in metrics_records:
        if record["value"] is not None:
            by_metric.setdefault(record["metric"], []).append(record["value"])
    metric_summary = {}
    for name, values in by_metric.items():
        entry: dict[str, float | int] = {"mean": statistics.mean(values), "count": len(values)}
        if name.endswith("_seconds"):
            sorted_values = sorted(values)
            entry["median"] = statistics.median(sorted_values)
            entry["p95"] = sorted_values[
                min(len(sorted_values) - 1, int(len(sorted_values) * 0.95))
            ]
        metric_summary[name] = entry

    failed = sum(1 for r in responses if r.error is not None)
    run_manifest = read_jsonl(run.dir / "events.jsonl")
    started_at = run_manifest[0]["timestamp"] if run_manifest else utc_now_iso()
    completed_at = utc_now_iso()
    return {
        "run_id": run.run_id,
        # `run` is still in FINALIZING while this is built (see _execute_run) —
        # reaching this point means the run is about to be marked COMPLETED.
        "status": RunState.COMPLETED.value,
        "experiment_name": resolved.experiment.name,
        "model_id": resolved.model.manifest_id,
        "engine_id": resolved.engine.manifest_id,
        "samples_requested": len(examples) * resolved.repetitions.count,
        "samples_completed": len(responses) - failed,
        "samples_failed": failed,
        "metrics": metric_summary,
        "started_at": started_at,
        "completed_at": completed_at,
    }


@run_app.callback(invoke_without_command=True)
def run_main(
    ctx: typer.Context,
    config: Path | None = typer.Option(None, "--config", help="Path to an experiment YAML file."),
    set_: list[str] = typer.Option([], "--set", help="Override, e.g. generation.temperature=0.5"),
    previous_run_id: str | None = typer.Option(
        None, "--previous-run-id", help="Explicit reference to the run being retried."
    ),
) -> None:
    if ctx.invoked_subcommand is not None:
        return
    if config is None:
        err_console.print("[red]--config is required[/red]")
        raise typer.Exit(code=2)
    if not config.exists():
        err_console.print(f"[red]config file not found: {config}[/red]")
        raise typer.Exit(code=2)
    _execute_run(config, set_, previous_run_id)


@run_app.command("validate")
def run_validate(
    run_dir: Path = typer.Option(..., "--run-dir", exists=True, file_okay=False),
) -> None:
    """Validate a run directory: required files present, request/response/metric
    referential integrity, and a plausible terminal state."""
    from qeval.run import validate_run_directory

    problems = validate_run_directory(run_dir)

    status_path = run_dir / "status.json"
    if status_path.exists():
        import orjson

        status = orjson.loads(status_path.read_bytes())
        console.print(f"run state: {status['state']}")

    if problems:
        for p in problems:
            err_console.print(f"[red]{p}[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]run directory is valid:[/green] {run_dir}")


@run_app.command("archive")
def run_archive(
    run_dir: Path = typer.Option(..., "--run-dir", exists=True, file_okay=False),
) -> None:
    """Verify integrity, compute a content hash, and gzip the large
    plain-text logs (spec section 32). Never touches requests/responses/
    metrics.jsonl — those stay exactly as written, uncompressed, so
    `run validate` and every export command keep working unchanged."""
    import gzip
    import shutil

    from qeval.hashing import sha256_file
    from qeval.run import validate_run_directory

    problems = validate_run_directory(run_dir)
    if problems:
        for p in problems:
            err_console.print(f"[red]{p}[/red]")
        err_console.print("[red]refusing to archive an invalid run directory[/red]")
        raise typer.Exit(code=1)

    file_hashes = {f.name: sha256_file(f) for f in sorted(run_dir.iterdir()) if f.is_file()}
    content_hash = sha256_config(file_hashes)

    compressed = []
    for name in ("stdout.log", "stderr.log", "telemetry.jsonl"):
        path = run_dir / name
        if not path.exists() or path.stat().st_size == 0:
            continue
        gz_path = path.with_suffix(path.suffix + ".gz")
        with path.open("rb") as src, gzip.open(gz_path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        path.unlink()
        compressed.append(name)

    atomic_write_json(
        run_dir / "archive_manifest.json",
        {
            "content_hash": content_hash,
            "archived_at": utc_now_iso(),
            "compressed_files": compressed,
            "file_hashes": file_hashes,
        },
    )
    console.print(f"[green]archived:[/green] {run_dir} (content_hash={content_hash[:16]}...)")
    if compressed:
        console.print(f"compressed: {compressed}")


# --------------------------------------------------------------------------- #
# agent validate / run
# --------------------------------------------------------------------------- #


@agent_app.command("prepare")
def agent_prepare(harness: Path = typer.Option(..., "--harness", exists=True)) -> None:
    """Vendor a harness's pinned upstream source (spec section 2/5: explicit,
    never triggered by an ordinary run). Clones the manifests/harness_sources.yaml
    entry into .vendor/. Installing its pinned environment
    (`cd infra/<harness> && uv sync --locked`) is a separate step."""
    from qeval.agents.config import load_harness_config
    from qeval.external.base import (
        ExternalToolUnavailable,
        load_external_source_manifest,
        prepare_external_repository,
    )

    try:
        harness_config = load_harness_config(harness)
        manifest = load_external_source_manifest(
            Path("manifests/harness_sources.yaml"), harness_config.harness_id
        )
        local_path = prepare_external_repository(manifest)
    except (ConfigError, ExternalToolUnavailable) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]vendored {harness_config.harness_id} at {local_path}[/green]")
    console.print(
        "[yellow]next: install its pinned environment "
        f"(`cd infra/{harness_config.harness_id.replace('-', '_')} && uv sync --locked`) "
        "and re-run `qeval agent validate`.[/yellow]"
    )


@agent_app.command("validate")
def agent_validate(harness: Path = typer.Option(..., "--harness", exists=True)) -> None:
    """Inspect a harness and run its trivial-task validation probe (spec
    section 27.3) — must pass before `agent run` is used for real evaluation."""
    from qeval.agents.base import AgentTask
    from qeval.agents.config import build_harness_adapter, load_harness_config

    try:
        harness_config = load_harness_config(harness)
        adapter = build_harness_adapter(harness_config)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(adapter.inspect().model_dump())
    result = adapter.validate(AgentTask(id="validation-probe", prompt="probe"))
    console.print(result.model_dump())
    if not result.ok:
        raise typer.Exit(code=1)


def _load_subset_ids(path: Path) -> set[str]:
    """The ids of a frozen subset file (scripts/freeze_subset.py /
    prepare_swe_bench_lite.py shard|freeze): ``{"ids": [...]}``."""
    import json

    doc = json.loads(path.read_text())
    ids = doc.get("ids") if isinstance(doc, dict) else None
    if not isinstance(ids, list) or not ids:
        raise ConfigError(f"subset id-list {path} has no non-empty 'ids' list")
    return {str(i) for i in ids}


def _archive_harness_artifacts(sandbox_root: Path, run_dir: Path, task_id: str) -> None:
    """Copy a harness's own artifacts out of the sandbox before it is destroyed.

    Harnesses write whatever they want to keep (stdout/stderr, native
    trajectory, the config they were launched with) into a conventional
    subdirectory. Making this a convention rather than part of the Sandbox
    protocol keeps the protocol a plain file API, and any future adapter opts
    in just by writing there.
    """
    import shutil

    from qeval.agents.base import ARTIFACTS_DIRNAME

    source = sandbox_root / ARTIFACTS_DIRNAME
    if not source.is_dir():
        return
    shutil.copytree(source, run_dir / f"harness_artifacts_{task_id}", dirs_exist_ok=True)


@agent_app.command("run")
def agent_run(
    harness: Path = typer.Option(..., "--harness", exists=True),
    benchmark: Path = typer.Option(
        ..., "--benchmark", exists=True, help="JSONL of AgentTask records"
    ),
    experiment: Path = typer.Option(..., "--experiment", exists=True),
    set_: list[str] = typer.Option([], "--set"),
    max_tasks: int | None = typer.Option(None, "--max-tasks"),
    subset_ids_file: Path | None = typer.Option(
        None,
        "--subset-ids-file",
        exists=True,
        help=(
            "Frozen JSON id-list (datasets/prepared/<benchmark>/subsets/*.json): run only "
            "these tasks, recorded as the run's `subset` condition. Applied before "
            "--max-tasks. This is how a 500-instance board runs as shards that pool "
            "back into one benchmark id, instead of as differently-named task files."
        ),
    ),
) -> None:
    """Run every task in `benchmark` through `harness`, sharing the base
    experiment's model/engine/telemetry settings. Reuses the same Run state
    machine and provenance capture as `qeval run`; per-task artifacts land in
    trajectories.jsonl and agent_results.jsonl rather than
    requests.jsonl/responses.jsonl, since a multi-turn agent task isn't a
    single request/response pair (see AGENTS.md on why `run validate` targets
    the single-shot benchmark contract, not this one)."""
    from qeval.agents.base import AgentTask, agent_benchmark_id
    from qeval.agents.config import build_harness_adapter, load_harness_config
    from qeval.agents.sandbox import FilesystemSandbox, seed_workspace
    from qeval.agents.trajectory import write_trajectory
    from qeval.agents.validation import (
        format_validator_log,
        run_task_validator,
        summarize_agent_results,
    )
    from qeval.schemas import BenchmarkSection, MetricRecord

    try:
        harness_config = load_harness_config(harness)
        adapter = build_harness_adapter(harness_config)
        resolved = config_mod.resolve_experiment_config(experiment, set_)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    tasks = [AgentTask.model_validate(r) for r in read_jsonl(benchmark)]
    if subset_ids_file is not None:
        wanted = _load_subset_ids(subset_ids_file)
        tasks = [task for task in tasks if task.id in wanted]
        # Fail loud, not small: a stale id-list that matches only some tasks
        # would silently shrink the cell, and a shrunken cell pools into the
        # board looking like every other shard.
        missing = sorted(wanted - {task.id for task in tasks})
        if missing:
            err_console.print(
                f"[red]{len(missing)} id(s) in {subset_ids_file} are not in {benchmark}: "
                f"{missing[:5]}{' ...' if len(missing) > 5 else ''}[/red]"
            )
            raise typer.Exit(code=1)
    if max_tasks is not None:
        tasks = tasks[:max_tasks]

    # The base experiment lends model/engine/generation settings, but its
    # benchmark section describes a benchmark this run does not evaluate.
    # Recording it verbatim gave agent runs a false condition identity — the
    # verification run claimed to be `smoke-exact-match`. The condition must
    # describe what actually ran: this task set, through this harness.
    resolved = resolved.model_copy(
        update={
            "benchmark": BenchmarkSection(
                id=agent_benchmark_id(benchmark),
                dataset_path=str(benchmark),
                max_samples=max_tasks,
                subset_ids_file=str(subset_ids_file) if subset_ids_file is not None else None,
            ),
            "harness": harness_config.harness_id,
            # The limits are part of the condition: a step_limit=3 probe and a
            # step_limit=100 ladder cell must never pool. Readable rather than
            # hashed so a run listing shows the limits at a glance.
            # A prompt variant is part of the condition too: the intervention
            # arm shares the control's budgets exactly, so without the suffix
            # it would carry the board profile and be selectable as a board
            # cell -- the same contamination shape this string was added for.
            "harness_profile": (
                f"calls{harness_config.budget.max_model_calls}"
                f"-wall{harness_config.budget.wall_time_seconds:g}s"
                f"-tools{harness_config.budget.max_tool_calls}"
                + (
                    f"-prompt{harness_config.prompt_variant.id}"
                    if harness_config.prompt_variant is not None
                    else ""
                )
            ),
        }
    )

    digest = config_mod.config_hash(resolved)
    run_id = make_run_id(f"{resolved.experiment.name}__{harness_config.harness_id}", digest)
    run_root = Path(os.environ.get("QEVAL_RUN_ROOT", resolved.output.root))
    run = Run(run_root, run_id, resolved.experiment.name)
    run.create_directory()
    console.print(f"[bold]run directory:[/bold] {run.dir}")

    any_failed = False
    engine = None
    # Wall-clock bounds for summary.json, mirroring `qeval run`: without them
    # `_gpu_hours` returns None and agent rungs cannot report cost the way the
    # code and BFCL boards do.
    started_at = utc_now_iso()
    try:
        run.transition(RunState.VALIDATING)
        config_mod.write_resolved_config(resolved, run.dir)
        atomic_write_json(run.dir / "git.json", provenance.collect_git_provenance())
        atomic_write_json(run.dir / "hardware.json", provenance.collect_hardware_provenance())
        atomic_write_json(run.dir / "environment.json", provenance.collect_software_provenance())

        manifest = models_mod.resolve_registered_model_manifest(resolved.model.manifest_id)
        model_result = models_mod.verify_or_raise(
            manifest, required_engine=resolved.engine.engine_kind
        )
        atomic_write_json(
            run.dir / "model.json",
            {"manifest": manifest.model_dump(), "verification": model_result.model_dump()},
        )

        validation = adapter.validate(tasks[0]) if tasks else None
        if validation is not None and not validation.ok:
            raise UnsupportedCapabilityError(f"harness validation failed: {validation.detail}")

        # Check every task's starting workspace before the engine is started. A
        # task pointing at a missing tree would otherwise run against an empty
        # sandbox and score zero — indistinguishable from a model that failed.
        missing_workspaces = [
            f"{task.id}: {task.workspace_dir}"
            for task in tasks
            if task.workspace_dir is not None and not Path(task.workspace_dir).is_dir()
        ]
        if missing_workspaces:
            raise ConfigError(
                "tasks reference workspace_dir paths that do not exist: "
                + "; ".join(missing_workspaces)
            )

        # Start (or at least health-check) the engine, exactly as `qeval run`
        # does. Until this existed, `agent run` transitioned through
        # STARTING_ENGINE without starting anything and without checking that
        # anything was listening: every model call against a dead endpoint came
        # back empty, and the harness recorded that as termination_reason
        # "repeated_invalid_calls" with passed=false. A dead engine was therefore
        # indistinguishable from a model that cannot use tools — across a
        # quantization ladder that reads as "every quantized model catastrophically
        # fails at agentic work", with no error surfaced anywhere.
        run.transition(RunState.STARTING_ENGINE)
        engine_section = resolved.engine
        if engine_section.launch_managed and engine_section.launch_args:
            from qeval.engines import render_launch_command

            engine_section = engine_section.model_copy(
                update={
                    "launch_args": render_launch_command(
                        engine_section.launch_args,
                        model_path=str(models_mod.resolve_model_path(resolved.model.local_path)),
                        context_length=resolved.generation.context_length,
                        concurrency=resolved.generation.concurrency,
                        endpoint=engine_section.endpoint,
                    )
                }
            )
        engine = build_engine_adapter(
            engine_section, run_dir=run.dir, concurrency=resolved.generation.concurrency
        )
        engine.start()
        health = engine.healthcheck()
        if not health.healthy:
            raise EngineError(
                f"engine failed health check at {engine_section.endpoint}: {health.detail}. "
                "An agent run against an unreachable engine produces empty model calls "
                "that look like task failures, so this fails closed instead."
            )
        atomic_write_json(run.dir / "engine.json", engine.inspect().model_dump())
        run.transition(RunState.READY)
        run.transition(RunState.RUNNING)

        for task in tasks:
            sandbox = FilesystemSandbox()
            try:
                if task.workspace_dir is not None:
                    seed_workspace(sandbox, Path(task.workspace_dir))
                result, trajectory = adapter.run(
                    task,
                    resolved.engine,
                    harness_config.budget,
                    sandbox,
                    generation=resolved.generation,
                )
                # Scoring happens here, inside the sandbox's lifetime: the
                # workspace the agent edited IS the artifact being scored, and
                # cleanup() below destroys it.
                outcome = run_task_validator(
                    task, Path(sandbox.root), termination_reason=result.termination_reason
                )
                # Persist the validator log whenever there is anything to
                # read, INCLUDING unscored outcomes: the first ladder60 board
                # left 8 evaluation failures with no persisted output, and the
                # cause (container-name collision) had to be inferred.
                if outcome.executed or outcome.detail or outcome.stdout or outcome.stderr:
                    (run.dir / f"validator_{task.id}.log").write_text(
                        format_validator_log(task.id, outcome)
                    )
                limitations = list(result.observability_limitations)
                if outcome.executed:
                    if outcome.detail and (outcome.timed_out or "anomaly" in outcome.detail):
                        limitations.append(outcome.detail)
                    result = result.model_copy(
                        update={
                            "passed": outcome.passed,
                            "validator_score": outcome.validator_score,
                            "validator_exit_code": outcome.exit_code,
                            "observability_limitations": limitations,
                        }
                    )
                elif outcome.detail:
                    # Unscored is a validator statement too — record why.
                    limitations.append(outcome.detail)
                    result = result.model_copy(update={"observability_limitations": limitations})
                _archive_harness_artifacts(Path(sandbox.root), run.dir, task.id)
            finally:
                sandbox.cleanup()
            trajectory_path = run.dir / f"trajectory_{task.id}.json"
            write_trajectory(trajectory_path, trajectory)
            result = result.model_copy(update={"trajectory_path": str(trajectory_path)})
            append_jsonl(run.dir / "agent_results.jsonl", result.model_dump())
            # Also emit the standard per-example metric row. agent_results.jsonl
            # stays the rich record, but the reporting pipeline — long-format
            # export, ladder.pool_metric, McNemar/Holm — reads metrics.jsonl,
            # and without this row an agent run produces a score and no table.
            # value None is "unscored", which pool_metric already skips.
            append_jsonl(
                run.dir / "metrics.jsonl",
                MetricRecord(
                    run_id=run.run_id,
                    request_id=task.id,
                    example_id=task.id,
                    metric="task_passed",
                    value=None if result.passed is None else float(result.passed),
                    unit="boolean",
                    evaluator="task_validator",
                    metadata={
                        "termination_reason": result.termination_reason,
                        "validator_exit_code": result.validator_exit_code,
                        # Multi-language task sets (SWE-bench-Live MultiLang,
                        # 10-18) carry the language on the task; copy it so a
                        # metrics row is sliceable by language without a join.
                        **(
                            {"language": task.metadata["language"]}
                            if "language" in task.metadata
                            else {}
                        ),
                    },
                ).model_dump(),
            )
            # `passed is None` means unscored, not failed. Using truthiness here
            # reported a task the agent had actually solved as a failure.
            if result.passed is False or result.termination_reason == "harness_error":
                any_failed = True

        run.transition(RunState.EVALUATING)
        agent_results = read_jsonl(run.dir / "agent_results.jsonl")
        run.transition(RunState.FINALIZING)
        atomic_write_json(
            run.dir / "summary.json",
            {
                "run_id": run.run_id,
                "status": RunState.COMPLETED.value,
                "harness_id": harness_config.harness_id,
                "started_at": started_at,
                "completed_at": utc_now_iso(),
                **summarize_agent_results(agent_results),
            },
        )
        run.transition(RunState.COMPLETED)
        console.print(f"[green]agent run completed:[/green] {run.dir}")
    except Exception as exc:
        failure_state = {
            RunState.VALIDATING: RunState.VALIDATION_FAILED,
            RunState.STARTING_ENGINE: RunState.ENGINE_START_FAILED,
            RunState.RUNNING: RunState.RUN_FAILED,
            RunState.EVALUATING: RunState.EVALUATION_FAILED,
        }.get(run.state, RunState.RUN_FAILED)
        run.log_event("error", {"message": str(exc), "type": type(exc).__name__})
        run.transition(failure_state)
        err_console.print(f"[red]agent run failed ({failure_state.value}):[/red] {exc}")
        raise typer.Exit(code=1) from exc
    finally:
        # A managed engine must not outlive the run — a leaked llama-server holds
        # the GPU and the next run's preflight refuses to start on it.
        if engine is not None:
            with contextlib.suppress(Exception):  # never let cleanup mask a real failure
                engine.stop()
            close = getattr(engine, "close", None)
            if callable(close):
                close()

    if any_failed:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# suite plan / run / resume
# --------------------------------------------------------------------------- #


def _engine_true_capabilities(engine_section: Any) -> list[str]:
    adapter = build_engine_adapter(engine_section)
    return [name for name, value in adapter.capabilities().model_dump().items() if value is True]


@suite_app.command("plan")
def suite_plan(
    suite: Path = typer.Option(..., "--suite", exists=True),
    experiment: Path = typer.Option(..., "--experiment", exists=True),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Produce an immutable execution plan. No inference happens here — this
    is the gate the spec requires before any expensive suite runs."""
    from qeval.suites.config import load_suite_config
    from qeval.suites.planner import plan_suite, plan_violations

    try:
        suite_config = load_suite_config(suite)
        resolved_experiment = config_mod.resolve_experiment_config(experiment)
        true_caps = _engine_true_capabilities(resolved_experiment.engine)
        plan = plan_suite(suite_config, resolved_experiment, true_caps, base_dir=Path.cwd())
    except (ConfigError, FileNotFoundError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    plan_yaml = yaml.safe_dump(plan.model_dump(), sort_keys=True, default_flow_style=False)
    if output:
        output.write_text(plan_yaml)
        console.print(f"wrote plan to {output}")
    else:
        console.print(plan_yaml)
    console.print(f"[bold]plan_hash:[/bold] {plan.plan_hash}")
    console.print(f"[bold]total_estimated_requests:[/bold] {plan.total_estimated_requests}")

    violations = plan_violations(plan)
    if violations:
        for v in violations:
            err_console.print(f"[red]{v}[/red]")
        raise typer.Exit(code=1)


def _build_per_benchmark_experiment(
    base_experiment: Any, definition: Any, subset_name: str, repetitions: int | None = None
) -> Any:
    from qeval.schemas import BenchmarkSection, GenerationSection

    subset = definition.subsets[subset_name]
    benchmark_section = BenchmarkSection(
        id=definition.id,
        dataset_path=definition.dataset_path,
        split="test",
        max_samples=subset.max_samples,
        subset_ids_file=subset.ids_file,
    )
    generation = base_experiment.generation
    if definition.generation_overrides:
        # Merge as plain data and re-validate, rather than model_copy(update=...)
        # which does NOT validate and would let a wrong type ride all the way to
        # the request body. An override that silently outranks the experiment
        # config has to be at least as well-checked as the config it outranks.
        merged = generation.model_dump()
        merged.update(definition.generation_overrides)
        generation = GenerationSection.model_validate(merged)
    # Each benchmark is scored by ITS OWN evaluator (from the definition), plus
    # latency — not the base experiment's fixed evaluator list. A suite is
    # heterogeneous (mmlu->multiple_choice, aime->math_answer, code->code_execution,
    # ...), so using the base list would leave non-matching benchmarks unscored.
    evaluators = list(dict.fromkeys([definition.evaluator, "latency"]))
    evaluation = base_experiment.evaluation.model_copy(update={"evaluators": evaluators})
    update: dict[str, Any] = {
        "benchmark": benchmark_section,
        "generation": generation,
        "evaluation": evaluation,
        "experiment": base_experiment.experiment.model_copy(
            update={"name": f"{base_experiment.experiment.name}__{definition.id}"}
        ),
    }
    if repetitions is not None:
        # The suite's repetition count has to reach the run that executes it.
        # It did not: the planner counted `execution.repetitions` into
        # estimated_requests while the runner dropped it, so a suite asking for
        # N repeats silently ran 1 and the plan's own estimate was N times the
        # truth.
        update["repetitions"] = base_experiment.repetitions.model_copy(
            update={"count": repetitions}
        )
    return base_experiment.model_copy(update=update)


@suite_app.command("run")
def suite_run_command(
    suite: Path = typer.Option(..., "--suite", exists=True),
    experiment: Path = typer.Option(..., "--experiment", exists=True),
    set_: list[str] = typer.Option([], "--set"),
    suite_manifest: Path | None = typer.Option(
        None, "--suite-manifest", help="Where to write the suite-level manifest for `suite resume`."
    ),
) -> None:
    """Run every benchmark in a suite, one full `qeval run` each, sharing the
    base experiment's model/engine/generation/telemetry settings."""
    from qeval.suites.config import load_suite_benchmarks, load_suite_config
    from qeval.suites.planner import plan_suite, plan_violations

    try:
        suite_config = load_suite_config(suite)
        base_experiment = config_mod.resolve_experiment_config(experiment, set_)
        true_caps = _engine_true_capabilities(base_experiment.engine)
        plan = plan_suite(suite_config, base_experiment, true_caps, base_dir=Path.cwd())
    except (ConfigError, FileNotFoundError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    violations = plan_violations(plan)
    if violations:
        for v in violations:
            err_console.print(f"[red]{v}[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[bold]suite plan:[/bold] {plan.total_estimated_requests} total requests across "
        f"{len(plan.planned_benchmarks)} benchmark(s)"
    )

    resolved_benchmarks = load_suite_benchmarks(suite_config, Path.cwd())
    manifest_entries: dict[str, dict[str, str]] = {}
    any_failed = False
    for definition, subset_name in resolved_benchmarks:
        per_benchmark = _build_per_benchmark_experiment(
            base_experiment, definition, subset_name, suite_config.execution.repetitions
        )
        try:
            run = execute_resolved_run(per_benchmark)
            manifest_entries[definition.id] = {"run_id": run.run_id, "state": run.state.value}
        except typer.Exit:
            any_failed = True
            manifest_entries[definition.id] = {"run_id": "", "state": "FAILED"}
            if suite_config.execution.stop_on_benchmark_failure:
                break

    if suite_manifest:
        atomic_write_json(
            suite_manifest,
            {
                "suite_id": suite_config.suite.id,
                "experiment_config": str(experiment),
                "suite_config": str(suite),
                "overrides": set_,
                "benchmarks": manifest_entries,
            },
        )
        console.print(f"wrote suite manifest to {suite_manifest}")

    if any_failed:
        raise typer.Exit(code=1)


@suite_app.command("resume")
def suite_resume_command(
    suite_manifest: Path = typer.Option(..., "--suite-manifest", exists=True),
) -> None:
    """Re-run only the benchmarks that didn't reach COMPLETED in a previous
    `suite run` (spec section 2.2: retries create new run directories, never
    overwrite the old ones)."""
    import orjson

    from qeval.suites.config import load_suite_benchmarks, load_suite_config

    manifest = orjson.loads(suite_manifest.read_bytes())
    suite_config = load_suite_config(Path(manifest["suite_config"]))
    base_experiment = config_mod.resolve_experiment_config(
        Path(manifest["experiment_config"]), manifest.get("overrides", [])
    )
    resolved_benchmarks = load_suite_benchmarks(suite_config, Path.cwd())

    incomplete = {
        bid: entry for bid, entry in manifest["benchmarks"].items() if entry["state"] != "COMPLETED"
    }
    if not incomplete:
        console.print(
            "[green]nothing to resume — every benchmark already reached COMPLETED[/green]"
        )
        return

    console.print(f"resuming {len(incomplete)} incomplete benchmark(s): {sorted(incomplete)}")
    any_failed = False
    for definition, subset_name in resolved_benchmarks:
        if definition.id not in incomplete:
            continue
        per_benchmark = _build_per_benchmark_experiment(
            base_experiment, definition, subset_name, suite_config.execution.repetitions
        )
        try:
            run = execute_resolved_run(
                per_benchmark, previous_run_id=incomplete[definition.id]["run_id"] or None
            )
            manifest["benchmarks"][definition.id] = {"run_id": run.run_id, "state": run.state.value}
        except typer.Exit:
            any_failed = True

    atomic_write_json(suite_manifest, manifest)
    if any_failed:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# summarize
# --------------------------------------------------------------------------- #


@app.command()
def summarize(run_dir: Path = typer.Option(..., "--run-dir", exists=True, file_okay=False)) -> None:
    """Print the summary.json for a completed run (regenerating from metrics.jsonl
    is intentionally not automatic here — per-example metrics.jsonl remains
    canonical; summary.json is only ever written by `qeval run`)."""
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        err_console.print(f"[red]no summary.json in {run_dir}[/red]")
        raise typer.Exit(code=1)
    import orjson

    console.print(orjson.loads(summary_path.read_bytes()))


# --------------------------------------------------------------------------- #
# sweep plan / run
# --------------------------------------------------------------------------- #


@sweep_app.command("plan")
def sweep_plan(
    config: Path = typer.Option(..., "--config", exists=True),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Expand a sweep config into its explicit list of conditions with
    condition_ids — the same "plan before you run" gate as `suite plan`
    (spec section 22: never a full automatic Cartesian product across every
    dimension in the universe, only within one named sweep's own dimensions)."""
    from qeval.suites.matrix import (
        CONDITION_DIMENSIONS,
        condition_id,
        expand_sweep,
        load_sweep_config,
    )

    try:
        sweep = load_sweep_config(config)
        conditions = expand_sweep(sweep)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    plan_rows: list[dict[str, Any]] = []
    for cond in conditions:
        known_dims = {k: v for k, v in cond.items() if k in CONDITION_DIMENSIONS}
        row: dict[str, Any] = {"condition": cond}
        if known_dims:
            row["condition_id"] = condition_id(known_dims)
        plan_rows.append(row)

    output_yaml = yaml.safe_dump(
        {"sweep_id": sweep.id, "conditions": plan_rows}, sort_keys=False, default_flow_style=False
    )
    if output:
        output.write_text(output_yaml)
        console.print(f"wrote sweep plan ({len(conditions)} conditions) to {output}")
    else:
        console.print(output_yaml)


def _run_sweep_plan(
    plan: Any,
    *,
    base_set: list[str],
    sweep_manifest: Path | None,
    stop_on_failure: bool,
    skip_unmatched_hardware: bool,
    max_conditions: int | None,
    only_incomplete: dict[str, dict[str, str]] | None = None,
) -> bool:
    """Execute a SweepRunPlan sequentially, one immutable run dir per condition.
    Returns True if anything failed. Rewrites the manifest after each condition."""
    manifest: dict[str, Any] = {
        "sweep_id": plan.sweep_id,
        "base_experiment": plan.base_experiment,
        "overrides": base_set,
        "plan_hash": plan.plan_hash,
        "conditions": dict(only_incomplete or {}),
    }
    any_failed = False
    count = 0
    for cell in plan.conditions:
        if max_conditions is not None and count >= max_conditions:
            break
        prior = (only_incomplete or {}).get(cell.condition_id)
        if prior and prior.get("state") == "COMPLETED":
            continue
        count += 1
        if not cell.host_ok:
            if skip_unmatched_hardware:
                manifest["conditions"][cell.condition_id] = {
                    "state": "SKIPPED_HARDWARE",
                    "benchmark_id": cell.benchmark_id or "",
                    "run_id": "",
                }
                console.print(f"[yellow]skip {cell.condition_id[:8]}: host mismatch[/yellow]")
                if sweep_manifest:
                    atomic_write_json(sweep_manifest, manifest)
                continue
            err_console.print(
                f"[red]condition {cell.condition_id[:8]} requires a different host; "
                "pass --skip-unmatched-hardware to skip it instead of failing.[/red]"
            )
            raise typer.Exit(code=1)
        overrides = [
            *base_set,
            *cell.overrides,
            f"experiment.name={plan.sweep_id}-{cell.condition_id[:8]}",
        ]
        try:
            resolved = config_mod.resolve_experiment_config(Path(plan.base_experiment), overrides)
            run = execute_resolved_run(
                resolved, previous_run_id=(prior or {}).get("run_id") or None
            )
            manifest["conditions"][cell.condition_id] = {
                "state": run.state.value,
                "benchmark_id": cell.benchmark_id or "",
                "run_id": run.run_id,
                "overrides": cell.overrides,
            }
        except (ConfigError, typer.Exit) as exc:
            any_failed = True
            manifest["conditions"][cell.condition_id] = {
                "state": "FAILED",
                "benchmark_id": cell.benchmark_id or "",
                "run_id": "",
                "overrides": cell.overrides,
            }
            err_console.print(f"[red]condition {cell.condition_id[:8]} failed: {exc}[/red]")
            if sweep_manifest:
                atomic_write_json(sweep_manifest, manifest)
            if stop_on_failure:
                break
            continue
        if sweep_manifest:
            atomic_write_json(sweep_manifest, manifest)
    return any_failed


@sweep_app.command("run")
def sweep_run_command(
    config: Path = typer.Option(..., "--config", exists=True),
    experiment: Path | None = typer.Option(None, "--experiment"),
    set_: list[str] = typer.Option([], "--set"),
    sweep_manifest: Path | None = typer.Option(None, "--sweep-manifest"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    output: Path | None = typer.Option(None, "--output", help="With --dry-run: write the plan."),
    stop_on_failure: bool = typer.Option(False, "--stop-on-failure"),
    skip_unmatched_hardware: bool = typer.Option(False, "--skip-unmatched-hardware"),
    max_conditions: int | None = typer.Option(None, "--max-conditions"),
) -> None:
    """Run every condition of a bindings-bearing sweep, one immutable run dir
    each, via the same machinery as `qeval run`. Requires a schema_version-2
    sweep whose dimension_bindings translate each dimension to explicit
    experiment overrides (see `qeval sweep plan` for the expanded conditions)."""
    from qeval.suites.matrix import load_sweep_config
    from qeval.suites.orchestrator import build_sweep_run_plan

    try:
        sweep = load_sweep_config(config)
        if experiment is not None:
            sweep = sweep.model_copy(update={"base_experiment": str(experiment)})
        plan = build_sweep_run_plan(sweep, base_dir=Path.cwd())
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if dry_run:
        # Resolve every cell so binding typos / cross-field violations surface
        # before any run happens; touch no engine.
        for cell in plan.conditions:
            overrides = [
                *set_,
                *cell.overrides,
                f"experiment.name={plan.sweep_id}-{cell.condition_id[:8]}",
            ]
            try:
                config_mod.resolve_experiment_config(Path(plan.base_experiment), overrides)
            except ConfigError as exc:
                err_console.print(
                    f"[red]condition {cell.condition_id[:8]} does not resolve: {exc}[/red]"
                )
                raise typer.Exit(code=1) from exc
        payload = plan.model_dump()
        if output:
            output.write_text(yaml.safe_dump(payload, sort_keys=False))
            console.print(f"wrote sweep plan ({len(plan.conditions)} conditions) to {output}")
        else:
            for cell in plan.conditions:
                console.print(
                    f"{cell.condition_id[:8]}  benchmark={cell.benchmark_id or '(base)'}  "
                    f"overrides={cell.overrides}"
                )
        return

    any_failed = _run_sweep_plan(
        plan,
        base_set=set_,
        sweep_manifest=sweep_manifest,
        stop_on_failure=stop_on_failure,
        skip_unmatched_hardware=skip_unmatched_hardware,
        max_conditions=max_conditions,
    )
    if any_failed:
        raise typer.Exit(code=1)


@sweep_app.command("resume")
def sweep_resume_command(
    sweep_manifest: Path = typer.Option(..., "--sweep-manifest", exists=True),
    config: Path = typer.Option(..., "--config", exists=True),
    skip_unmatched_hardware: bool = typer.Option(False, "--skip-unmatched-hardware"),
) -> None:
    """Re-run only the conditions that didn't reach COMPLETED. Fails closed if
    the sweep changed since the manifest was written (plan_hash mismatch)."""
    import orjson

    from qeval.suites.matrix import load_sweep_config
    from qeval.suites.orchestrator import build_sweep_run_plan

    manifest = orjson.loads(sweep_manifest.read_bytes())
    try:
        sweep = load_sweep_config(config)
        plan = build_sweep_run_plan(sweep, base_dir=Path.cwd())
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if manifest.get("plan_hash") != plan.plan_hash:
        err_console.print(
            "[red]plan_hash mismatch: the sweep config changed since this manifest was written; "
            "refusing to resume against a different plan.[/red]"
        )
        raise typer.Exit(code=1)

    any_failed = _run_sweep_plan(
        plan,
        base_set=manifest.get("overrides", []),
        sweep_manifest=sweep_manifest,
        stop_on_failure=False,
        skip_unmatched_hardware=skip_unmatched_hardware,
        max_conditions=None,
        only_incomplete=manifest.get("conditions", {}),
    )
    if any_failed:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- #
# performance run
# --------------------------------------------------------------------------- #


@app.command("performance")
def performance_run(
    experiment: Path = typer.Option(..., "--experiment", exists=True),
    prompt_length_words: int = typer.Option(400, "--prompt-length-words"),
    output_length_tokens: int = typer.Option(128, "--output-length-tokens"),
    concurrency_levels: str = typer.Option("1,2,4", "--concurrency-levels", help="comma-separated"),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Run a latency benchmark plus a concurrency sweep against the
    experiment's engine (spec section 15). Known limitation: concurrency
    measures the engine's own batching, not true client-side parallelism —
    see src/qeval/performance/concurrency.py."""
    from qeval.performance.concurrency import run_concurrency_sweep
    from qeval.performance.latency import run_latency_benchmark
    from qeval.performance.workload import WorkloadSpec

    try:
        resolved = config_mod.resolve_experiment_config(experiment)
        engine = build_engine_adapter(resolved.engine)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    spec = WorkloadSpec(
        prompt_length_words=prompt_length_words, output_length_tokens=output_length_tokens
    )
    latency_report = run_latency_benchmark(engine, spec)
    levels = [int(x) for x in concurrency_levels.split(",")]
    concurrency_report = run_concurrency_sweep(engine, spec, levels)

    atomic_write_json(
        output,
        {
            "experiment_name": resolved.experiment.name,
            "engine_id": resolved.engine.manifest_id,
            "latency": latency_report.model_dump(),
            "concurrency": concurrency_report.model_dump(),
        },
    )
    console.print(f"wrote performance report to {output}")
    console.print(latency_report.model_dump())
    console.print(concurrency_report.model_dump())


# --------------------------------------------------------------------------- #
# judge run / calibrate
# --------------------------------------------------------------------------- #


def _load_judge_section(config_path: Path) -> Any:
    from qeval.schemas import JudgeSection

    doc = config_mod.load_yaml(config_path)
    try:
        return JudgeSection.model_validate(doc)
    except Exception as exc:  # noqa: BLE001 - surfaced as ConfigError below
        raise ConfigError(f"invalid judge config {config_path}: {exc}") from exc


@judge_app.command("run")
def judge_run(
    judge: Path = typer.Option(..., "--judge", exists=True),
    input_path: Path = typer.Option(
        ..., "--input", exists=True, help="JSONL of JudgeRequest records"
    ),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Run every JudgeRequest in `input` through the configured provider and
    write JudgeResponse records to `output`. Never a dependency of ordinary
    runs (spec section 17) — invoked explicitly."""
    from qeval.judges.openai_compatible import MissingJudgeAPIKeyError, OpenAICompatibleJudge
    from qeval.judges.schemas import JudgeRequest

    try:
        judge_section = _load_judge_section(judge)
        provider = OpenAICompatibleJudge(
            base_url=judge_section.base_url, api_key_env_var=judge_section.api_key_env_var
        )
    except (ConfigError, MissingJudgeAPIKeyError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    requests = [JudgeRequest.model_validate(r) for r in read_jsonl(input_path)]
    responses = provider.judge(requests)
    for response in responses:
        append_jsonl(output, response.model_dump())
    provider.close()
    ok = sum(1 for r in responses if r.parsing_status == "ok")
    console.print(f"judged {len(responses)} request(s): {ok} parsed ok, {len(responses) - ok} not")
    if ok < len(responses):
        raise typer.Exit(code=1)


@judge_app.command("calibrate")
def judge_calibrate(
    labels: Path = typer.Option(
        ..., "--labels", exists=True, help="JSONL of CalibrationLabel records (predicted vs actual)"
    ),
) -> None:
    """Compute a calibration report from judge predictions against known
    labels (spec section 14.2 — ProcessBench is the intended label source,
    but this command doesn't care where the labels came from). A judge must
    be calibrated before manifests/judge_models.yaml marks it 'production'."""
    from qeval.judges.calibration import CalibrationLabel, calibrate

    label_records = [CalibrationLabel.model_validate(r) for r in read_jsonl(labels)]
    if not label_records:
        err_console.print("[red]no labels found[/red]")
        raise typer.Exit(code=1)
    report = calibrate(label_records)
    console.print(
        {
            "n": report.n,
            "trace_validity_accuracy": report.trace_validity_accuracy,
            "false_positive_rate": report.false_positive_rate,
            "false_negative_rate": report.false_negative_rate,
            "exact_step_accuracy": report.exact_step_accuracy,
            "within_one_step_accuracy": report.within_one_step_accuracy,
        }
    )


# --------------------------------------------------------------------------- #
# export long-format / paired / trajectories
# --------------------------------------------------------------------------- #


def _resolve_run_dirs(pattern: str) -> list[Path]:
    matches = sorted(Path.cwd().glob(pattern))
    run_dirs = [p for p in matches if p.is_dir() and (p / "run_manifest.json").exists()]
    if not run_dirs:
        raise ConfigError(f"no run directories matched pattern '{pattern}'")
    return run_dirs


@export_app.command("long-format")
def export_long_format(
    runs: str = typer.Option(..., "--runs", help="glob pattern, e.g. 'runs/*'"),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Per-example normalized long-format table (spec sections 3.4, 25).
    Writes Parquet if --output ends in .parquet, else JSONL."""
    from qeval.exports.long_format import build_long_format_rows, write_long_format

    try:
        run_dirs = _resolve_run_dirs(runs)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    rows = build_long_format_rows(run_dirs)
    write_long_format(rows, output)
    console.print(f"wrote {len(rows)} row(s) from {len(run_dirs)} run(s) to {output}")


@export_app.command("paired")
def export_paired(
    runs: str = typer.Option(..., "--runs", help="glob pattern, e.g. 'runs/*'"),
    reference_condition_value: str = typer.Option(..., "--reference-condition-value"),
    comparison_dimension: str = typer.Option(..., "--comparison-dimension"),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Pairs a reference condition against every other value of one
    comparison dimension, matched by pairing_id (spec section 24)."""
    from qeval.exports.long_format import build_long_format_rows
    from qeval.exports.paired import build_paired_table

    try:
        run_dirs = _resolve_run_dirs(runs)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    rows = build_long_format_rows(run_dirs)
    paired_rows = build_paired_table(rows, reference_condition_value, comparison_dimension)
    import orjson

    output.write_bytes(orjson.dumps(paired_rows, option=orjson.OPT_INDENT_2))
    console.print(f"wrote {len(paired_rows)} paired row(s) to {output}")


@export_app.command("trajectories")
def export_trajectories(
    runs: str = typer.Option(..., "--runs", help="glob pattern, e.g. 'runs/*'"),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Gathers agent trajectories across a set of run directories into one
    JSONL (spec sections 3.4, 25)."""
    from qeval.exports.trajectories import gather_trajectories, write_trajectories_jsonl

    try:
        run_dirs = _resolve_run_dirs(runs)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    records = gather_trajectories(run_dirs)
    write_trajectories_jsonl(records, output)
    console.print(f"wrote {len(records)} trajectory record(s) to {output}")


# --------------------------------------------------------------------------- #
# benchmark prepare / verify / smoke
# --------------------------------------------------------------------------- #


@benchmark_app.command("prepare")
def benchmark_prepare(
    config: Path = typer.Option(..., "--config", exists=True),
    max_samples: int | None = typer.Option(
        None, "--max-samples", help="Convert at most this many examples (for a quick check)."
    ),
) -> None:
    """Populate a benchmark's canonical dataset (spec section 2/5: never
    triggered by an ordinary evaluation command — this is the explicit,
    network-gated call). If a converter is registered for this benchmark, it
    downloads the upstream dataset and writes datasets/prepared/<id>/. Otherwise,
    if the benchmark has an external source, its repository is cloned/verified.
    Repository-owned benchmarks have nothing to prepare."""
    import os

    from qeval.external.base import (
        ExternalToolUnavailable,
        load_external_source_manifest,
        prepare_external_repository,
    )
    from qeval.external.converters import get_converter, has_converter, run_conversion
    from qeval.external.converters.base import ConverterUnavailable
    from qeval.suites.config import load_benchmark_definition

    try:
        definition = load_benchmark_definition(config)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    if has_converter(definition.id):
        spec = get_converter(definition.id)
        out_dir = Path(definition.dataset_path).parent
        token = os.environ.get("HF_TOKEN")
        # external_source.revision pins the repository named in
        # manifests/benchmark_sources.yaml — which for most benchmarks is the
        # TOOL that defines them (lm-evaluation-harness, evalplus, ...), not the
        # Hugging Face dataset repo the rows are downloaded from. Those are
        # different namespaces: evalplus commit 26d6d00b is not a revision of
        # evalplus/humanevalplus, and passing it to load_dataset 404s.
        #
        # So the tool pin is only forwarded when the converter reads that same
        # repository directly (local_loader, i.e. a git checkout). For a Hub
        # dataset the pin has to come from `external_source.data_revision`,
        # which is a real dataset sha.
        #
        # data_revision is None for every benchmark prepared so far, and those
        # took whatever "latest" the Hub served — recorded honestly as
        # hf_revision=null rather than papered over with a pin that refers to
        # something else. It is deliberately NOT being backfilled: re-preparing
        # rewrites examples.jsonl and changes its sha256, which would invalidate
        # comparability with the runs already on disk. New benchmarks should set
        # it from the start.
        source_revision = (
            definition.external_source.revision
            if definition.external_source is not None
            else definition.revision
        )
        data_revision = (
            definition.external_source.data_revision
            if definition.external_source is not None
            else None
        )
        pins_the_data = spec.local_loader is not None
        revision = source_revision if pins_the_data else data_revision
        if revision is None:
            console.print(
                f"[yellow]note: {definition.id} is prepared from the Hub with no revision "
                f"pin (config revision {source_revision} pins the defining tool, not the "
                f"dataset; external_source.data_revision is unset). Contents may differ "
                f"from a previous prepare.[/yellow]"
            )
        console.print(
            f"converting {definition.id} from {spec.hf_repo} "
            f"(config={spec.hf_config}, split={spec.hf_split}, rev={revision}) -> {out_dir}"
        )
        if spec.gated and not token:
            console.print(
                "[yellow]note: this dataset is gated; HF_TOKEN is not set, so this will likely "
                "fail. Accept its terms on the Hub and export HF_TOKEN.[/yellow]"
            )
        try:
            report = run_conversion(
                spec, out_dir, revision=revision, token=token, max_samples=max_samples
            )
        except ConverterUnavailable as exc:
            err_console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc
        console.print(
            f"[green]prepared {report.row_count} example(s) at {report.examples_path} "
            f"(skipped {report.skipped_count}); "
            f"provenance in {out_dir}/prepare_manifest.json[/green]"
        )
        return

    if definition.external_source is None:
        console.print(f"'{definition.id}' is repository-owned — nothing to prepare.")
        return
    try:
        manifest = load_external_source_manifest(
            Path("manifests/benchmark_sources.yaml"), definition.external_source.manifest_id
        )
        local_path = prepare_external_repository(manifest)
    except (ConfigError, ExternalToolUnavailable) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"prepared external source at {local_path}")
    console.print(
        "[yellow]note: cloning the source repository is not the same as having a converted, "
        f"canonical dataset at {definition.dataset_path} — no converter is registered for this "
        "benchmark yet.[/yellow]"
    )


@benchmark_app.command("verify")
def benchmark_verify(config: Path = typer.Option(..., "--config", exists=True)) -> None:
    """Verify a benchmark definition's dataset exists and every example
    parses under the canonical Example schema."""
    from qeval.suites.config import load_benchmark_definition

    try:
        definition = load_benchmark_definition(config)
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    dataset_path = Path(definition.dataset_path)
    if not dataset_path.exists():
        err_console.print(
            f"[red]dataset not found: {dataset_path} (run `qeval benchmark prepare` first if "
            "this benchmark has an external source)[/red]"
        )
        raise typer.Exit(code=1)

    from qeval.schemas import Example

    errors = []
    count = 0
    for i, record in enumerate(read_jsonl(dataset_path)):
        count += 1
        try:
            Example.model_validate(record)
        except Exception as exc:  # noqa: BLE001 - reported, not re-raised, so all rows get checked
            errors.append(f"row {i}: {exc}")
    if errors:
        for e in errors[:20]:
            err_console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]verified {count} example(s) in {dataset_path}[/green]")


@benchmark_app.command("smoke")
def benchmark_smoke(
    config: Path = typer.Option(..., "--config", exists=True),
    max_samples: int = typer.Option(2, "--max-samples"),
) -> None:
    """Load a few examples and render their first request, without calling
    any engine — a quick check that a benchmark's dataset and rendering work
    before running it for real (spec section 27.1)."""
    from qeval.benchmarks.registry import get_benchmark
    from qeval.schemas import BenchmarkSection, GenerationSection
    from qeval.suites.config import load_benchmark_definition

    try:
        definition = load_benchmark_definition(config)
        benchmark = get_benchmark(definition.id)
    except (ConfigError, KeyError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    section = BenchmarkSection(
        id=definition.id, dataset_path=definition.dataset_path, max_samples=max_samples
    )
    generation = GenerationSection(seed=0, max_output_tokens=64, context_length=4096)
    examples = list(benchmark.load_examples(section))
    if not examples:
        err_console.print("[red]no examples loaded[/red]")
        raise typer.Exit(code=1)
    for example in examples:
        rendered = benchmark.build_request(example, generation)
        console.print(f"[bold]{example.id}[/bold]: {rendered.model_dump()}")
    console.print(f"[green]smoke-loaded {len(examples)} example(s) from {definition.id}[/green]")


# --------------------------------------------------------------------------- #
# divergence teacher-forced / free-running
# --------------------------------------------------------------------------- #


@divergence_app.command("free-running")
def divergence_free_running(
    text_a: str = typer.Option(..., "--text-a"),
    text_b: str = typer.Option(..., "--text-b"),
) -> None:
    """Free-running divergence between two responses to the same prompt
    (spec section 13.2) — token/char prefix agreement, first-sentence
    divergence, final-answer agreement. A first-token mismatch is reported,
    never treated as an error on its own."""
    from qeval.divergence.free_running import (
        final_answer_agreement,
        first_sentence_divergence,
        first_token_mismatch,
        longest_common_prefix_chars,
        longest_common_prefix_tokens,
    )

    token_div = longest_common_prefix_tokens(text_a, text_b)
    char_div = longest_common_prefix_chars(text_a, text_b)
    console.print(
        {
            "first_token_mismatch": first_token_mismatch(text_a, text_b),
            "token_prefix_match_ratio": token_div.match_ratio,
            "first_divergent_token_index": token_div.first_divergent_index,
            "char_prefix_match_ratio": char_div.match_ratio,
            "first_sentence_divergence_index": first_sentence_divergence(text_a, text_b),
            "final_answer_agreement": final_answer_agreement(text_a, text_b),
        }
    )


_FIDELITY_WARNING = (
    "[yellow]logprob scoring is implemented and mock-tested but has NOT been validated on real "
    "llama.cpp/vLLM hardware (validated_on_hardware=false); treat results as unvalidated.[/yellow]"
)


def _hashlib_sha256(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_logit_provider(engine_config: Path, top_k: int) -> tuple[Any, dict[str, Any]]:
    """Build a LogitProvider from an engine config (vllm|llama_cpp only),
    health/capability-checked, with the unvalidated-on-hardware warning printed.
    Returns (provider, engine_inspection_dict)."""
    from qeval.engines.openai_http import OpenAIHTTPTransport
    from qeval.fidelity.providers import LlamaCppLogitProvider, VLLMLogitProvider

    section = _load_engine_section_from_config(engine_config)
    adapter = build_engine_adapter(section)
    caps = adapter.capabilities()
    if not caps.log_probabilities:
        err_console.print(
            f"[red]engine '{section.engine_kind}' does not declare log_probabilities support; "
            "cannot score logprobs.[/red]"
        )
        raise typer.Exit(code=1)
    if not adapter.healthcheck().healthy:
        err_console.print(f"[red]engine at {section.endpoint} is not healthy.[/red]")
        raise typer.Exit(code=1)
    console.print(_FIDELITY_WARNING)
    inspection = adapter.inspect().model_dump()

    if section.engine_kind == "vllm":
        transport = OpenAIHTTPTransport(
            base_url=section.endpoint, timeout_seconds=section.request_timeout_seconds
        )
        return VLLMLogitProvider(transport, api_model=section.api_model, top_k=top_k), inspection
    if section.engine_kind == "llama_cpp":
        # llama.cpp native endpoints (/completion, /tokenize) live at the root,
        # not under /v1.
        transport = OpenAIHTTPTransport(
            base_url=section.endpoint, timeout_seconds=section.request_timeout_seconds
        )
        return LlamaCppLogitProvider(transport, top_k=top_k), inspection
    err_console.print(
        f"[red]logprob scoring supports engine_kind vllm|llama_cpp, "
        f"not '{section.engine_kind}'.[/red]"
    )
    raise typer.Exit(code=1)


@teacher_forced_app.command("trace")
def teacher_forced_trace(
    engine_config: Path = typer.Option(..., "--engine-config", exists=True),
    text_file: Path = typer.Option(..., "--text-file", exists=True),
    output: Path = typer.Option(..., "--output"),
    positions: str = typer.Option("", "--positions", help="Comma-separated token positions."),
    top_k: int = typer.Option(8, "--top-k"),
) -> None:
    """Score a text's tokens against a serving engine and write a TraceArtifact
    (per-position top-k logprobs). Requires an explicit engine config; nothing
    is defaulted."""
    from qeval.divergence.teacher_forced import TraceArtifact

    text = text_file.read_text(encoding="utf-8")
    provider, inspection = _build_logit_provider(engine_config, top_k)
    try:
        token_ids = provider.tokenize(text)
        if positions.strip():
            pos = [int(p) for p in positions.split(",") if p.strip()]
        else:
            pos = list(range(1, len(token_ids)))
        bad = [p for p in pos if not (0 <= p < len(token_ids))]
        if bad:
            err_console.print(
                f"[red]positions out of range {bad}; text tokenizes to {len(token_ids)} tokens "
                f"(max valid position {len(token_ids) - 1}).[/red]"
            )
            raise typer.Exit(code=1)
        trace = provider.score_tokens(token_ids, pos)
    except QEvalError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    artifact = TraceArtifact(
        created_at=utc_now_iso(),
        engine=inspection,
        text_sha256=_hashlib_sha256(text),
        top_k=top_k,
        trace=trace,
    )
    output.write_text(yaml.safe_dump(artifact.model_dump(), sort_keys=False))
    console.print(f"[green]wrote trace to {output} ({len(trace.positions)} positions)[/green]")


@teacher_forced_app.command("compare")
def teacher_forced_compare(
    candidate: Path = typer.Option(..., "--candidate", exists=True),
    reference: Path = typer.Option(..., "--reference", exists=True),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Compare a candidate trace artifact against a reference (BF16) one:
    top-1 agreement, top-k overlap, and top-k-truncated KL per position."""
    from qeval.divergence.teacher_forced import LogitTrace, TraceArtifact, compare_traces

    def _load(path: Path) -> LogitTrace:
        doc = config_mod.load_yaml(path)
        return TraceArtifact.model_validate(doc).trace

    try:
        comparison = compare_traces(_load(candidate), _load(reference))
    except (ConfigError, QEvalError) as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    payload = comparison.model_dump()
    if output:
        output.write_text(yaml.safe_dump(payload, sort_keys=False))
        console.print(f"[green]wrote comparison to {output}[/green]")
    else:
        console.print(payload)


@fidelity_app.command("perplexity")
def fidelity_perplexity(
    engine_config: Path = typer.Option(..., "--engine-config", exists=True),
    corpus: Path = typer.Option(..., "--corpus", exists=True),
    output: Path = typer.Option(..., "--output"),
    slice_name: str = typer.Option("", "--slice"),
    top_k: int = typer.Option(8, "--top-k"),
    max_examples: int | None = typer.Option(None, "--max-examples"),
    min_coverage: float = typer.Option(1.0, "--min-coverage"),
) -> None:
    """Teacher-forced perplexity over a corpus slice (JSONL of {id, text}).
    Fails closed if any example's scored-token coverage is below --min-coverage."""
    from qeval.fidelity.perplexity import PerplexityExample, compute_slice_perplexity

    rows = list(read_jsonl(corpus))
    if max_examples is not None:
        rows = rows[:max_examples]
    examples = [PerplexityExample(id=r["id"], text=r["text"]) for r in rows]
    if not examples:
        err_console.print("[red]no examples in corpus[/red]")
        raise typer.Exit(code=1)

    provider, inspection = _build_logit_provider(engine_config, top_k)
    try:
        report = compute_slice_perplexity(
            provider,
            examples,
            slice_id=slice_name or corpus.stem,
            corpus_path=str(corpus),
            corpus_sha256=_hashlib_sha256(corpus.read_text(encoding="utf-8")),
            engine=inspection,
            top_k=top_k,
        )
    except QEvalError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    output.write_text(yaml.safe_dump(report.model_dump(), sort_keys=False))
    low = [e for e in report.examples if e.coverage < min_coverage]
    console.print(
        f"aggregate perplexity: {report.aggregate_perplexity} "
        f"over {len(report.examples)} example(s)"
    )
    console.print(f"[green]wrote perplexity report to {output}[/green]")
    if low:
        err_console.print(
            f"[red]{len(low)} example(s) below --min-coverage={min_coverage} "
            f"(e.g. {low[0].example_id} at {low[0].coverage:.2f}).[/red]"
        )
        raise typer.Exit(code=1)


@analyze_app.command("compare")
def analyze_compare(
    input_path: Path = typer.Option(..., "--input", exists=True, help="long-format JSONL."),
    metric: str = typer.Option(..., "--metric"),
    dimension: str = typer.Option(..., "--dimension", help="e.g. weight_quant, engine, kv_format"),
    reference: str = typer.Option(
        ..., "--reference", help="the dimension value to compare against"
    ),
    output: Path | None = typer.Option(None, "--output"),
    seed: int = typer.Option(0, "--seed"),
    n_resamples: int = typer.Option(2000, "--n-resamples"),
    alpha: float = typer.Option(0.05, "--alpha"),
) -> None:
    """Paired comparison of a metric across one dimension: mean delta + bootstrap
    CI + effect size, plus McNemar (Holm-corrected) for binary metrics."""
    from qeval.analysis.compare import compare_metric

    rows = list(read_jsonl(input_path))
    try:
        report = compare_metric(
            rows,
            metric=metric,
            dimension=dimension,
            reference_value=reference,
            seed=seed,
            n_resamples=n_resamples,
            alpha=alpha,
        )
    except ConfigError as exc:
        err_console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if not report.comparisons:
        err_console.print(
            f"[red]no paired data for metric '{metric}' dimension '{dimension}' "
            f"vs reference '{reference}'[/red]"
        )
        raise typer.Exit(code=1)
    payload = report.model_dump()
    if output:
        output.write_text(yaml.safe_dump(payload, sort_keys=False))
        console.print(f"[green]wrote comparison to {output}[/green]")
    else:
        console.print(payload)


@analyze_app.command("variance")
def analyze_variance(
    input_path: Path = typer.Option(..., "--input", exists=True, help="long-format JSONL."),
    metric: str = typer.Option(..., "--metric"),
    output: Path | None = typer.Option(None, "--output"),
) -> None:
    """Seed-level variance of a metric: per-seed means and their variance."""
    from collections import defaultdict

    from qeval.analysis.variance import seed_variance

    rows = list(read_jsonl(input_path))
    by_seed: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        if r.get("metric") != metric or r.get("value") is None:
            continue
        by_seed[str(r.get("sampling_seed"))].append(float(r["value"]))
    if not by_seed:
        err_console.print(f"[red]no values for metric '{metric}'[/red]")
        raise typer.Exit(code=1)
    report = seed_variance(by_seed)
    payload = report.model_dump()
    if output:
        output.write_text(yaml.safe_dump(payload, sort_keys=False))
        console.print(f"[green]wrote variance report to {output}[/green]")
    else:
        console.print(payload)


if __name__ == "__main__":
    app()
