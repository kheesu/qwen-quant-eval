"""Run lifecycle: run IDs, run directories, and the state machine.

See spec sections 12 and 13. A run directory is immutable once created — retrying
an experiment always creates a new run directory (section 2.2).
"""

from __future__ import annotations

import signal
import types
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from qeval.errors import RunDirectoryExistsError
from qeval.io import append_jsonl, atomic_write_json, read_jsonl

RUN_DIR_FILES = (
    "status.json",
    "resolved_config.yaml",
    "config_hash.txt",
    "run_manifest.json",
    "environment.json",
    "hardware.json",
    "git.json",
    "model.json",
    "engine.json",
    "dataset.json",
    "requests.jsonl",
    "responses.jsonl",
    "metrics.jsonl",
    "events.jsonl",
    "telemetry.jsonl",
    "stdout.log",
    "stderr.log",
    "summary.json",
)


class RunState(StrEnum):
    CREATED = "CREATED"
    VALIDATING = "VALIDATING"
    STARTING_ENGINE = "STARTING_ENGINE"
    READY = "READY"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    FINALIZING = "FINALIZING"
    COMPLETED = "COMPLETED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    ENGINE_START_FAILED = "ENGINE_START_FAILED"
    RUN_FAILED = "RUN_FAILED"
    EVALUATION_FAILED = "EVALUATION_FAILED"
    INTERRUPTED = "INTERRUPTED"


TERMINAL_STATES = {
    RunState.COMPLETED,
    RunState.VALIDATION_FAILED,
    RunState.ENGINE_START_FAILED,
    RunState.RUN_FAILED,
    RunState.EVALUATION_FAILED,
    RunState.INTERRUPTED,
}

_ALLOWED_TRANSITIONS: dict[RunState, set[RunState]] = {
    RunState.CREATED: {RunState.VALIDATING, RunState.INTERRUPTED},
    RunState.VALIDATING: {
        RunState.STARTING_ENGINE,
        RunState.VALIDATION_FAILED,
        RunState.INTERRUPTED,
    },
    RunState.STARTING_ENGINE: {RunState.READY, RunState.ENGINE_START_FAILED, RunState.INTERRUPTED},
    RunState.READY: {RunState.RUNNING, RunState.RUN_FAILED, RunState.INTERRUPTED},
    RunState.RUNNING: {RunState.EVALUATING, RunState.RUN_FAILED, RunState.INTERRUPTED},
    RunState.EVALUATING: {RunState.FINALIZING, RunState.EVALUATION_FAILED, RunState.INTERRUPTED},
    RunState.FINALIZING: {RunState.COMPLETED, RunState.RUN_FAILED, RunState.INTERRUPTED},
}


def validate_run_directory(run_dir: Path) -> list[str]:
    """Required files present, request/response/metric referential integrity.
    Shared by `qeval run validate` and `qeval run archive` (spec section 32:
    archive must verify integrity before compressing anything)."""
    problems = []
    for filename in RUN_DIR_FILES:
        if not (run_dir / filename).exists():
            problems.append(f"missing file: {filename}")

    requests = {r["request_id"]: r for r in read_jsonl(run_dir / "requests.jsonl")}
    responses = read_jsonl(run_dir / "responses.jsonl")
    seen_response_ids: set[str] = set()
    for response in responses:
        rid = response["request_id"]
        if rid in seen_response_ids:
            problems.append(f"duplicate response for request_id: {rid}")
        seen_response_ids.add(rid)
        if rid not in requests:
            problems.append(f"response references unknown request_id: {rid}")

    metrics = read_jsonl(run_dir / "metrics.jsonl")
    for metric in metrics:
        if metric["request_id"] not in requests:
            problems.append(f"metric references unknown request_id: {metric['request_id']}")
    return problems


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def utc_now_compact() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def make_run_id(experiment_name: str, config_hash: str) -> str:
    return f"{utc_now_compact()}__{experiment_name}__{config_hash[:8]}"


class RunInterrupted(Exception):
    """Raised inside the run loop when a signal handler observes SIGINT/SIGTERM."""


class Run:
    """Owns one run directory and its state machine. Never overwrites an
    existing run directory (section 2.2, 2.7)."""

    def __init__(self, root: Path, run_id: str, experiment_name: str) -> None:
        self.run_id = run_id
        self.run_uuid = str(uuid.uuid4())
        self.experiment_name = experiment_name
        self.dir = root / run_id
        self.state = RunState.CREATED
        self._interrupted = False
        self._prev_handlers: dict[int, Any] = {}

    def create_directory(self, previous_run_id: str | None = None) -> None:
        if self.dir.exists() and any(self.dir.iterdir()):
            raise RunDirectoryExistsError(
                f"run directory already contains files: {self.dir} "
                "(section 2.7: fail closed rather than overwrite raw data)"
            )
        self.dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            self.dir / "run_manifest.json",
            {
                "run_id": self.run_id,
                "run_uuid": self.run_uuid,
                "experiment_name": self.experiment_name,
                "created_at": utc_now_iso(),
                "previous_run_id": previous_run_id,
            },
        )
        self._write_status()
        self.log_event("run_created", {"run_id": self.run_id, "run_uuid": self.run_uuid})

    def _write_status(self) -> None:
        atomic_write_json(
            self.dir / "status.json",
            {"run_id": self.run_id, "state": self.state.value, "updated_at": utc_now_iso()},
        )

    def log_event(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        append_jsonl(
            self.dir / "events.jsonl",
            {
                "timestamp": utc_now_iso(),
                "run_id": self.run_id,
                "event_type": event_type,
                "data": data or {},
            },
        )

    def transition(self, new_state: RunState) -> None:
        allowed = _ALLOWED_TRANSITIONS.get(self.state, set())
        if new_state != RunState.INTERRUPTED and new_state not in allowed:
            raise ValueError(f"illegal run-state transition: {self.state} -> {new_state}")
        old_state = self.state
        self.state = new_state
        self._write_status()
        self.log_event("state_transition", {"from": old_state.value, "to": new_state.value})

    def request_interrupt(self) -> None:
        self._interrupted = True

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    def install_signal_handlers(self) -> None:
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle_signal)

    def restore_signal_handlers(self) -> None:
        for sig, handler in self._prev_handlers.items():
            signal.signal(sig, handler)

    def _handle_signal(self, signum: int, frame: types.FrameType | None) -> None:
        self.request_interrupt()
        self.log_event("signal_received", {"signal": signal.Signals(signum).name})
