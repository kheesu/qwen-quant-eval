"""Provenance collection: git, hardware, and software state.

Every completed run must be traceable back to the exact repository state,
machine, and toolchain that produced it (see spec section 14).
"""

from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

import psutil

from qeval.errors import ProvenanceError

# Environment variables whose names may be recorded, but whose values must never
# appear in provenance output.
_SECRET_ENV_VAR_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")

# Captured verbatim in addition to QEVAL_*/HF_*: these change which hardware a
# run used and how it was threaded, so they belong to the run's identity.
_RUNTIME_ENV_VARS = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "CUDA_DEVICE_ORDER",
        "NVIDIA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    }
)


def _run(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, timeout=10, check=False
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def collect_git_provenance(repo_root: str = ".") -> dict[str, Any]:
    commit = _run(["git", "-C", repo_root, "rev-parse", "HEAD"])
    branch = _run(["git", "-C", repo_root, "rev-parse", "--abbrev-ref", "HEAD"])
    status = _run(["git", "-C", repo_root, "status", "--porcelain"])
    dirty = bool(status)
    diff = _run(["git", "-C", repo_root, "diff", "HEAD"]) if dirty else ""
    untracked = [line[3:] for line in (status or "").splitlines() if line.startswith("??")]
    import hashlib

    diff_hash = hashlib.sha256((diff or "").encode("utf-8")).hexdigest() if dirty else None
    if commit is None:
        raise ProvenanceError("could not determine git commit for provenance; is this a git repo?")
    return {
        "commit": commit,
        "branch": branch,
        "dirty": dirty,
        "diff_hash": diff_hash,
        "diff": diff if dirty else None,
        "untracked_files": untracked,
    }


def collect_software_provenance() -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for dist in ("httpx", "pydantic", "typer", "orjson", "pyyaml", "rich", "psutil"):
        try:
            packages[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            packages[dist] = None
    redacted_env: dict[str, str] = {}
    for key, value in os.environ.items():
        # Device/thread pinning is part of the experimental condition: without
        # CUDA_VISIBLE_DEVICES a run cannot be attributed to a physical GPU, so
        # its telemetry can't be audited for interference from other processes
        # (which would invalidate any timing/throughput result).
        if key not in _RUNTIME_ENV_VARS and not key.startswith(("QEVAL_", "HF_")):
            continue
        if any(marker in key.upper() for marker in _SECRET_ENV_VAR_MARKERS):
            redacted_env[key] = "<redacted>"
        else:
            redacted_env[key] = value
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "packages": packages,
        "uv_version": _run(["uv", "--version"]),
        "git_version": _run(["git", "--version"]),
        "cmake_version": _run(["cmake", "--version"]),
        "docker_version": _run(["docker", "--version"]),
        "environment_variables": redacted_env,
    }


def _maybe_int(value: str) -> int | None:
    """Parse an nvidia-smi field to int, or None when the value is unavailable.
    Some platforms report non-numeric placeholders (e.g. the DGX Spark's
    unified-memory GPU returns '[N/A]' for memory.total) — those must be
    recorded as a missing value, never crash provenance collection."""
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def _gpu_provenance() -> list[dict[str, Any]]:
    if shutil.which("nvidia-smi") is None:
        return []
    query = _run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    if not query:
        return []
    gpus = []
    for position, line in enumerate(query.splitlines()):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        index, name, mem_total, driver = parts
        parsed_index = _maybe_int(index)
        gpus.append(
            {
                "index": parsed_index if parsed_index is not None else position,
                "name": name,
                "memory_total_mib": _maybe_int(mem_total),
                "driver_version": driver,
            }
        )
    return gpus


def collect_hardware_provenance() -> dict[str, Any]:
    vmem = psutil.virtual_memory()
    disk = psutil.disk_usage(".")
    cuda_version = None
    nvidia_smi_output = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if nvidia_smi_output:
        header = _run(["nvidia-smi"])
        if header and "CUDA Version" in header:
            for line in header.splitlines():
                if "CUDA Version" in line:
                    cuda_version = line.split("CUDA Version:")[1].strip().split()[0]
                    break
    metal_available = platform.system() == "Darwin" and platform.machine() in ("arm64",)
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "kernel_version": platform.version(),
        "machine_architecture": platform.machine(),
        "hostname": platform.node(),
        "cpu_model": platform.processor() or _run(["uname", "-p"]) or "unknown",
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_bytes": vmem.total,
        "available_ram_bytes": vmem.available,
        "disk_total_bytes": disk.total,
        "disk_free_bytes": disk.free,
        "gpus": _gpu_provenance(),
        "cuda_version": cuda_version,
        "metal_available": metal_available,
    }


def collect_process_telemetry_sample(pid: int | None = None) -> dict[str, Any]:
    proc = psutil.Process(pid or os.getpid())
    with proc.oneshot():
        mem = proc.memory_info()
        cpu_percent = proc.cpu_percent(interval=None)
    sys_vmem = psutil.virtual_memory()
    return {
        "process_cpu_percent": cpu_percent,
        "process_rss_bytes": mem.rss,
        "system_available_ram_bytes": sys_vmem.available,
        "system_used_ram_percent": sys_vmem.percent,
    }
