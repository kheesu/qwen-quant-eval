"""NVIDIA GPU telemetry via ``nvidia-smi``.

Raw numeric readings only — never a human-formatted ``nvidia-smi`` dump (spec
section 15.2).
"""

from __future__ import annotations

import shutil
import subprocess

from qeval.run import utc_now_iso
from qeval.telemetry.base import TelemetrySample

_QUERY_FIELDS = [
    "index",
    "utilization.gpu",
    "memory.used",
    "memory.total",
    "power.draw",
    "temperature.gpu",
    "clocks.sm",
    "clocks_throttle_reasons.active",
]


class NvidiaTelemetryCollector:
    source = "nvidia"

    def is_available(self) -> bool:
        return shutil.which("nvidia-smi") is not None

    def sample(self) -> TelemetrySample:
        if not self.is_available():
            return TelemetrySample(
                timestamp=utc_now_iso(),
                source=self.source,
                unavailable=["gpu_utilization_percent", "gpu_memory_used_mib", "power_draw_watts"],
                extra={"reason": "nvidia-smi not found on PATH"},
            )
        try:
            result = subprocess.run(  # noqa: S603, S607
                [
                    "nvidia-smi",
                    f"--query-gpu={','.join(_QUERY_FIELDS)}",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            return TelemetrySample(
                timestamp=utc_now_iso(),
                source=self.source,
                unavailable=["gpu_utilization_percent", "gpu_memory_used_mib", "power_draw_watts"],
                extra={"reason": f"nvidia-smi invocation failed: {exc}"},
            )
        gpus = []
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != len(_QUERY_FIELDS):
                continue
            gpus.append(dict(zip(_QUERY_FIELDS, parts, strict=True)))
        return TelemetrySample(
            timestamp=utc_now_iso(),
            source=self.source,
            metrics={"gpu_count": len(gpus)},
            extra={"gpus": gpus},
        )
