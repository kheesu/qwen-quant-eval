"""macOS / Apple Silicon telemetry.

Power telemetry is optional because some macOS interfaces require elevated
privileges; unavailability is recorded explicitly rather than omitted (spec
section 15.3).
"""

from __future__ import annotations

import platform

from qeval.run import utc_now_iso
from qeval.telemetry.base import TelemetrySample


class MacOSTelemetryCollector:
    source = "macos"

    def is_available(self) -> bool:
        return platform.system() == "Darwin"

    def sample(self) -> TelemetrySample:
        if not self.is_available():
            return TelemetrySample(
                timestamp=utc_now_iso(),
                source=self.source,
                unavailable=["process_memory_bytes", "system_memory_bytes", "metal_device_count"],
                extra={"reason": "not running on macOS"},
            )
        import psutil

        vmem = psutil.virtual_memory()
        metal_device_count: int | None = None
        unavailable = []
        try:
            import subprocess

            result = subprocess.run(  # noqa: S603, S607
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode == 0:
                import orjson

                data = orjson.loads(result.stdout)
                metal_device_count = len(data.get("SPDisplaysDataType", []))
            else:
                unavailable.append("metal_device_count")
        except Exception:  # noqa: BLE001 - platform probing must never crash the run
            unavailable.append("metal_device_count")

        power_unavailable = ["power_watts"]  # requires elevated privileges; not collected in v1.
        return TelemetrySample(
            timestamp=utc_now_iso(),
            source=self.source,
            metrics={
                "system_used_ram_percent": vmem.percent,
                "system_available_ram_bytes": vmem.available,
                "metal_device_count": metal_device_count,
                "platform": platform.platform(),
            },
            unavailable=unavailable + power_unavailable,
        )
