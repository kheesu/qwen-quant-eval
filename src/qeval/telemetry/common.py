"""Process- and system-level telemetry available on every platform (spec 15.1)."""

from __future__ import annotations

import os

import psutil

from qeval.run import utc_now_iso
from qeval.telemetry.base import TelemetrySample


class CommonTelemetryCollector:
    source = "common"

    def __init__(self, pid: int | None = None) -> None:
        self._pid = pid or os.getpid()
        self._process = psutil.Process(self._pid)
        self._disk_baseline = psutil.disk_io_counters()

    def is_available(self) -> bool:
        return True

    def sample(self) -> TelemetrySample:
        with self._process.oneshot():
            mem = self._process.memory_info()
            cpu_percent = self._process.cpu_percent(interval=None)
        vmem = psutil.virtual_memory()
        disk = psutil.disk_io_counters()
        metrics: dict[str, float | int | bool | str | None] = {
            "process_cpu_percent": cpu_percent,
            "process_rss_bytes": mem.rss,
            "system_used_ram_percent": vmem.percent,
            "system_available_ram_bytes": vmem.available,
        }
        unavailable = []
        if disk is not None:
            metrics["disk_read_bytes"] = disk.read_bytes
            metrics["disk_write_bytes"] = disk.write_bytes
        else:
            unavailable.extend(["disk_read_bytes", "disk_write_bytes"])
        return TelemetrySample(
            timestamp=utc_now_iso(), source=self.source, metrics=metrics, unavailable=unavailable
        )
