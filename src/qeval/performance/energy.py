"""Energy-efficiency derived metrics (evaluation suite spec section 15.2):
tokens per joule, from raw telemetry power samples — never estimated from a
single instantaneous reading.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class EnergyReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mean_power_watts: float | None
    peak_power_watts: float | None
    tokens_per_joule: float | None
    available: bool


def compute_energy_report(
    power_samples_watts: list[float], total_tokens: int, duration_seconds: float
) -> EnergyReport:
    if not power_samples_watts or duration_seconds <= 0:
        return EnergyReport(
            mean_power_watts=None, peak_power_watts=None, tokens_per_joule=None, available=False
        )
    mean_power = sum(power_samples_watts) / len(power_samples_watts)
    total_joules = mean_power * duration_seconds
    tokens_per_joule = (total_tokens / total_joules) if total_joules > 0 else None
    return EnergyReport(
        mean_power_watts=mean_power,
        peak_power_watts=max(power_samples_watts),
        tokens_per_joule=tokens_per_joule,
        available=True,
    )
