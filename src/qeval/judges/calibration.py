"""Judge calibration against labeled data (evaluation suite spec section
14.2 — intended for ProcessBench, but the math here doesn't care about the
data source). A judge configuration must be calibrated before being marked
"production" (see manifests/judge_models.yaml's ``calibration_status``).
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict


class CalibrationLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    example_id: str
    actual_trace_valid: bool
    actual_first_error_step: int | None = None
    predicted_trace_valid: bool
    predicted_first_error_step: int | None = None


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    trace_validity_accuracy: float
    false_positive_rate: float  # predicted invalid, actually valid
    false_negative_rate: float  # predicted valid, actually invalid
    exact_step_accuracy: float | None
    within_one_step_accuracy: float | None


def calibrate(labels: list[CalibrationLabel]) -> CalibrationReport:
    if not labels:
        raise ValueError("calibrate() requires at least one label")

    correct = sum(1 for lb in labels if lb.predicted_trace_valid == lb.actual_trace_valid)
    valid_actuals = [lb for lb in labels if lb.actual_trace_valid]
    invalid_actuals = [lb for lb in labels if not lb.actual_trace_valid]

    false_positives = sum(1 for lb in valid_actuals if not lb.predicted_trace_valid)
    false_negatives = sum(1 for lb in invalid_actuals if lb.predicted_trace_valid)

    localization_candidates = [
        lb
        for lb in invalid_actuals
        if lb.actual_first_error_step is not None and lb.predicted_first_error_step is not None
    ]
    exact_step_accuracy = None
    within_one_step_accuracy = None
    if localization_candidates:
        exact = sum(
            1
            for lb in localization_candidates
            if lb.predicted_first_error_step == lb.actual_first_error_step
        )
        within_one = sum(
            1
            for lb in localization_candidates
            if lb.predicted_first_error_step is not None
            and lb.actual_first_error_step is not None
            and abs(lb.predicted_first_error_step - lb.actual_first_error_step) <= 1
        )
        exact_step_accuracy = exact / len(localization_candidates)
        within_one_step_accuracy = within_one / len(localization_candidates)

    return CalibrationReport(
        n=len(labels),
        trace_validity_accuracy=correct / len(labels),
        false_positive_rate=(false_positives / len(valid_actuals)) if valid_actuals else 0.0,
        false_negative_rate=(false_negatives / len(invalid_actuals)) if invalid_actuals else 0.0,
        exact_step_accuracy=exact_step_accuracy,
        within_one_step_accuracy=within_one_step_accuracy,
    )
