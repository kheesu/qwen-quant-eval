import pytest

from qeval.judges.calibration import CalibrationLabel, calibrate


def _label(**kwargs) -> CalibrationLabel:  # noqa: ANN003
    defaults = {
        "example_id": "e1",
        "actual_trace_valid": True,
        "predicted_trace_valid": True,
    }
    defaults.update(kwargs)
    return CalibrationLabel(**defaults)


def test_perfect_agreement() -> None:
    labels = [
        _label(example_id="1", actual_trace_valid=True, predicted_trace_valid=True),
        _label(example_id="2", actual_trace_valid=False, predicted_trace_valid=False),
    ]
    report = calibrate(labels)
    assert report.trace_validity_accuracy == 1.0
    assert report.false_positive_rate == 0.0
    assert report.false_negative_rate == 0.0


def test_false_positive_rate() -> None:
    labels = [
        _label(example_id="1", actual_trace_valid=True, predicted_trace_valid=False),
        _label(example_id="2", actual_trace_valid=True, predicted_trace_valid=True),
    ]
    report = calibrate(labels)
    assert report.false_positive_rate == 0.5


def test_false_negative_rate() -> None:
    labels = [
        _label(example_id="1", actual_trace_valid=False, predicted_trace_valid=True),
        _label(example_id="2", actual_trace_valid=False, predicted_trace_valid=False),
    ]
    report = calibrate(labels)
    assert report.false_negative_rate == 0.5


def test_exact_and_within_one_step_accuracy() -> None:
    labels = [
        _label(
            example_id="1",
            actual_trace_valid=False,
            predicted_trace_valid=False,
            actual_first_error_step=5,
            predicted_first_error_step=5,
        ),
        _label(
            example_id="2",
            actual_trace_valid=False,
            predicted_trace_valid=False,
            actual_first_error_step=5,
            predicted_first_error_step=6,
        ),
        _label(
            example_id="3",
            actual_trace_valid=False,
            predicted_trace_valid=False,
            actual_first_error_step=5,
            predicted_first_error_step=20,
        ),
    ]
    report = calibrate(labels)
    assert report.exact_step_accuracy == pytest.approx(1 / 3)
    assert report.within_one_step_accuracy == pytest.approx(2 / 3)


def test_localization_accuracy_none_when_no_candidates() -> None:
    labels = [_label(example_id="1", actual_trace_valid=True, predicted_trace_valid=True)]
    report = calibrate(labels)
    assert report.exact_step_accuracy is None
    assert report.within_one_step_accuracy is None


def test_calibrate_requires_at_least_one_label() -> None:
    with pytest.raises(ValueError, match="at least one"):
        calibrate([])
