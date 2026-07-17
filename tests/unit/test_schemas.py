import pytest
from pydantic import ValidationError

from qeval.schemas import Example, GenerationSection


def test_example_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        Example(id="e1", surprise_field=1)


def test_generation_section_rejects_unknown_field() -> None:
    with pytest.raises(ValidationError):
        GenerationSection(seed=1, max_output_tokens=10, context_length=100, surprise_field=1)


def test_generation_section_defaults_are_explicit_after_validation() -> None:
    section = GenerationSection(seed=1, max_output_tokens=10, context_length=100)
    dumped = section.model_dump()
    # Every default must appear explicitly once validated (spec 2.1).
    assert dumped["temperature"] == 0.0
    assert dumped["top_p"] == 1.0
    assert dumped["concurrency"] == 1
    assert dumped["mtp_enabled"] is False
