import pytest

from roman import to_roman


@pytest.mark.parametrize(
    ("number", "expected"),
    [(1, "I"), (4, "IV"), (9, "IX"), (14, "XIV"), (40, "XL"), (1990, "MCMXC"), (2026, "MMXXVI")],
)
def test_conversion(number, expected):
    assert to_roman(number) == expected
