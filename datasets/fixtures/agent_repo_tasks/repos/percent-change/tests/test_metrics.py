from metrics import is_improvement, percent_change


def test_increase_is_relative_to_the_original():
    assert percent_change(100, 150) == 50.0


def test_decrease():
    assert percent_change(200, 150) == -25.0


def test_no_change():
    assert percent_change(10, 10) == 0.0


def test_is_improvement():
    assert is_improvement(10, 11) is True
    assert is_improvement(11, 10) is False
