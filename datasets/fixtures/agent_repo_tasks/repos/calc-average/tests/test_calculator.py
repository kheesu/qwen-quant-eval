from calculator import average, total


def test_average_of_two():
    assert average([2, 4]) == 3


def test_average_of_one():
    assert average([5]) == 5


def test_total():
    assert total([1, 2, 3]) == 6
