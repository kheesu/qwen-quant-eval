from range_sum import count_between, sum_between


def test_sum_is_inclusive_of_both_ends():
    assert sum_between(1, 4) == 10


def test_sum_single_value():
    assert sum_between(3, 3) == 3


def test_count_is_inclusive():
    assert count_between(1, 4) == 4
