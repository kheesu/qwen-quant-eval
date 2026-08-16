from retry import delays, total_wait


def test_five_retries_are_scheduled():
    assert len(delays()) == 5


def test_delays_back_off_exponentially():
    assert delays() == [1, 2, 4, 8, 16]


def test_total_wait():
    assert total_wait() == 31
