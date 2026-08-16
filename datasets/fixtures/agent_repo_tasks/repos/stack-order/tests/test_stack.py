import pytest

from stack import Stack


def test_pop_returns_most_recent():
    s = Stack()
    s.push("a")
    s.push("b")
    assert s.pop() == "b"


def test_pop_order_is_lifo():
    s = Stack()
    for item in ("a", "b", "c"):
        s.push(item)
    assert [s.pop(), s.pop(), s.pop()] == ["c", "b", "a"]


def test_peek_does_not_remove():
    s = Stack()
    s.push("x")
    assert s.peek() == "x"
    assert len(s) == 1


def test_pop_on_empty_raises():
    with pytest.raises(IndexError):
        Stack().pop()
