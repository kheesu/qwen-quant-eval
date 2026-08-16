import pytest

from routing.dispatcher import Dispatcher
from routing.routes import normalize


def test_normalize_keeps_a_leading_slash():
    assert normalize("users") == "/users"
    assert normalize("/users/") == "/users"


def test_root_path():
    assert normalize("/") == "/"


def test_dispatch_matches_regardless_of_trailing_slash():
    d = Dispatcher()
    d.register("/users", lambda: "user list")
    assert d.dispatch("/users/") == "user list"


def test_unknown_path_raises():
    with pytest.raises(KeyError):
        Dispatcher().dispatch("/nope")
