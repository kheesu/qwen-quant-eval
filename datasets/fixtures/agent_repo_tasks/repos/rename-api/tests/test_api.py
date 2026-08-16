from client.api import Client


def test_new_name_works():
    c = Client()
    assert c.get("/health") == "ok"


def test_old_name_still_works():
    c = Client()
    assert c.fetch_data("/users") == ["ada", "grace"]


def test_both_names_record_the_call():
    c = Client()
    c.get("/health")
    c.fetch_data("/health")
    assert c.calls == ["/health", "/health"]
