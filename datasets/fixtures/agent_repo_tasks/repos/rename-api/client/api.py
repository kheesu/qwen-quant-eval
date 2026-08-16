"""HTTP-ish client API (no network; this is a local stub).

`fetch_data` is the historical public name. It is being renamed to `get`,
but existing callers must keep working.
"""

RESPONSES = {
    "/users": ["ada", "grace"],
    "/health": "ok",
}


class Client:
    def __init__(self, base="/"):
        self.base = base
        self.calls = []

    def fetch_data(self, path):
        self.calls.append(path)
        return RESPONSES[path]
