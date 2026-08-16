"""Route dispatch."""

from routing.routes import normalize


class Dispatcher:
    def __init__(self):
        self._handlers = {}

    def register(self, path, handler):
        self._handlers[normalize(path)] = handler

    def dispatch(self, path):
        handler = self._handlers.get(normalize(path))
        if handler is None:
            raise KeyError(f"no handler for {path}")
        return handler()
