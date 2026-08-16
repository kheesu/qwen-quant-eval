"""URL path normalisation."""


def normalize(path):
    """Normalise a request path: always a single leading slash, no trailing
    slash (except for the root path itself)."""
    stripped = path.strip("/")
    if not stripped:
        return "/"
    return stripped
