"""Text helpers."""


def slugify(text):
    """Turn `text` into a URL slug.

    Lowercase; runs of non-alphanumeric characters become a single hyphen;
    leading and trailing hyphens are stripped.
    """
    raise NotImplementedError("slugify is not implemented yet")


def truncate(text, limit):
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"
