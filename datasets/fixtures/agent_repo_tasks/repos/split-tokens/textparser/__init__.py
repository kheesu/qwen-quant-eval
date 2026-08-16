"""Text parsing package.

Everything currently lives in this __init__ module. The tokenizer belongs in
its own `textparser.tokens` module.
"""

SEPARATORS = " \t\n,;"


def tokenize(text):
    """Split `text` into non-empty tokens on any separator character."""
    token = ""
    tokens = []
    for char in text:
        if char in SEPARATORS:
            if token:
                tokens.append(token)
                token = ""
        else:
            token += char
    if token:
        tokens.append(token)
    return tokens


def token_count(text):
    return len(tokenize(text))
