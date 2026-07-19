"""Repository-owned RULER-style synthetic long-context generator
(project map §6 / Section B synthetic retrieval).

Rather than depend on a community mirror of NVIDIA/RULER's generated data
(whose provenance and tokenizer we would not control), this produces the same
*task shapes* deterministically and offline:

  * ``niah_single``       — one "magic number" needle in a filler haystack,
                            planted across a depth sweep (0/25/50/75/100 %).
  * ``niah_multikey``     — several needles; the answer requires all of them.
  * ``niah_distractor``   — the target needle plus similar-looking distractors;
                            only the target counts (retrieval_targets is the
                            target alone, so surfacing a distractor fails).
  * ``multihop_vartrack`` — a chain of variable assignments (X=..., Y=X, ...);
                            the answer is the final resolved value (multi-fact
                            composition).

Every task maps onto ``expected["retrieval_targets"]`` and is scored by the
existing ``retrieval`` evaluator — no new scoring code. Generation is a pure
function of ``(seed, lengths, samples_per_task)`` with NO global RNG (indices
are ordered by a hash, exactly like the GPQA converter), so the same inputs
yield byte-identical output every time.

Context length is approximated by word count at generation time
(``_WORDS_PER_TOKEN``); ``context_tokens`` records the NOMINAL target and
``metadata.length_basis='word_estimate'`` flags that an exact-tokenizer
re-alignment against the Qwen tokenizer is a deliberate follow-up (it needs the
tokenizer, which is a download — kept out of this offline generator).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from typing import Any

_WORDS_PER_TOKEN = 0.75  # rough English ratio; only used to size the haystack

# A small, neutral filler pool. Cycled deterministically to build a haystack;
# deliberately dull and needle-free so a planted fact stands out only to a model
# that actually reads the context.
_FILLER = (
    "The archive room stayed quiet through the long afternoon.",
    "A ledger sat open on the oak desk near the window.",
    "Rain traced slow lines down the tall glass panes.",
    "Somewhere below, a clock marked the passing quarter hour.",
    "The lamp threw a steady circle of light across the page.",
    "Dust settled evenly over the rows of bound volumes.",
    "A draft moved the curtain and then let it fall again.",
    "The corridor outside remained empty and dim.",
)


def _digits(seed: str, n: int = 7) -> str:
    """A stable pseudo-random decimal string derived from ``seed``."""
    h = hashlib.sha256(seed.encode()).hexdigest()
    return str(int(h[:16], 16))[:n].rjust(n, "1")


def _key(seed: str) -> str:
    words = ("harbor", "meadow", "lantern", "cinnamon", "quartz", "willow", "ember", "cobalt")
    idx = int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(words)
    return words[idx]


def _haystack(target_words: int, seed: str) -> list[str]:
    """Deterministic filler sentences totaling ~``target_words`` words."""
    out: list[str] = []
    count = 0
    i = 0
    while count < target_words:
        sentence = _FILLER[(i + int(_digits(f"{seed}:{i}", 3))) % len(_FILLER)]
        out.append(sentence)
        count += len(sentence.split())
        i += 1
    return out


def _insert_at_depth(haystack: list[str], needle: str, depth: float) -> str:
    pos = round(depth * len(haystack))
    woven = haystack[:pos] + [needle] + haystack[pos:]
    return " ".join(woven)


def _example(
    task: str,
    length: int,
    seed: str,
    prompt_body: str,
    targets: list[str],
    extra: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": f"ruler-{task}-{length}-{hashlib.sha256(seed.encode()).hexdigest()[:8]}",
        "benchmark_id": "ruler",
        "messages": [{"role": "user", "content": prompt_body}],
        "expected": {"retrieval_targets": targets},
        "context_tokens": length,
        "metadata": {
            "task": task,
            "nominal_context_tokens": length,
            "length_basis": "word_estimate",
            "source": "repository-owned RULER-style generator",
            "license": "repository-owned",
            **extra,
        },
    }


def _target_words(length: int) -> int:
    return max(16, int(length * _WORDS_PER_TOKEN))


_DEPTHS = (0.0, 0.25, 0.5, 0.75, 1.0)


def generate_ruler_examples(
    lengths: list[int], samples_per_task: int = 2, seed: str = "ruler-v1"
) -> Iterator[dict[str, Any]]:
    """Yield canonical Example dicts for every (task, length) combination.

    ``niah_single`` additionally sweeps the needle depth, so it yields
    ``samples_per_task * len(_DEPTHS)`` examples per length.
    """
    for length in lengths:
        words = _target_words(length)
        for s in range(samples_per_task):
            base = f"{seed}:{length}:{s}"

            # --- niah_single, swept across depth ---------------------------
            key = _key(base + ":single")
            value = _digits(base + ":single")
            needle = f"The special magic number for {key} is {value}."
            question = (
                f"\n\nBased on the document above, what is the special magic "
                f"number for {key}? Answer with the number only."
            )
            for depth in _DEPTHS:
                body = _insert_at_depth(_haystack(words, base), needle, depth) + question
                yield _example(
                    "niah_single", length, f"{base}:d{depth}", body, [value],
                    {"depth": depth, "key": key},
                )

            # --- niah_multikey: several needles, all required --------------
            keys = [_key(f"{base}:multi:{j}") for j in range(3)]
            vals = [_digits(f"{base}:multi:{j}") for j in range(3)]
            hay = _haystack(words, base + ":multi")
            for j, (k, v) in enumerate(zip(keys, vals, strict=True)):
                hay.insert(round((j + 1) / 4 * len(hay)), f"The magic number for {k} is {v}.")
            body = " ".join(hay) + (
                "\n\nList the magic numbers for "
                + ", ".join(keys)
                + ". Answer with the numbers only."
            )
            yield _example("niah_multikey", length, f"{base}:multi", body, vals, {"keys": keys})

            # --- niah_distractor: target + look-alikes, only target counts -
            key = _key(base + ":dist")
            value = _digits(base + ":dist")
            distractors = [_digits(f"{base}:dist:{j}") for j in range(3)]
            hay = _haystack(words, base + ":dist")
            hay.insert(round(0.5 * len(hay)), f"The verified magic number for {key} is {value}.")
            for j, d in enumerate(distractors):
                hay.insert(round((j + 1) / 5 * len(hay)), f"An outdated magic number was {d}.")
            body = " ".join(hay) + (
                f"\n\nWhat is the VERIFIED magic number for {key}? Answer with the number only."
            )
            yield _example(
                "niah_distractor", length, f"{base}:dist", body, [value],
                {"key": key, "distractors": distractors},
            )

            # --- multihop_vartrack: resolve a chain of assignments ---------
            v0 = _digits(base + ":vt")
            hay = _haystack(words, base + ":vt")
            assigns = [f"VAR_A is defined as {v0}.", "VAR_B is defined as VAR_A.",
                       "VAR_C is defined as VAR_B."]
            for j, a in enumerate(assigns):
                hay.insert(round((j + 1) / 5 * len(hay)), a)
            body = " ".join(hay) + (
                "\n\nFollowing the chain of definitions above, what is the value "
                "of VAR_C? Answer with the number only."
            )
            yield _example("multihop_vartrack", length, f"{base}:vt", body, [v0],
                           {"hops": len(assigns)})
