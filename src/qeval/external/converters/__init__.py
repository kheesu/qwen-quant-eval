"""Benchmark dataset converters: turn an upstream dataset into the canonical
``datasets/prepared/<id>/examples.jsonl`` this harness evaluates.

Design (spec sections 5, 8): converting is an explicit, network-gated step,
never triggered by an ordinary evaluation command. The heavy dependencies
(``datasets``, ``huggingface_hub``) live in the optional ``prepare`` dependency
group and are imported lazily inside ``load_raw`` implementations — importing
this package does not require them, so the core evaluation path stays free of
them (spec 4.1).

Each converter is a :class:`ConverterSpec`: a canonical benchmark id, the
Hugging Face source it reads, and a pure ``map_row`` that produces canonical
``Example`` dicts (unit-testable offline with a couple of sample rows). The
network-touching load + write is shared in :func:`run_conversion`.
"""

from __future__ import annotations

from qeval.external.converters.base import (
    ConversionReport,
    ConverterSpec,
    get_converter,
    has_converter,
    registered_converters,
    run_conversion,
)

__all__ = [
    "ConversionReport",
    "ConverterSpec",
    "get_converter",
    "has_converter",
    "registered_converters",
    "run_conversion",
]
