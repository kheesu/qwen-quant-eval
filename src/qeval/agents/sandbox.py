"""Sandbox environments for agent tasks.

The reference tool loop only needs filesystem isolation (no code execution),
so ``FilesystemSandbox`` is a plain scoped temp directory — no container. See
manifests/sandbox_images.yaml for the (not yet built) container sandbox used
by real agent benchmarks (Claw-SWE-Bench Lite, Terminal-Bench).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Protocol


class SandboxEscapeError(Exception):
    """Raised when a tool tries to read/write outside the sandbox root."""


class Sandbox(Protocol):
    sandbox_id: str
    root: Path

    def read_file(self, relative_path: str) -> str: ...

    def write_file(self, relative_path: str, content: str) -> None: ...

    def cleanup(self) -> None: ...


class FilesystemSandbox:
    sandbox_id = "python-restricted"

    def __init__(self, root: Path | None = None) -> None:
        self._owns_root = root is None
        self.root = root or Path(tempfile.mkdtemp(prefix="qeval-agent-sandbox-"))
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, relative_path: str) -> Path:
        candidate = (self.root / relative_path).resolve()
        if not candidate.is_relative_to(self.root.resolve()):
            raise SandboxEscapeError(f"path escapes sandbox root: {relative_path}")
        return candidate

    def read_file(self, relative_path: str) -> str:
        path = self._resolve(relative_path)
        if not path.exists():
            raise FileNotFoundError(f"no such file in sandbox: {relative_path}")
        return path.read_text()

    def write_file(self, relative_path: str, content: str) -> None:
        path = self._resolve(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def cleanup(self) -> None:
        if self._owns_root and self.root.exists():
            shutil.rmtree(self.root)


# A tiny fixed local corpus for the reference tool loop's "search" tool — not
# a real retrieval benchmark, just enough to exercise one-call-retrieval and
# composition tasks deterministically.
FIXED_CORPUS: dict[str, str] = {
    "qwen-family": "Qwen3.6 is a large language model family developed for research/evaluation.",
    "gguf-format": "GGUF is the file format used by llama.cpp to store quantized model weights.",
    "kv-cache": "KV-cache stores attention keys/values from previous tokens to speed up decode.",
    "mtp": "MTP (multi-token prediction) lets a model draft several tokens per decoding step.",
}

# A tiny fixed mock API — deterministic responses, no network.
MOCK_API: dict[str, dict[str, str]] = {
    "weather": {"tokyo": "sunny, 24C", "london": "rainy, 14C"},
    "exchange_rate": {"usd_jpy": "149.50", "usd_eur": "0.91"},
}


def search_corpus(query: str) -> list[str]:
    query_lower = query.lower()
    return [
        key
        for key, text in FIXED_CORPUS.items()
        if query_lower in text.lower() or query_lower in key
    ]


def mock_api_lookup(endpoint: str, key: str) -> str | None:
    return MOCK_API.get(endpoint, {}).get(key.lower())
