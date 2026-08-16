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


# Caches are excluded so a task's starting state is exactly what is committed:
# a stray __pycache__ from a local pytest run would otherwise ride into the
# sandbox and make one machine's run differ from another's.
_WORKSPACE_IGNORE = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc", ".venv")


def seed_workspace(sandbox: Sandbox, workspace_dir: Path) -> None:
    """Copy a repo-committed fixture tree into the sandbox root.

    Harness-agnostic on purpose: the CLI calls this before handing the sandbox
    to any adapter, so a task's starting files do not depend on which harness
    runs it. Fails closed — a task pointing at a missing tree must not run and
    score zero, which would read as a model failure.
    """
    if not workspace_dir.is_dir():
        raise FileNotFoundError(f"task workspace_dir does not exist: {workspace_dir}")
    shutil.copytree(workspace_dir, sandbox.root, dirs_exist_ok=True, ignore=_WORKSPACE_IGNORE)


def restore_paths(workspace_dir: Path, sandbox_root: Path, relative_paths: list[str]) -> list[str]:
    """Re-copy `relative_paths` from the pristine workspace over the sandbox.

    The anti-cheat step for validation: a task that says "fix the code, not the
    tests" is only actually scored that way if the tests are restored before
    the validator runs. Returns the paths that were restored.
    """
    restored: list[str] = []
    for relative in relative_paths:
        source = workspace_dir / relative
        destination = sandbox_root / relative
        if not source.exists():
            raise FileNotFoundError(f"protected path not in workspace_dir: {relative}")
        if destination.is_dir():
            shutil.rmtree(destination)
        elif destination.exists():
            destination.unlink()
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination, ignore=_WORKSPACE_IGNORE)
        else:
            shutil.copy2(source, destination)
        restored.append(relative)
    return restored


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
