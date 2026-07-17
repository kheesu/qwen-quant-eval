"""Integration test for external-source preparation: clones a tiny, stable
public repo (not a real benchmark source) to validate the clone/pin/verify
contract mirrors infra/llama_cpp's (spec section 5). Requires network access;
uses GitHub's minimal 'Hello-World' demo repo (one file, one commit).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from qeval.external.base import (
    ExternalSourceManifest,
    ExternalToolUnavailable,
    prepare_external_repository,
)

HELLO_WORLD_COMMIT = "7fd1a60b01f91b314f59955a4e4d4e80d8edf11d"


def _manifest(
    commit: str = HELLO_WORLD_COMMIT, required_files: list[str] | None = None
) -> ExternalSourceManifest:
    return ExternalSourceManifest(
        id="hello-world-test-fixture",
        repository="https://github.com/octocat/Hello-World.git",
        commit=commit,
        license="N/A",
        local_path=".vendor/hello-world-test-fixture",
        acquisition={"method": "git"},
        validation={"required_files": required_files or ["README"]},
    )


@pytest.mark.requires_network
def test_prepare_clones_and_checks_out_pinned_commit(tmp_path: Path) -> None:
    local_path = prepare_external_repository(_manifest(), vendor_root=tmp_path)
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=local_path, capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == HELLO_WORLD_COMMIT


@pytest.mark.requires_network
def test_prepare_is_idempotent(tmp_path: Path) -> None:
    prepare_external_repository(_manifest(), vendor_root=tmp_path)
    # Second call should reuse the existing clone rather than failing or re-cloning.
    local_path = prepare_external_repository(_manifest(), vendor_root=tmp_path)
    assert local_path.exists()


@pytest.mark.requires_network
def test_prepare_rejects_wrong_commit(tmp_path: Path) -> None:
    bad_manifest = _manifest(commit="0" * 40)
    with pytest.raises(ExternalToolUnavailable):
        prepare_external_repository(bad_manifest, vendor_root=tmp_path)


@pytest.mark.requires_network
def test_prepare_rejects_missing_required_file(tmp_path: Path) -> None:
    bad_manifest = _manifest(required_files=["this-file-does-not-exist.txt"])
    with pytest.raises(ExternalToolUnavailable, match="missing required files"):
        prepare_external_repository(bad_manifest, vendor_root=tmp_path)


@pytest.mark.requires_network
def test_prepare_refuses_dirty_tree(tmp_path: Path) -> None:
    local_path = prepare_external_repository(_manifest(), vendor_root=tmp_path)
    (local_path / "untracked_dirt.txt").write_text("dirty")
    with pytest.raises(ExternalToolUnavailable, match="dirty"):
        prepare_external_repository(_manifest(), vendor_root=tmp_path)
