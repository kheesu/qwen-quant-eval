#!/usr/bin/env python3
"""Generate a qeval model manifest from Hugging Face API metadata — no download.

This resolves a repository's pinned commit and the sha256 (LFS ``oid``) + size
of its large weight/tokenizer files straight from the HF metadata API, and
emits a ``configs/models/<id>.yaml`` following ``qeval.schemas.ModelManifest``.
It never downloads weights (spec 2.5): the manifest records what the files
*should* hash to, so ``qeval model verify`` can check a later, deliberate
download against a frozen expectation.

Only files stored in Git LFS are listed, because for those the API exposes the
true content sha256 (``lfs.oid``); small non-LFS config files carry a git blob
oid instead, which is not a content hash and would fail verification.

Usage (one manifest):

    python scripts/hf_manifest_helper.py \
        --repo bartowski/Qwen_Qwen3.6-27B-GGUF \
        --manifest-id qwen36-27b-gguf-q4-k-m \
        --family qwen3.6 --params 27B \
        --format gguf --quant-family gguf-k --quant-name Q4_K_M \
        --engines llama_cpp \
        --include Qwen_Qwen3.6-27B-Q4_K_M.gguf \
        --tokenizer embedded --chat-template embedded \
        --status "candidate — not downloaded" \
        --out configs/models/qwen36-27b-gguf-q4-k-m.yaml

Requires network access to huggingface.co. Uses only the standard library.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import urllib.error
import urllib.request

API = "https://huggingface.co/api/models"


def _get_json(url: str, token: str | None) -> object:
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https host
        return json.load(resp)


def resolve_commit(repo: str, revision: str | None, token: str | None) -> str:
    """Return the exact commit sha to pin (the tip of ``revision`` or main)."""
    ref = revision or "main"
    info = _get_json(f"{API}/{repo}/revision/{ref}", token)
    assert isinstance(info, dict)
    sha = info.get("sha")
    if not isinstance(sha, str):
        raise SystemExit(f"could not resolve commit sha for {repo}@{ref}")
    return sha


def list_lfs_files(
    repo: str, commit: str, includes: list[str], token: str | None
) -> list[dict[str, object]]:
    tree = _get_json(f"{API}/{repo}/tree/{commit}?recursive=1", token)
    assert isinstance(tree, list)
    out: list[dict[str, object]] = []
    for entry in tree:
        if not isinstance(entry, dict) or entry.get("type") != "file":
            continue
        lfs = entry.get("lfs")
        if not isinstance(lfs, dict):
            continue  # non-LFS: no content sha256 available
        path = entry["path"]
        basename = str(path).split("/")[-1]
        # fnmatch on the basename: an exact filename matches only itself (so
        # "...-Q8_0.gguf" does not also pull in "mtp-...-Q8_0.gguf"), while a
        # glob like "*.safetensors" collects a shard set.
        if includes and not any(fnmatch.fnmatch(basename, inc) for inc in includes):
            continue
        out.append({"path": path, "sha256": lfs["oid"], "size_bytes": lfs["size"]})
    out.sort(key=lambda f: str(f["path"]))
    return out


def build_manifest(args: argparse.Namespace, commit: str, files: list[dict[str, object]]) -> dict:
    note = args.status
    if args.note:
        note = f"{note} {args.note}"
    manifest: dict[str, object] = {
        "id": args.manifest_id,
        "family": args.family,
        "parameter_count": args.params,
        "source": {"repository": args.repo, "revision": commit},
        "format": args.format,
        "quantization": {"family": args.quant_family, "name": args.quant_name},
        "files": [
            {
                "path": f"{args.manifest_id}/{str(f['path']).split('/')[-1]}",
                "sha256": f["sha256"],
                "size_bytes": f["size_bytes"],
            }
            for f in files
        ],
        "tokenizer": {"source": args.tokenizer},
        "chat_template": {"source": args.chat_template},
        "mtp": {"present": args.mtp},
        "compatible_engines": args.engines.split(","),
        "notes": note,
    }
    return manifest


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--manifest-id", required=True)
    p.add_argument("--family", default="qwen3.6")
    p.add_argument("--params", default="27B")
    p.add_argument("--format", required=True, choices=["safetensors", "gguf", "pytorch", "mock"])
    p.add_argument("--quant-family", required=True)
    p.add_argument("--quant-name", required=True)
    p.add_argument("--engines", required=True, help="comma-separated: llama_cpp,vllm,mlx_lm,mock")
    p.add_argument("--include", action="append", default=[], help="substring filter on file paths")
    p.add_argument("--tokenizer", default="model", choices=["embedded", "model", "external"])
    p.add_argument("--chat-template", default="embedded", choices=["embedded", "external", "none"])
    p.add_argument("--mtp", action="store_true")
    p.add_argument("--revision", default=None, help="branch/tag/sha; defaults to main tip")
    p.add_argument("--status", default="candidate — not downloaded")
    p.add_argument("--note", default="")
    p.add_argument("--token-env", default="HF_TOKEN")
    p.add_argument("--out", default=None, help="write YAML here; default stdout")
    args = p.parse_args()

    import os

    token = os.environ.get(args.token_env)
    try:
        commit = resolve_commit(args.repo, args.revision, token)
        files = list_lfs_files(args.repo, commit, args.include, token)
    except (urllib.error.URLError, urllib.error.HTTPError) as exc:
        raise SystemExit(f"HF API error for {args.repo}: {exc}") from exc
    if not files:
        raise SystemExit(f"no LFS files matched in {args.repo} (includes={args.include})")

    manifest = build_manifest(args, commit, files)

    # Emit YAML without a yaml dependency (stdlib only): the shapes here are
    # simple scalars/lists, so a small hand-serializer keeps this script
    # dependency-free and runnable from a clean checkout.
    try:
        import yaml  # type: ignore[import-untyped]

        text = yaml.safe_dump(
            manifest, sort_keys=False, default_flow_style=False, allow_unicode=True
        )
    except ImportError:
        text = json.dumps(manifest, indent=2)  # valid YAML, acceptable fallback

    header = (
        f"# Auto-generated by scripts/hf_manifest_helper.py from {args.repo}\n"
        f"# Pinned commit {commit}. sha256 values are HF LFS oids (content hashes);\n"
        f"# weights are NOT downloaded — run `qeval model verify` after a deliberate\n"
        f"# download to check them. {len(files)} file(s).\n"
    )
    out_text = header + text
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(out_text)
        print(f"wrote {args.out} ({len(files)} files, commit {commit[:12]})", file=sys.stderr)
    else:
        sys.stdout.write(out_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
