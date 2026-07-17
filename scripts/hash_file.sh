#!/usr/bin/env bash
# Compute the SHA-256 and size of a file, printed as JSON — for filling in
# `files[].sha256` / `files[].size_bytes` in a configs/models/*.yaml manifest.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "usage: $0 <path>" >&2
  exit 2
fi

path="$1"
if [ ! -f "${path}" ]; then
  echo "not a file: ${path}" >&2
  exit 1
fi

if command -v sha256sum >/dev/null; then
  hash="$(sha256sum "${path}" | awk '{print $1}')"
elif command -v shasum >/dev/null; then
  hash="$(shasum -a 256 "${path}" | awk '{print $1}')"
else
  echo "neither sha256sum nor shasum found on PATH" >&2
  exit 1
fi

if command -v stat >/dev/null 2>&1 && stat -c%s "${path}" >/dev/null 2>&1; then
  size="$(stat -c%s "${path}")"    # GNU stat (Linux)
else
  size="$(stat -f%z "${path}")"    # BSD stat (macOS)
fi

printf '{"path": "%s", "sha256": "%s", "size_bytes": %s}\n' "${path}" "${hash}" "${size}"
