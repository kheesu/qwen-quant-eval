#!/usr/bin/env bash
# Build llama.cpp with the CUDA backend from the pinned commit in
# source.lock.yaml (spec section 10.2). Safe to re-run; refuses to build from
# a dirty vendored tree.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
LOCK_FILE="${SCRIPT_DIR}/source.lock.yaml"
VENDOR_DIR="${REPO_ROOT}/.vendor/llama.cpp"
BUILD_DIR="${VENDOR_DIR}/build-cuda"

REPOSITORY="$(grep '^repository:' "${LOCK_FILE}" | awk '{print $2}')"
COMMIT="$(grep '^commit:' "${LOCK_FILE}" | awk '{print $2}')"

command -v cmake >/dev/null || { echo "cmake not found on PATH" >&2; exit 1; }
command -v git >/dev/null || { echo "git not found on PATH" >&2; exit 1; }
if ! command -v cc >/dev/null && ! command -v gcc >/dev/null && ! command -v clang >/dev/null; then
  echo "no C/C++ compiler found on PATH" >&2
  exit 1
fi
if ! command -v nvcc >/dev/null; then
  echo "nvcc not found on PATH — CUDA toolkit is required for -DGGML_CUDA=ON" >&2
  exit 1
fi

echo "== cloning/fetching ${REPOSITORY} into ${VENDOR_DIR}"
if [ ! -d "${VENDOR_DIR}/.git" ]; then
  git clone "${REPOSITORY}" "${VENDOR_DIR}"
fi
git -C "${VENDOR_DIR}" fetch origin "${COMMIT}"

if [ -n "$(git -C "${VENDOR_DIR}" status --porcelain)" ]; then
  echo "refusing to build: ${VENDOR_DIR} has a dirty working tree" >&2
  exit 1
fi

git -C "${VENDOR_DIR}" checkout --detach "${COMMIT}"
ACTUAL_COMMIT="$(git -C "${VENDOR_DIR}" rev-parse HEAD)"
if [ "${ACTUAL_COMMIT}" != "${COMMIT}" ]; then
  echo "checked-out commit ${ACTUAL_COMMIT} does not match pinned commit ${COMMIT}" >&2
  exit 1
fi
git -C "${VENDOR_DIR}" submodule update --init --recursive

echo "== configuring CMake (CUDA backend, Release)"
mkdir -p "${BUILD_DIR}"
CMAKE_LOG="${BUILD_DIR}/cmake_configure.log"
cmake -S "${VENDOR_DIR}" -B "${BUILD_DIR}" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release \
  2>&1 | tee "${CMAKE_LOG}"

echo "== building (llama-server, llama-cli, llama-bench, and conversion utilities)"
BUILD_LOG="${BUILD_DIR}/build_output.log"
cmake --build "${BUILD_DIR}" --config Release --parallel \
  --target llama-server llama-cli llama-bench \
  2>&1 | tee "${BUILD_LOG}"

echo "== recording binary hashes"
BINARIES_JSON="{}"
BIN_DIR="${BUILD_DIR}/bin"
if [ -d "${BIN_DIR}" ]; then
  BINARIES_JSON="{"
  first=1
  for bin in llama-server llama-cli llama-bench; do
    path="${BIN_DIR}/${bin}"
    if [ -f "${path}" ]; then
      hash="$(sha256sum "${path}" | awk '{print $1}')"
      [ "${first}" -eq 1 ] || BINARIES_JSON+=","
      BINARIES_JSON+="\"${bin}\":{\"path\":\"${path}\",\"sha256\":\"${hash}\"}"
      first=0
    fi
  done
  BINARIES_JSON+="}"
fi

CMAKE_VERSION="$(cmake --version | head -n1)"
COMPILER_VERSION="$( (cc --version 2>/dev/null || gcc --version 2>/dev/null || clang --version 2>/dev/null) | head -n1)"
BUILD_TIME_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
SOURCE_DIRTY="$([ -z "$(git -C "${VENDOR_DIR}" status --porcelain)" ] && echo false || echo true)"

cat > "${BUILD_DIR}/build_manifest.json" <<EOF
{
  "source_commit": "${ACTUAL_COMMIT}",
  "source_dirty": ${SOURCE_DIRTY},
  "cmake_version": "${CMAKE_VERSION}",
  "compiler": "${COMPILER_VERSION}",
  "backend": "cuda",
  "build_arguments": ["-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release"],
  "build_time_utc": "${BUILD_TIME_UTC}",
  "binaries": ${BINARIES_JSON}
}
EOF

echo "== done. build manifest: ${BUILD_DIR}/build_manifest.json"
