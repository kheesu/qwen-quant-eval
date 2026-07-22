#!/usr/bin/env bash
# Produce the CONTROLLED GGUF track (project map §4.1) from ONE BF16 source with
# ONE toolchain and ONE importance matrix: BF16 safetensors -> BF16 GGUF ->
# the full quant ladder. This is the causal weight-quantization experiment's
# root; every level here is built here, not downloaded (that is the separate
# "community GGUF track", §4.2).
#
# It is SAFE and FAIL-CLOSED: it refuses to proceed unless the built llama.cpp,
# the BF16 checkpoint, and (for the IQ levels) an importance matrix are all
# present. Nothing is downloaded. After each file is written it prints the
# sha256 to record in the corresponding configs/models/qwen36-27b-gguf-*.yaml
# manifest (and manifests/models.yaml) so `qeval model verify` can check it.
#
# Prerequisites (run on the DGX or Mac target, in order):
#   1. ./infra/llama_cpp/build_cuda.sh      (or build_metal.sh)
#   2. Download the BF16 safetensors under $QEVAL_MODEL_ROOT/qwen36-27b-bf16/
#   3. Provide a calibration corpus for the imatrix (see --calib below), or
#      pass --skip-imatrix to build only the non-IQ (K-quant) levels.
#
# Usage:
#   export QEVAL_MODEL_ROOT=/path/to/models
#   ./infra/llama_cpp/produce_controlled_gguf.sh \
#       --backend cuda \
#       --calib datasets/calibration/qeval_imatrix_calib.txt
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENDOR_DIR="${REPO_ROOT}/.vendor/llama.cpp"

BACKEND="cuda"
CALIB=""
SKIP_IMATRIX=0
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --calib) CALIB="$2"; shift 2 ;;
    --skip-imatrix) SKIP_IMATRIX=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

BUILD_DIR="${VENDOR_DIR}/build-${BACKEND}"
CONVERT_PY="${VENDOR_DIR}/convert_hf_to_gguf.py"
QUANTIZE_BIN="${BUILD_DIR}/bin/llama-quantize"
IMATRIX_BIN="${BUILD_DIR}/bin/llama-imatrix"

# Defaults to the repo's gitignored models/ dir (matches qeval's model_root()).
QEVAL_MODEL_ROOT="${QEVAL_MODEL_ROOT:-${REPO_ROOT}/models}"
SRC_DIR="${QEVAL_MODEL_ROOT}/qwen36-27b-bf16"
OUT_ROOT="${QEVAL_MODEL_ROOT}"

# --- fail closed on missing prerequisites ---------------------------------- #
[ -f "${CONVERT_PY}" ] || { echo "missing ${CONVERT_PY} — run build_${BACKEND}.sh first" >&2; exit 1; }
[ -x "${QUANTIZE_BIN}" ] || { echo "missing ${QUANTIZE_BIN} — run build_${BACKEND}.sh first" >&2; exit 1; }
[ -d "${SRC_DIR}" ] || { echo "missing BF16 checkpoint at ${SRC_DIR}" >&2; exit 1; }

sha() { command -v sha256sum >/dev/null && sha256sum "$1" | awk '{print $1}' || shasum -a 256 "$1" | awk '{print $1}'; }
report() { echo "  -> $(basename "$1")  size=$(wc -c <"$1")  sha256=$(sha "$1")"; }

# --- 1. BF16 GGUF (root of the controlled track) --------------------------- #
BF16_GGUF="${OUT_ROOT}/qwen36-27b-gguf-bf16/Qwen3.6-27B-BF16.gguf"
mkdir -p "$(dirname "${BF16_GGUF}")"
echo "== converting BF16 safetensors -> BF16 GGUF"
python "${CONVERT_PY}" "${SRC_DIR}" --outtype bf16 --outfile "${BF16_GGUF}"
report "${BF16_GGUF}"

# --- 2. importance matrix (shared across all IQ/K levels, §4.1) ------------ #
IMATRIX="${OUT_ROOT}/qwen36-27b-gguf-bf16/imatrix.dat"
if [ "${SKIP_IMATRIX}" -eq 0 ]; then
  [ -n "${CALIB}" ] || { echo "provide --calib <corpus.txt> or pass --skip-imatrix" >&2; exit 1; }
  [ -f "${REPO_ROOT}/${CALIB}" ] || [ -f "${CALIB}" ] || { echo "calibration corpus not found: ${CALIB}" >&2; exit 1; }
  [ -x "${IMATRIX_BIN}" ] || { echo "missing ${IMATRIX_BIN}" >&2; exit 1; }
  echo "== computing importance matrix from ${CALIB}"
  "${IMATRIX_BIN}" -m "${BF16_GGUF}" -f "${CALIB}" -o "${IMATRIX}"
  report "${IMATRIX}"
fi

# --- 3. quant ladder (matches the frozen configs/models manifests) --------- #
# name  -> manifest id / output subdir / whether it needs the imatrix
LEVELS=(
  "Q8_0:qwen36-27b-gguf-q8-0:0"
  "Q6_K:qwen36-27b-gguf-q6-k:0"
  "Q5_K_M:qwen36-27b-gguf-q5-k-m:0"
  "Q4_K_M:qwen36-27b-gguf-q4-k-m:1"
  "IQ4_XS:qwen36-27b-gguf-iq4-xs:1"
  "Q3_K_M:qwen36-27b-gguf-q3-k-m:1"
  "IQ3_XS:qwen36-27b-gguf-iq3-xs:1"
  "IQ2_M:qwen36-27b-gguf-iq2-m:1"
)

echo "== quantizing ladder"
for entry in "${LEVELS[@]}"; do
  IFS=":" read -r QUANT SUBDIR NEEDS_IMAT <<<"${entry}"
  if [ "${NEEDS_IMAT}" -eq 1 ] && [ "${SKIP_IMATRIX}" -eq 1 ]; then
    echo "  (skipping ${QUANT} — needs imatrix, which was skipped)"
    continue
  fi
  OUT="${OUT_ROOT}/${SUBDIR}/Qwen3.6-27B-${QUANT}.gguf"
  mkdir -p "$(dirname "${OUT}")"
  echo "== ${QUANT}"
  if [ "${NEEDS_IMAT}" -eq 1 ]; then
    "${QUANTIZE_BIN}" --imatrix "${IMATRIX}" "${BF16_GGUF}" "${OUT}" "${QUANT}"
  else
    "${QUANTIZE_BIN}" "${BF16_GGUF}" "${OUT}" "${QUANT}"
  fi
  report "${OUT}"
done

echo
echo "Done. Record each printed sha256/size in the matching"
echo "configs/models/qwen36-27b-gguf-*.yaml manifest, then run:"
echo "  uv run qeval model verify --config configs/models/qwen36-27b-gguf-<level>.yaml"
echo "NOTE: locally-built files will NOT match the community (bartowski) LFS oids"
echo "currently frozen in those manifests — the controlled track has its own hashes."
