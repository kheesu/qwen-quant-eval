# llama.cpp engine infrastructure

## Dependencies

- CMake and a C/C++ compiler (both backends).
- CUDA backend: an NVIDIA CUDA toolkit (`nvcc` on `PATH`) plus a working driver.
- Metal backend: macOS on Apple Silicon with Xcode command line tools.

## Installation / version pinning

The upstream source is never vendored into this repository's git history. It
lives in the gitignored `.vendor/llama.cpp/`, cloned and pinned by
`source.lock.yaml`. To move to a newer commit:

1. Pick a new commit and update `source.lock.yaml` (`commit:`, `validated_at:`).
2. Re-run `build_cuda.sh` / `build_metal.sh` — they refuse to build unless the
   checked-out commit matches the lock file exactly, and refuse to build from
   a dirty working tree.
3. Diff the new `build_manifest.json` against the previous one to confirm
   which binaries changed.

**Current status:** `source.lock.yaml` pins `635cdd5fcc5bdeb8ec2e108bb2a40acf62d9039b`,
the tip of `ggml-org/llama.cpp@master` as of 2026-07-17 (resolved via
`git ls-remote`, not built). Neither backend has actually been built from this
commit — the machine that authored this lock file had no `nvcc` and is not
macOS. Run the appropriate script on real target hardware and commit the
resulting `build_manifest.json` alongside an updated `validated_at`.

## Build / container commands

```bash
./infra/llama_cpp/build_cuda.sh    # DGX Spark
./infra/llama_cpp/build_metal.sh   # Mac Studio
```

Both scripts are idempotent: re-running them re-fetches the pinned commit,
re-verifies it, and rebuilds. Output binaries land in
`.vendor/llama.cpp/build-{cuda,metal}/bin/`.

## Producing the controlled GGUF track (project map §4.1)

`produce_controlled_gguf.sh` builds the **causal weight-quantization
experiment's** files from one BF16 source, one toolchain, and one importance
matrix — BF16 safetensors → BF16 GGUF → the full quant ladder
(Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M, IQ3_XS, IQ2_M), matching the
`configs/models/qwen36-27b-gguf-*.yaml` manifests. This is distinct from the
*community* GGUF track (§4.2), whose files are downloaded and whose hashes are
the bartowski LFS oids currently frozen in those manifests.

```bash
export QEVAL_MODEL_ROOT=/path/to/models        # holds qwen36-27b-bf16/ (safetensors)
./infra/llama_cpp/build_cuda.sh                # or build_metal.sh, first
./infra/llama_cpp/produce_controlled_gguf.sh \
    --backend cuda \
    --calib datasets/calibration/qeval_imatrix_calib.txt
```

It is fail-closed: it refuses to run without the built binaries, the BF16
checkpoint, and (for the IQ levels) a calibration corpus for the imatrix
(`--skip-imatrix` builds only the K-quant levels). After writing each file it
prints the `sha256`/size to record in the matching manifest; then
`qeval model verify` can check it. **Locally-built files will not match the
frozen community oids** — the controlled track has its own hashes, so record
them into controlled-track manifests, not over the community ones.

## Health checks

Once built, launch the server manually to confirm it serves before wiring up
managed launch:

```bash
.vendor/llama.cpp/build-cuda/bin/llama-server \
  --model "$QEVAL_MODEL_ROOT/qwen36-27b-q4_k_m.gguf" --host 127.0.0.1 --port 8080
curl -sf http://127.0.0.1:8080/health
uv run qeval engine health --config configs/engines/llama_cpp_cuda.yaml
```

## Known limitations

- No CUDA architecture (`-DCMAKE_CUDA_ARCHITECTURES=...`) is hard-coded — the
  scripts let CMake auto-detect, per spec section 10.2 ("do not hard-code a
  CUDA architecture until the DGX hardware has been detected and the build has
  been validated"). If auto-detection fails on Spark's GB10, this will need an
  explicit architecture flag added to `build_cuda.sh`.
- Managed launch (`engine.launch_managed: true`) starts `llama-server` as a
  plain subprocess and redirects its stdout/stderr into the run directory; it
  does not sandbox or resource-limit the process beyond what the OS does by
  default.

## Provenance capture

`qeval run` records the resolved `launch_command`, the live `/props` response,
and (when supplied in the engine config) the `source_commit` into
`engine.json`. It does not automatically cross-check that `source_commit`
against the currently-checked-out `.vendor/llama.cpp` commit — keep
`configs/engines/*.yaml`'s `source_commit` in sync with `source.lock.yaml`
and the actual `build_manifest.json` by hand for now.
