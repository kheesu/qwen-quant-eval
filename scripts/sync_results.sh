#!/usr/bin/env bash
# Sync raw results (runs/ + reports/) between machines through the `results`
# orphan branch on origin.
#
#   ./scripts/sync_results.sh push   # pack new local results, commit, push
#   ./scripts/sync_results.sh pull   # fetch and unpack results missing locally
#
# Why a separate orphan branch with per-run tar.zst archives, instead of
# committing runs/ on main:
#   - several telemetry.jsonl files exceed GitHub's hard 100 MB blob limit;
#     zstd brings each run archive well under it (~20x on JSONL traces),
#   - main stays small — the branch shares no history with it, and a
#     `git clone --single-branch` never downloads the archives,
#   - run dirs are immutable once written (see .gitignore), so one archive
#     per run, added once and never rewritten, is the natural unit.
#
# Branch layout:
#   runs/<run_id>.tar.zst    one per run dir — immutable, packed exactly once
#   runs/<name>.json         top-level campaign manifests, stored raw
#   mutable/<dir>.tar.zst    setup-logs, campaign-logs, probes, reports —
#                            repacked whenever local files are newer
#
# Pull never overwrites an existing run dir. Mutable archives are extracted
# with --keep-newer-files, so a machine that also writes logs keeps its own
# newer copies.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO}"

BRANCH="results"
WT="${REPO}/.results_sync"          # git worktree for the results branch (gitignored)
MUTABLE_DIRS=(setup-logs campaign-logs probes invalidated)   # under runs/, grow over time (invalidated: quarantined runs + aborted logs, see runs/invalidated/README.md)
QUIESCENT_MIN=60                    # a run dir touched more recently is assumed live
ZSTD_ARGS="zstd -T0 -8"

usage() { echo "usage: $0 push|pull" >&2; exit 2; }
[ "$#" -eq 1 ] || usage
cmd="$1"

command -v zstd >/dev/null || { echo "zstd not found on PATH" >&2; exit 1; }

remote_branch_exists() { git ls-remote --exit-code --heads origin "${BRANCH}" >/dev/null 2>&1; }

ensure_worktree() {
  git fetch origin "+refs/heads/${BRANCH}:refs/remotes/origin/${BRANCH}" 2>/dev/null || true
  if ! git show-ref --verify --quiet "refs/heads/${BRANCH}"; then
    if git show-ref --verify --quiet "refs/remotes/origin/${BRANCH}"; then
      git branch --track "${BRANCH}" "origin/${BRANCH}"
    else
      # First ever sync: an orphan branch rooted at an empty tree, so it
      # shares no objects or history with main.
      local empty_tree commit
      empty_tree="$(git hash-object -t tree /dev/null)"
      commit="$(git commit-tree "${empty_tree}" -m "results: empty root")"
      git branch "${BRANCH}" "${commit}"
    fi
  fi
  if [ ! -d "${WT}" ]; then
    git worktree add "${WT}" "${BRANCH}"
  fi
  if remote_branch_exists; then
    git -C "${WT}" pull --ff-only origin "${BRANCH}"
  fi
  mkdir -p "${WT}/runs" "${WT}/mutable"
}

is_mutable() {
  local d="$1"
  for m in "${MUTABLE_DIRS[@]}"; do [ "$d" = "$m" ] && return 0; done
  return 1
}

# Newest-mtime guard: a run dir with recent writes may still be mid-run.
quiescent() { [ -z "$(find "$1" -type f -mmin "-${QUIESCENT_MIN}" -print -quit)" ]; }

pack_dir_if_newer() {  # $1 = source dir, $2 = archive path
  # "Newer" is measured against the archive's last COMMIT time, not its file
  # mtime: a freshly pulled worktree gives every archive today's mtime, which
  # hid every local log older than the pull (found 2026-10-14 — the final
  # boards' campaign logs were never pushed).
  local ref="$2" tmp=""
  if [ -e "$2" ]; then
    local ct; ct="$(git -C "${WT}" log -1 --format=%ct -- "${2#"${WT}"/}" 2>/dev/null || true)"
    if [ -n "${ct}" ]; then tmp="$(mktemp)"; touch -d "@${ct}" "${tmp}"; ref="${tmp}"; fi
  fi
  if [ ! -e "$2" ] || [ -n "$(find "$1" -type f -newer "${ref}" -print -quit)" ]; then
    tar -C "$(dirname "$1")" -I "${ZSTD_ARGS}" -cf "$2.tmp" "$(basename "$1")"
    mv "$2.tmp" "$2"
    echo "packed  $(basename "$2")"
  fi
  [ -n "${tmp}" ] && rm -f "${tmp}"
  return 0
}

do_push() {
  ensure_worktree
  local packed=0 skipped_live=0
  for dir in "${REPO}"/runs/*/; do
    local name; name="$(basename "${dir}")"
    is_mutable "${name}" && continue
    local archive="${WT}/runs/${name}.tar.zst"
    [ -e "${archive}" ] && continue          # runs are immutable: pack once
    if ! quiescent "${dir}"; then
      echo "skip (recently written, may be live): ${name}" >&2
      skipped_live=$((skipped_live + 1))
      continue
    fi
    tar -C "${REPO}/runs" -I "${ZSTD_ARGS}" -cf "${archive}.tmp" "${name}"
    mv "${archive}.tmp" "${archive}"
    echo "packed  runs/${name}"
    packed=$((packed + 1))
  done

  # Top-level campaign manifests: small JSON, stored raw so they stay greppable.
  find "${REPO}/runs" -maxdepth 1 -type f -name '*.json' -exec cp -p {} "${WT}/runs/" \;

  for m in "${MUTABLE_DIRS[@]}"; do
    [ -d "${REPO}/runs/${m}" ] && pack_dir_if_newer "${REPO}/runs/${m}" "${WT}/mutable/${m}.tar.zst"
  done
  [ -d "${REPO}/reports" ] && pack_dir_if_newer "${REPO}/reports" "${WT}/mutable/reports.tar.zst"

  git -C "${WT}" add -A
  if git -C "${WT}" diff --cached --quiet; then
    echo "nothing new to push (${skipped_live} run(s) skipped as possibly live)"
    return 0
  fi
  git -C "${WT}" commit -m "results: sync from $(hostname) — ${packed} new run(s)"
  git -C "${WT}" push origin "${BRANCH}"
  echo "pushed ${packed} new run archive(s); ${skipped_live} skipped as possibly live"
}

do_pull() {
  if ! remote_branch_exists && ! git show-ref --verify --quiet "refs/heads/${BRANCH}"; then
    echo "no '${BRANCH}' branch on origin — nothing has been published yet" >&2
    exit 1
  fi
  ensure_worktree
  local extracted=0
  for archive in "${WT}"/runs/*.tar.zst; do
    [ -e "${archive}" ] || continue
    local name; name="$(basename "${archive}" .tar.zst)"
    [ -d "${REPO}/runs/${name}" ] && continue   # never touch an existing run dir
    tar -C "${REPO}/runs" -I zstd -xf "${archive}"
    echo "extracted runs/${name}"
    extracted=$((extracted + 1))
  done

  # Manifests: copy only ones missing locally, never overwrite.
  for f in "${WT}"/runs/*.json; do
    [ -e "${f}" ] || continue
    [ -e "${REPO}/runs/$(basename "${f}")" ] || cp -p "${f}" "${REPO}/runs/"
  done

  # Mutable dirs: additive extract; files newer locally are kept.
  for archive in "${WT}"/mutable/*.tar.zst; do
    [ -e "${archive}" ] || continue
    local name target_parent
    name="$(basename "${archive}" .tar.zst)"
    if [ "${name}" = "reports" ]; then target_parent="${REPO}"; else target_parent="${REPO}/runs"; fi
    tar -C "${target_parent}" -I zstd --keep-newer-files -xf "${archive}" 2>/dev/null || true
  done

  echo "pulled: ${extracted} new run(s) extracted; mutable logs/reports merged additively"
}

case "${cmd}" in
  push) do_push ;;
  pull) do_pull ;;
  *) usage ;;
esac
