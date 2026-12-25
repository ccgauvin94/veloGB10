#!/usr/bin/env bash
# Reproducible aarch64-sm121 (NVIDIA GB10 / DGX Spark) release bundler for VeloEngine (v0.9.0+).
#
# Packages the unified cross-platform bundle structure:
#   veloengine/
#   ├── bin/velo_inference
#   ├── scripts/{run_tp_node.sh, run_tp_server.sh}
#   └── THIRD_PARTY_NOTICES.txt
# into `veloengine-<tag>-linux-aarch64-sm121.tar.gz` and updates `SHA256SUMS` + `SHA256SUMS.txt`.
#
# Usage:
#   scripts/build_aarch64_release.sh v0.9.0 --build
#   scripts/build_aarch64_release.sh v0.9.0 --binary target/release/velo_inference

set -euo pipefail

TAG="${1:-v0.9.0}"
MODE="${2:---build}"
BIN_ARG="${3:-target/release/velo_inference}"
OUT_DIR="${OUT_DIR:-dist/releases/${TAG}}"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "ERROR: must run on aarch64 (detected $(uname -m))." >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [[ "$MODE" == "--build" ]]; then
  if [[ -n "$(git status --porcelain)" && "${ALLOW_DIRTY_TREE:-0}" != "1" ]]; then
    echo "ERROR: working tree is dirty! Commit first so TUNE_GIT_DIRTY=0 (or set ALLOW_DIRTY_TREE=1 for dev packaging)." >&2
    exit 1
  fi
  if [[ -x "$REPO_ROOT/scripts/rustc_remap.sh" && -z "${RUSTC_WRAPPER:-}" ]]; then
    export RUSTC_WRAPPER="$REPO_ROOT/scripts/rustc_remap.sh"
  fi
  echo ":: Building aarch64-sm121 release binary ($(rustc --version))..."
  nice -n 10 cargo build --release --bin velo_inference -j 8
  python3 scripts/check_ptx_symbol_parity.py
  BIN_PATH="target/release/velo_inference"
elif [[ "$MODE" == "--binary" ]]; then
  BIN_PATH="$BIN_ARG"
else
  echo "Usage: $0 <tag> [--build | --binary <path>]" >&2
  exit 2
fi

[[ -f "$BIN_PATH" ]] || { echo "ERROR: binary not found: $BIN_PATH" >&2; exit 2; }

VER_OUT="$("$BIN_PATH" --version)"
echo "   version: ${VER_OUT}"
if [[ "$VER_OUT" == *"uncommitted changes"* || "$VER_OUT" == *"-dev"* ]]; then
  if [[ "${ALLOW_DIRTY_TREE:-0}" != "1" ]]; then
    echo "ERROR: binary carries dirty/dev marker ('${VER_OUT}') — commit cleanly before building!" >&2
    exit 1
  fi
fi

LEAKS="$(strings -a "$BIN_PATH" | grep -cE '/home/|192\.168\.|gx[0-9]+-|/wt/|projects/rust_infer' || true)"
if [[ "$LEAKS" -gt 0 && "${ALLOW_HOST_PATHS:-0}" != "1" ]]; then
  echo "ERROR: found ${LEAKS} build-host path strings in binary (enable scripts/rustc_remap.sh)!" >&2
  exit 1
fi

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/veloengine/bin" "$STAGE/veloengine/scripts" "$OUT_DIR"

install -m 0755 "$BIN_PATH" "$STAGE/veloengine/bin/velo_inference"
for s in scripts/run_tp_node.sh scripts/run_tp_server.sh; do
  [[ -f "$s" ]] && install -m 0755 "$s" "$STAGE/veloengine/$s"
done
[[ -f THIRD_PARTY_NOTICES.txt ]] && install -m 0644 THIRD_PARTY_NOTICES.txt "$STAGE/veloengine/THIRD_PARTY_NOTICES.txt"

TARBALL="veloengine-${TAG}-linux-aarch64-sm121.tar.gz"
echo ":: Packing ${OUT_DIR}/${TARBALL}..."
tar -czf "${OUT_DIR}/${TARBALL}" -C "$STAGE" veloengine
(
  cd "$OUT_DIR"
  touch SHA256SUMS
  grep -v " ${TARBALL}\$" SHA256SUMS > SHA256SUMS.tmp || true
  sha256sum "$TARBALL" >> SHA256SUMS.tmp
  mv SHA256SUMS.tmp SHA256SUMS
  cp SHA256SUMS SHA256SUMS.txt
)
echo ":: Done:"
ls -lh "${OUT_DIR}/${TARBALL}" "${OUT_DIR}/SHA256SUMS"
cat "${OUT_DIR}/SHA256SUMS"
