#!/usr/bin/env bash
# Cross-compile a portable x86_64-unknown-linux-gnu (glibc <= 2.35, CUDA 13 static cudart)
# release binary (and canonical `veloengine-<tag>-linux-x86_64-sm120f.tar.gz` bundle with
# unmodified libcublas*.so.13 + SHA256SUMS) directly from an aarch64 GB10 host using
# cargo-zigbuild + local x86_64 CUDA 13 sysroot.
#
# Usage:
#   scripts/cross_build_x86.sh                  # cross-build binary only
#   scripts/cross_build_x86.sh v0.9.0           # cross-build + package canonical release bundle in dist/releases/v0.9.0/
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_X86="${CUDA_X86_SYSROOT:-$HOME/.cache/cuda-13.0-x86_64}"
GLIBC_VER="${GLIBC_VER:-2.35}"
TARGET_DIR="${CARGO_X86_TARGET_DIR:-$REPO_ROOT/target_x86_cross}"
BUNDLE_TAG="${1:-}"

if [[ ! -f "$CUDA_X86/lib64/libcudart_static.a" || ! -f "$CUDA_X86/lib64/stubs/libcuda.so" ]]; then
  echo "ERROR: x86_64 CUDA 13 sysroot missing at $CUDA_X86" >&2
  echo "Expected libcudart_static.a and stubs/libcuda.so under $CUDA_X86/lib64" >&2
  exit 1
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export CUDA_HOME="$CUDA_X86"
export CUDA_ROOT="$CUDA_X86"
export CUDA_PATH="$CUDA_X86"
export CUDA_TOOLKIT_ROOT_DIR="$CUDA_X86"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS:--C target-cpu=x86-64-v3}"
# Strip build-host paths from panic strings when scripts/rustc_remap.sh is present
if [[ -x "$REPO_ROOT/scripts/rustc_remap.sh" && -z "${RUSTC_WRAPPER:-}" ]]; then
  export RUSTC_WRAPPER="$REPO_ROOT/scripts/rustc_remap.sh"
fi

cd "$REPO_ROOT"
cargo zigbuild --release --no-default-features \
  --target "x86_64-unknown-linux-gnu.${GLIBC_VER}" \
  --target-dir "$TARGET_DIR" \
  --bin velo_inference

BIN="$TARGET_DIR/x86_64-unknown-linux-gnu/release/velo_inference"
OUT_COPY="$REPO_ROOT/target/x86_64-unknown-linux-gnu/release/velo_inference"
mkdir -p "$(dirname "$OUT_COPY")"
cp -f "$BIN" "$OUT_COPY"

echo "=== Cross-compiled x86_64 binary ==="
file "$OUT_COPY"
NEEDED="$(readelf -d "$OUT_COPY")"
printf "%s\n" "$NEEDED" | grep -E "NEEDED|RPATH|RUNPATH"
MAX_GLIBC="$(readelf --version-info "$OUT_COPY" | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -Vu | tail -n 1 || true)"
echo "Max GLIBC symbol: ${MAX_GLIBC:-none}"
ls -lh "$OUT_COPY"

if printf "%s\n" "$NEEDED" | grep -q "libcudart\.so"; then
  echo "ERROR: unexpected dynamic libcudart.so dependency!" >&2
  exit 1
fi
if ! printf "%s\n" "$NEEDED" | grep -q 'RUNPATH.*\$ORIGIN/\.\./lib'; then
  echo "ERROR: binary missing \$ORIGIN/../lib in RUNPATH!" >&2
  exit 1
fi
if [[ -n "$MAX_GLIBC" ]]; then
  HIGHER="$(printf "%s\nGLIBC_2.35\n" "$MAX_GLIBC" | sort -Vu | tail -n 1)"
  if [[ "$HIGHER" != "GLIBC_2.35" && "${ALLOW_NEW_GLIBC:-0}" != "1" ]]; then
    echo "ERROR: binary requires ${MAX_GLIBC} (> GLIBC_2.35)!" >&2
    exit 1
  fi
fi

if [[ -n "$BUNDLE_TAG" ]]; then
  LEAKS="$(strings -a "$OUT_COPY" | grep -cE '/home/|192\.168\.|gx[0-9]+-|/wt/|projects/rust_infer' || true)"
  if [[ "$LEAKS" -gt 0 && "${ALLOW_HOST_PATHS:-0}" != "1" ]]; then
    echo "ERROR: found ${LEAKS} build-host path strings in binary (set ALLOW_HOST_PATHS=1 only for internal dev bundles)." >&2
    exit 1
  fi

  OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist/releases/${BUNDLE_TAG}}"
  STAGE="$(mktemp -d)"
  trap 'rm -rf "$STAGE"' EXIT
  mkdir -p "$STAGE/veloengine/bin" "$STAGE/veloengine/lib" "$STAGE/veloengine/scripts" "$OUT_DIR"

  install -m 0755 "$OUT_COPY" "$STAGE/veloengine/bin/velo_inference"
  install -m 0644 "$(readlink -f "$CUDA_X86/lib64/libcublas.so.13")" "$STAGE/veloengine/lib/libcublas.so.13"
  install -m 0644 "$(readlink -f "$CUDA_X86/lib64/libcublasLt.so.13")" "$STAGE/veloengine/lib/libcublasLt.so.13"
  for s in scripts/run_tp_node.sh scripts/run_tp_server.sh; do
    [[ -f "$REPO_ROOT/$s" ]] && install -m 0755 "$REPO_ROOT/$s" "$STAGE/veloengine/$s"
  done
  [[ -f "$REPO_ROOT/THIRD_PARTY_NOTICES.txt" ]] && install -m 0644 "$REPO_ROOT/THIRD_PARTY_NOTICES.txt" "$STAGE/veloengine/THIRD_PARTY_NOTICES.txt"

  TARBALL="veloengine-${BUNDLE_TAG}-linux-x86_64-sm120f.tar.gz"
  tar -czf "${OUT_DIR}/${TARBALL}" -C "$STAGE" veloengine
  (
    cd "$OUT_DIR"
    # Merge or update SHA256SUMS cleanly so aarch64 and x86_64 tarballs coexist in one SHA256SUMS file!
    touch SHA256SUMS
    grep -v " ${TARBALL}\$" SHA256SUMS > SHA256SUMS.tmp || true
    sha256sum "$TARBALL" >> SHA256SUMS.tmp
    mv SHA256SUMS.tmp SHA256SUMS
    cp SHA256SUMS SHA256SUMS.txt
  )
  echo "=== Canonical x86_64-sm120f release bundle ready ==="
  ls -lh "${OUT_DIR}/${TARBALL}" "${OUT_DIR}/SHA256SUMS"
  cat "${OUT_DIR}/SHA256SUMS"
fi
