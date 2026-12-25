#!/usr/bin/env bash
# Reproducible x86_64-sm120f release bundler for VeloEngine (v0.9.0+).
#
# Builds (or packages an existing) clean x86_64-sm120f binary with:
#   - Static libcudart_static.a (zero libcudart.so.13 NEEDED entry)
#   - Bundled unmodified libcublas.so.13 + libcublasLt.so.13 under lib/
#   - RUNPATH = $ORIGIN/../lib:$ORIGIN/lib:/usr/local/cuda/lib64
#   - Verified GLIBC floor <= 2.35 (build inside Ubuntu 22.04 + CUDA 13.0 + rustc 1.100.1)
#   - Verified zero build-host paths in binary strings
#
# Usage:
#   # 1. Inside an Ubuntu 22.04 + CUDA 13.0 + rustc 1.100.1 container (recommended):
#   scripts/build_x86_release.sh v0.9.0 --build
#
#   # 2. Package an already-built binary:
#   scripts/build_x86_release.sh v0.9.0 --binary target/release/velo_inference
#
#   # 3. Print the Docker build command for Ubuntu 22.04 (glibc 2.35):
#   scripts/build_x86_release.sh v0.9.0 --print-docker

set -euo pipefail

TAG="${1:-v0.9.0}"
MODE="${2:---build}"
BIN_ARG="${3:-target/release/velo_inference}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
OUT_DIR="${OUT_DIR:-dist/releases/${TAG}}"
RUST_PIN="${RUST_PIN:-1.100.1}"

if [[ "$MODE" == "--print-docker" ]]; then
  cat <<EOF
docker run --rm --platform linux/amd64 -v "\$PWD:/src" -w /src \\
  nvidia/cuda:13.0.0-devel-ubuntu22.04 bash -lc '
    set -euo pipefail
    apt-get update && apt-get install -y --no-install-recommends curl ca-certificates pkg-config build-essential
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --default-toolchain ${RUST_PIN} --profile minimal
    source "\$HOME/.cargo/env"
    scripts/build_x86_release.sh ${TAG} --build
  '
EOF
  exit 0
fi

if [[ "$(uname -m)" != "x86_64" ]]; then
  echo "ERROR: must run on x86_64 (detected $(uname -m)). Use --print-docker for Ubuntu 22.04 container build." >&2
  exit 2
fi

export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="${CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS:--C target-cpu=x86-64-v3}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -x "$REPO_ROOT/scripts/rustc_remap.sh" && -z "${RUSTC_WRAPPER:-}" ]]; then
  export RUSTC_WRAPPER="$REPO_ROOT/scripts/rustc_remap.sh"
fi

if [[ "$MODE" == "--build" ]]; then
  echo ":: Building x86_64-sm120f release binary ($(rustc --version), CUDA_HOME=${CUDA_HOME})..."
  cargo build --release --no-default-features --bin velo_inference
  BIN_PATH="target/release/velo_inference"
elif [[ "$MODE" == "--binary" ]]; then
  BIN_PATH="$BIN_ARG"
else
  echo "Usage: $0 <tag> [--build | --binary <path> | --print-docker]" >&2
  exit 2
fi

[[ -f "$BIN_PATH" ]] || { echo "ERROR: binary not found: $BIN_PATH" >&2; exit 2; }

echo ":: Running ELF portability audits on ${BIN_PATH}..."
NEEDED="$(readelf -d "$BIN_PATH")"
if printf "%s\n" "$NEEDED" | grep -q 'NEEDED.*libcudart\.so'; then
  echo "ERROR: binary dynamically links libcudart.so — expected static libcudart_static.a!" >&2
  exit 1
fi
if ! printf "%s\n" "$NEEDED" | grep -q 'RUNPATH.*\$ORIGIN/\.\./lib'; then
  echo "ERROR: binary missing \$ORIGIN/../lib in RUNPATH!" >&2
  exit 1
fi
MAX_GLIBC="$(readelf -V "$BIN_PATH" | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -Vu | tail -n 1 || true)"
echo "   max GLIBC symbol: ${MAX_GLIBC:-none}"
if [[ -n "$MAX_GLIBC" ]]; then
  HIGHER="$(printf "%s\nGLIBC_2.35\n" "$MAX_GLIBC" | sort -Vu | tail -n 1)"
  if [[ "$HIGHER" != "GLIBC_2.35" && "${ALLOW_NEW_GLIBC:-0}" != "1" ]]; then
    echo "ERROR: binary requires ${MAX_GLIBC} (> GLIBC_2.35). Build in Ubuntu 22.04 container (see --print-docker), or set ALLOW_NEW_GLIBC=1 for dev packaging." >&2
    exit 1
  fi
fi

LEAKS="$(strings -a "$BIN_PATH" | grep -cE '/home/|192\.168\.|/wt/' || true)"
if [[ "$LEAKS" -gt 0 && "${ALLOW_HOST_PATHS:-0}" != "1" ]]; then
  echo "ERROR: found ${LEAKS} build-host path strings in binary (enable scripts/rustc_remap.sh or set ALLOW_HOST_PATHS=1 for dev packaging)." >&2
  exit 1
fi

CUBLAS_SO="$(readlink -f "${CUDA_HOME}/lib64/libcublas.so.13")"
CUBLASLT_SO="$(readlink -f "${CUDA_HOME}/lib64/libcublasLt.so.13")"
[[ -f "$CUBLAS_SO" && -f "$CUBLASLT_SO" ]] || {
  echo "ERROR: missing libcublas.so.13 / libcublasLt.so.13 under ${CUDA_HOME}/lib64" >&2
  exit 1
}

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/veloengine/bin" "$STAGE/veloengine/lib" "$STAGE/veloengine/scripts" "$OUT_DIR"

install -m 0755 "$BIN_PATH" "$STAGE/veloengine/bin/velo_inference"
install -m 0644 "$CUBLAS_SO" "$STAGE/veloengine/lib/libcublas.so.13"
install -m 0644 "$CUBLASLT_SO" "$STAGE/veloengine/lib/libcublasLt.so.13"
for s in scripts/run_tp_node.sh scripts/run_tp_server.sh; do
  [[ -f "$s" ]] && install -m 0755 "$s" "$STAGE/veloengine/$s"
done
[[ -f THIRD_PARTY_NOTICES.txt ]] && install -m 0644 THIRD_PARTY_NOTICES.txt "$STAGE/veloengine/THIRD_PARTY_NOTICES.txt"

TARBALL="veloengine-${TAG}-linux-x86_64-sm120f.tar.gz"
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
