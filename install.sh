#!/bin/sh
# VeloEngine cross-platform blank-slate one-line installer (v0.9.0+)
#
# Installs VeloEngine for:
#   - Linux aarch64 (NVIDIA GB10 / DGX Spark, sm_121)
#   - Linux x86_64  (NVIDIA RTX Blackwell / RTX PRO Blackwell, sm_120 — PREVIEW)
#
# Unified layout across all supported platforms:
#   ~/.local/share/veloengine/releases/<tag>/{bin/velo_inference, [lib/], scripts/, THIRD_PARTY_NOTICES.txt}
#   ~/.local/share/veloengine/current -> releases/<tag>   (atomic symlink flip)
#   ~/.local/share/veloengine/prev    -> releases/<prev>  (rollback target; older releases auto-pruned)
#   ~/.local/bin/velo_inference       -> ~/.local/share/veloengine/current/bin/velo_inference
#
# Install:
#   curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh

set -eu

REPO="sf-stav/VeloEngine"
BIN="velo_inference"
LEGACY_BIN="gb10_inference"
DEST="${HOME}/.local/bin"
SHARE="${XDG_DATA_HOME:-${HOME}/.local/share}/veloengine"

# ---------- ANSI colors (disabled when not a TTY) ----------
if [ -t 1 ]; then
  C_B="\033[1m"; C_G="\033[32m"; C_Y="\033[33m"; C_R="\033[31m"; C_C="\033[36m"; C_D="\033[2m"; C_0="\033[0m"
else
  C_B=""; C_G=""; C_Y=""; C_R=""; C_C=""; C_D=""; C_0=""
fi

say()  { printf "%b\n" "$*"; }
err()  { printf "%b\n" "${C_R}error:${C_0} $*" >&2; exit 1; }
step() { printf "%b\n" "${C_C}::${C_0} $*"; }

# ---------- OS & architecture guard ----------
RAW_OS="$(uname -s)"
case "$RAW_OS" in
  Linux) OS="linux" ;;
  *)
    err "unsupported operating system '${RAW_OS}'. VeloEngine requires Linux (aarch64 NVIDIA GB10 / DGX Spark, or x86_64 NVIDIA RTX Blackwell sm_120 PREVIEW)."
    ;;
esac

RAW_ARCH="$(uname -m)"
case "$RAW_ARCH" in
  aarch64|arm64) ARCH="aarch64" ;;
  x86_64|amd64)  ARCH="x86_64" ;;
  *)
    err "unsupported architecture '${RAW_ARCH}'. VeloEngine supports Linux aarch64 (NVIDIA GB10 / DGX Spark) and Linux x86_64 (NVIDIA RTX Blackwell sm_120 PREVIEW)."
    ;;
esac

say ""
if [ "$ARCH" = "aarch64" ]; then
  say "${C_B}VeloEngine installer${C_0} ${C_D}(Linux aarch64 — NVIDIA GB10 / DGX Spark)${C_0}"
else
  say "${C_B}VeloEngine installer${C_0} ${C_Y}[PREVIEW - BETA]${C_0} ${C_D}(Linux x86_64 — NVIDIA RTX / RTX PRO Blackwell sm_120)${C_0}"
fi
say ""

if [ "$ARCH" = "aarch64" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | grep -qi 'GB10'; then
    GPU_OK=1
  else
    say "${C_Y}note:${C_0} could not confirm an NVIDIA GB10 GPU on this box (nvidia-smi missing or no GB10 found)."
    say "      The aarch64 build targets NVIDIA GB10 (DGX Spark) hardware."
    printf "%b" "continue anyway? [y/N] "
    read -r ANSWER
    case "$ANSWER" in y|Y|yes|YES) ;; *) say "aborted (nothing was installed)"; exit 1 ;; esac
  fi
else
  # x86_64 PREVIEW: verify Blackwell sm_120 (compute_cap 12.0) and NVIDIA driver >= 580
  GPU_OK=0
  DRV_OK=0
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true)
    if printf "%s\n" "$GPU_INFO" | grep -q ', *12\.0,'; then
      GPU_OK=1
    fi
    DRV_VER=$(printf "%s\n" "$GPU_INFO" | head -1 | awk -F',' '{gsub(/ /,"",$3); print $3}')
    DRV_MAJ=$(printf "%s" "$DRV_VER" | awk -F'.' '{print $1}')
    case "$DRV_MAJ" in
      ''|*[!0-9]*) DRV_OK=0 ;;
      *) if [ "$DRV_MAJ" -ge 580 ]; then DRV_OK=1; fi ;;
    esac
  else
    GPU_INFO=""
    DRV_VER=""
  fi
  if [ "$GPU_OK" -ne 1 ]; then
    say "${C_Y}note:${C_0} could not confirm an NVIDIA RTX Blackwell (compute_cap 12.0 / sm_120) GPU."
    if [ -n "$GPU_INFO" ]; then
      say "      detected: $(printf "%s\n" "$GPU_INFO" | head -1)"
    fi
    say "      VeloEngine x86_64 PREVIEW supports ONLY NVIDIA RTX / RTX PRO Blackwell GPUs"
    say "      (RTX 5060/5070/5070 Ti/5080/5090, RTX PRO 4000/4500/5000/6000 Blackwell)."
    say "      Ada (RTX 40-series), Hopper (H100), and Ampere GPUs are NOT supported."
    printf "%b" "continue anyway? [y/N] "
    read -r ANSWER
    case "$ANSWER" in y|Y|yes|YES) ;; *) say "aborted (nothing was installed)"; exit 1 ;; esac
  fi
  if [ "$DRV_OK" -ne 1 ]; then
    say "${C_Y}warning:${C_0} detected NVIDIA driver '${DRV_VER:-unknown}'. VeloEngine x86_64 requires"
    say "         NVIDIA driver R580 or newer (CUDA 13 driver API compatibility)."
    printf "%b" "continue anyway? [y/N] "
    read -r ANSWER
    case "$ANSWER" in y|Y|yes|YES) ;; *) say "aborted (nothing was installed)"; exit 1 ;; esac
  fi
fi

# ---------- tools ----------
FETCH=""
if command -v curl >/dev/null 2>&1; then FETCH="curl -fsSL"
elif command -v wget >/dev/null 2>&1; then FETCH="wget -qO-"
else err "need curl or wget to download the release."; fi
fetch_stdout() { $FETCH "$1"; }
fetch_to() {
  if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$1" "$2"
  else wget -qO "$1" "$2"; fi
}
command -v tar >/dev/null 2>&1 || err "need tar to unpack the release."
command -v sha256sum >/dev/null 2>&1 || err "need sha256sum to verify the release."

# ---------- latest release ----------
step "looking up the latest release…"
TAG=$( fetch_stdout "https://api.github.com/repos/${REPO}/releases/latest" \
       | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1 )
[ -n "$TAG" ] || err "could not determine the latest release (network or GitHub API limit? try again shortly)."
say "  latest release: ${C_B}${TAG}${C_0}"

# ---------- download + mandatory sha256 verify ----------
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
TARBALL=""
if [ "$ARCH" = "aarch64" ]; then
  CANDS="veloengine-${TAG}-${OS}-aarch64-sm121.tar.gz veloengine-${TAG}-${OS}-aarch64-sm120f.tar.gz"
else
  CANDS="veloengine-${TAG}-${OS}-x86_64-sm120f.tar.gz"
fi
for cand in $CANDS; do
  step "downloading ${cand}…"
  if fetch_to "$TMP/$cand" "https://github.com/${REPO}/releases/download/${TAG}/${cand}"; then
    TARBALL="$cand"
    break
  fi
done
[ -n "$TARBALL" ] || err "could not download a release tarball for ${TAG} (${OS}/${ARCH})."

if ! fetch_to "$TMP/SHA256SUMS" "https://github.com/${REPO}/releases/download/${TAG}/SHA256SUMS"; then
  if ! fetch_to "$TMP/SHA256SUMS" "https://github.com/${REPO}/releases/download/${TAG}/SHA256SUMS.txt"; then
    err "could not download SHA256SUMS for ${TAG}; refusing unverified installation."
  fi
fi

step "verifying sha256…"
SUM_LINE=$(awk -v f="$TARBALL" '{n=$2; sub(/^\*/,"",n); sub(/^.*\//,"",n); if (n==f) {print $1; exit}}' "$TMP/SHA256SUMS")
[ -n "$SUM_LINE" ] || err "checksum line for ${TARBALL} not found in SHA256SUMS."
( cd "$TMP" && printf "%s  %s\n" "$SUM_LINE" "$TARBALL" | sha256sum -c - >/dev/null ) \
  || err "sha256 mismatch — the download is corrupt. Re-run the installer."
say "  ${C_G}checksum ok${C_0}"

# ---------- unpack & stage unified versioned bundle ----------
step "unpacking ${TARBALL}…"
mkdir -p "$DEST" "${SHARE}/releases"
tar -xzf "$TMP/$TARBALL" -C "$TMP"
BINPATH=$( find "$TMP" -type f -name "$BIN" | head -1 )
[ -n "$BINPATH" ] || err "the release tarball does not contain a '${BIN}' binary — please report this."

LIBDIR=$( find "$TMP" -type d -name "lib" | while read -r d; do
  if ls "$d"/*.so* >/dev/null 2>&1; then printf "%s\n" "$d"; break; fi
done )

REL_DIR="${SHARE}/releases/${TAG}"
STAGE_DIR="${SHARE}/releases/${TAG}.tmp.$$"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR/bin"
install -m 0755 "$BINPATH" "$STAGE_DIR/bin/$BIN"

if [ -n "$LIBDIR" ]; then
  mkdir -p "$STAGE_DIR/lib"
  cp -a "$LIBDIR"/. "$STAGE_DIR/lib/"
  PKG_ROOT=$(dirname "$LIBDIR")
else
  BIN_PARENT=$(dirname "$BINPATH")
  if [ "$(basename "$BIN_PARENT")" = "bin" ]; then
    PKG_ROOT=$(dirname "$BIN_PARENT")
  else
    PKG_ROOT="$BIN_PARENT"
  fi
fi

if [ -d "$PKG_ROOT/scripts" ]; then
  cp -a "$PKG_ROOT/scripts" "$STAGE_DIR/scripts"
else
  for s in run_tp_node.sh run_tp_server.sh; do
    if [ -f "$PKG_ROOT/$s" ]; then
      mkdir -p "$STAGE_DIR/scripts"
      install -m 0755 "$PKG_ROOT/$s" "$STAGE_DIR/scripts/$s"
    fi
  done
fi
if [ -f "$PKG_ROOT/THIRD_PARTY_NOTICES.txt" ]; then
  cp -a "$PKG_ROOT/THIRD_PARTY_NOTICES.txt" "$STAGE_DIR/THIRD_PARTY_NOTICES.txt"
fi

# ---------- pre-activation linkage smoke check ----------
step "verifying runtime linkage…"
if ! VERSION=$("$STAGE_DIR/bin/$BIN" --version 2>&1 | head -1); then
  rm -rf "$STAGE_DIR"
  say ""
  err "'${BIN} --version' failed to launch (${VERSION}). Check that your system has glibc >= 2.35 and NVIDIA driver R580+ (libcuda.so.1)."
fi

# ---------- atomic activation + rollback symlink + old-release prune ----------
step "installing release bundle to ${REL_DIR}…"
OLD_TARGET=""
if [ -L "${SHARE}/current" ]; then
  OLD_TARGET=$(readlink -f "${SHARE}/current" 2>/dev/null || readlink "${SHARE}/current" || true)
fi
if [ -d "$REL_DIR" ] && [ "$OLD_TARGET" != "$REL_DIR" ]; then
  rm -rf "$REL_DIR"
fi
rm -rf "$REL_DIR"
mv "$STAGE_DIR" "$REL_DIR"

if [ -n "$OLD_TARGET" ] && [ "$OLD_TARGET" != "$REL_DIR" ] && [ -d "$OLD_TARGET" ]; then
  ln -sfn "$OLD_TARGET" "${SHARE}/.prev.tmp.$$"
  mv -T "${SHARE}/.prev.tmp.$$" "${SHARE}/prev"
fi
ln -sfn "$REL_DIR" "${SHARE}/.current.tmp.$$"
mv -T "${SHARE}/.current.tmp.$$" "${SHARE}/current"

# Point ~/.local/bin/velo_inference -> ~/.local/share/veloengine/current/bin/velo_inference
ln -sfn "${SHARE}/current/bin/$BIN" "$DEST/.${BIN}.tmp.$$"
mv -T "$DEST/.${BIN}.tmp.$$" "$DEST/$BIN"

# Prune any older release directories beyond `current` and `prev`
PREV_TARGET=""
if [ -L "${SHARE}/prev" ]; then
  PREV_TARGET=$(readlink -f "${SHARE}/prev" 2>/dev/null || readlink "${SHARE}/prev" || true)
fi
CUR_TARGET=$(readlink -f "${SHARE}/current" 2>/dev/null || printf "%s" "$REL_DIR")
for d in "${SHARE}/releases"/*; do
  [ -d "$d" ] || continue
  D_CANON=$(readlink -f "$d" 2>/dev/null || printf "%s" "$d")
  if [ "$D_CANON" != "$CUR_TARGET" ] && [ "$D_CANON" != "$PREV_TARGET" ]; then
    rm -rf "$d"
  fi
done

say ""
say "${C_G}${C_B}installed:${C_0} ${DEST}/${BIN} -> ${REL_DIR}/bin/${BIN}  ${C_D}($VERSION)${C_0}"

if [ -e "$DEST/$LEGACY_BIN" ]; then
  say "${C_Y}note:${C_0} legacy pre-v0.9.0 binary ${DEST}/${LEGACY_BIN} is still on disk and is no longer used."
  say "      Remove it cleanly with: ${C_C}rm -f ${DEST}/${LEGACY_BIN}${C_0}"
fi

case "$VERSION" in
  *"uncommitted changes"*|*"-dev"*)
    say ""
    say "${C_R}${C_B}warning:${C_0} this release was built from an uncommitted tree."
    say "         Re-run this installer when the next clean release is out:"
    say "         ${C_C}curl -fsSL https://raw.githubusercontent.com/${REPO}/main/install.sh | sh${C_0}"
    ;;
esac

case ":$PATH:" in
  *":$DEST:"*) PATH_OK=1 ;;
  *) PATH_OK=0 ;;
esac
[ "$PATH_OK" = 1 ] || say "${C_Y}note:${C_0} ${DEST} is not on your PATH. Add it with:"
[ "$PATH_OK" = 1 ] || say "      ${C_C}echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.bashrc && source ~/.bashrc${C_0}"
say ""
if [ "$ARCH" = "aarch64" ]; then
  say "${C_B}Quick start${C_0} ${C_D}(DGX Spark / GB10 TP=1, Qwen4-35B-A3B VeloQ2):${C_0}"
  say ""
  say "  ${C_C}hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw${C_0}"
  say "  ${C_C}hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4${C_0}"
  say "  ${C_C}velo_inference --server --model-dir doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw --draft-dir doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 --port 9000${C_0}"
else
  say "${C_B}Quick start${C_0} ${C_D}(RTX Blackwell PREVIEW, 32 GB+ VRAM):${C_0}"
  say ""
  say "  ${C_C}hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw${C_0}"
  say "  ${C_C}hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4${C_0}"
  say "  ${C_C}velo_inference --server --model-dir doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw --draft-dir doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 --ple-offload auto --kv-pool lazy --port 9000${C_0}"
fi
say ""
say "${C_B}Self-update:${C_0} run ${C_C}velo_inference --update${C_0} to upgrade cleanly (install the same version on every TP node)."
say ""
