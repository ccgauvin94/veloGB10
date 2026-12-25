# RELEASING.md — how VeloEngine public releases are cut (`v0.9.0+`)

**Rule: this public repository is updated ONLY from stable builds.** Development happens in the
private repo. When a stable build is cut there and is green on every gate, the curated file set
below is synced here, reviewed, committed (the commit message names the stable build), and pushed.
There are no WIP commits on this repo's `main`.

**Second rule: commit the clean release tree BEFORE baking release binaries (`TUNE_GIT_DIRTY=0`).**
`build.rs` embeds git cleanliness into `--version`; building on a dirty tree produces
`+ uncommitted changes` and causes `velo_inference --update` to reject the binary.

## What this repo contains — the curated set

- `Cargo.toml`, `Cargo.lock`, `build.rs`, `THIRD_PARTY_NOTICES.txt`, `install.sh`
- `src/` (all `*.rs` + `src/tq_consts/*.bin`) + `src/ptx/*.ptx` (all embedded Blackwell PTX modules)
- `kernels/` (**full recursive tree via `rsync -a --delete kernels/`**, including every
  `kernels/*/*.cuh` subdirectory header — never `cp kernels/*.cu` alone)
- `native/{net_shim.c,tp_doorbell.h}`
- `data/ep_deal/*.json`, `tests/fixtures/loop_detect_vectors.txt`, `tools/dsv41_ref/engram_layout_1017.json`
  (compile-time `include_str!` / `include_bytes!` inputs for `cargo build` and `cargo test --lib`)
- `benches/`
- `scripts/{convert_model.py, quantize_nvfp4.py, convert_loyal_gguf.py, derive_gdn4.sh, gate.py, profile.sh, run_tp_node.sh, run_tp_server.sh, check_ptx_symbol_parity.py, cross_build_x86.sh, build_x86_release.sh, build_aarch64_release.sh, rustc_remap.sh}`
- `.cargo/config.toml` (`[build] rustc-wrapper = "scripts/rustc_remap.sh"` so release binaries never
  embed build-host directory paths)
- `README.md`, `CHANGELOG.md`, `CREDITS.md`, `LICENSE`, `docs/`, `assets/`, `.gitignore`, this file

Deliberately **not** included: model weights or quantized packs (distributed via Hugging Face),
`target/`, lab-specific run presets, internal working notes, and **binaries** (which ship strictly
as GitHub Release assets).

## Cutting a source & dual-architecture binary release (`v0.9.0+` runbook)

1. Verify the stable build in the dev repo is green on every gate (`check_ptx_symbol_parity.py`,
   `parity_guards::`, `family_caps::`, `self_update::`, `logq::`, `opts::tests::`).
2. Sync the curated set from the dev repo root:

   ```bash
   PUB=/path/to/VeloEngine
   cp -f Cargo.toml Cargo.lock build.rs THIRD_PARTY_NOTICES.txt "$PUB/"
   rsync -a --delete --exclude='ptx/' src/ "$PUB/src/"
   rsync -a --delete src/ptx/ "$PUB/src/ptx/"
   rsync -a --delete kernels/ "$PUB/kernels/"
   rsync -a --delete benches/ "$PUB/benches/"
   mkdir -p "$PUB/native" "$PUB/data/ep_deal" "$PUB/tests/fixtures" "$PUB/tools/dsv41_ref"
   cp -f native/net_shim.c native/tp_doorbell.h "$PUB/native/"
   cp -f data/ep_deal/*.json "$PUB/data/ep_deal/"
   cp -f tests/fixtures/loop_detect_vectors.txt "$PUB/tests/fixtures/"
   cp -f tools/dsv41_ref/engram_layout_1017.json "$PUB/tools/dsv41_ref/"
   cp -f scripts/{convert_model.py,quantize_nvfp4.py,convert_loyal_gguf.py,derive_gdn4.sh,gate.py,profile.sh,run_tp_node.sh,run_tp_server.sh,check_ptx_symbol_parity.py,cross_build_x86.sh,build_x86_release.sh,build_aarch64_release.sh} "$PUB/scripts/"
   ```

3. **Scrub & PTX parity check before committing:**
   ```bash
   cd "$PUB"
   find "$PUB/src" -name '*.rs' -exec sed -i -E 's|/mnt/nas/(SSD|HDD)/models|/models|g' {} +
   ! grep -rnE "192\.168\.|/home/|/mnt/nas|gx[0-9]+-|/wt/" Cargo.toml build.rs install.sh README.md CHANGELOG.md src/ kernels/ native/ scripts/ docs/
   python3 scripts/check_ptx_symbol_parity.py
   ```
4. **Commit cleanly FIRST (`TUNE_GIT_DIRTY=0`):**
   ```bash
   git -C "$PUB" status && git -C "$PUB" diff --stat
   # Commit as `release: vX.Y.Z — <headline>` and tag `vX.Y.Z`
   ```

## Baking the Prebuilt Binary Releases (`aarch64-sm121` & Intel/AMD `x86_64-sm120f`)

Starting in `v0.9.0`, every GitHub Release ships **both** Blackwell architectures under a unified
bundle root (`veloengine/bin/velo_inference`, plus `veloengine/lib/libcublas*.so.13` on `x86_64`)
with a shared `SHA256SUMS` (+ `SHA256SUMS.txt`) and `PROVENANCE.txt`:

| Asset | Target Hardware | Contents & Linkage |
| :--- | :--- | :--- |
| `veloengine-vX.Y.Z-linux-aarch64-sm121.tar.gz` | **NVIDIA GB10 / DGX Spark** (`aarch64`, `sm_121a`) | `veloengine/{bin/velo_inference, scripts/*, THIRD_PARTY_NOTICES.txt}`; static `libcudart_static.a`, uses DGX OS CUDA 13 cuBLAS. |
| `veloengine-vX.Y.Z-linux-x86_64-sm120f.tar.gz` | **NVIDIA RTX / RTX PRO Blackwell (`PREVIEW - BETA`)** (`x86_64`, `sm_120f`) | `veloengine/{bin/velo_inference, lib/libcublas.so.13, lib/libcublasLt.so.13, scripts/*, THIRD_PARTY_NOTICES.txt}`; static `libcudart_static.a`, `RUNPATH=$ORIGIN/../lib:$ORIGIN/lib:/usr/local/cuda/lib64`, **`GLIBC <= 2.35`** (runs on Ubuntu 22.04+, Debian 12+, bare R580+ driver hosts, and CUDA 12.x containers with zero system CUDA 13 install). |

### 1. Bake `aarch64-sm121` (on the GB10 release host, clean git tree)

```bash
./scripts/build_aarch64_release.sh vX.Y.Z --build
```

### 2. Bake Intel / AMD `x86_64-sm120f` (two supported options)

- **Option A — Cross-bake directly on the `aarch64` GB10 release host (recommended):**
  Uses `cargo-zigbuild` (`--target x86_64-unknown-linux-gnu.2.35`, `-C target-cpu=x86-64-v3`,
  `--no-default-features`) against `~/.cache/cuda-13.0-x86_64` (`libcudart_static.a`,
  `stubs/libcuda.so`, `libcublas.so.13`, `libcublasLt.so.13`):
  ```bash
  ./scripts/cross_build_x86.sh vX.Y.Z
  ```
- **Option B — Native `x86_64` container build (`nvidia/cuda:13.0.0-devel-ubuntu22.04` + pinned `rustc 1.100.1`):**
  ```bash
  eval "$(./scripts/build_x86_release.sh vX.Y.Z --print-docker)"
  ```

Both scripts automatically enforce:
1. `0` dynamic `libcudart.so` `NEEDED` entries (`readelf -d`).
2. `RUNPATH` contains `$ORIGIN/../lib` (`readelf -d`).
3. Maximum `GLIBC_*` version symbol `<= GLIBC_2.35` (`readelf -V`).
4. `0` build-host paths (`/home/`, `192.168.`, `/wt/`, hostnames) in `strings -a`.
5. Automatic merge of both tarballs' SHA-256 digests into `dist/releases/vX.Y.Z/SHA256SUMS` and `SHA256SUMS.txt`.

Verify `cd dist/releases/vX.Y.Z && sha256sum -c SHA256SUMS`, write `PROVENANCE.txt`, and attach
both `.tar.gz` bundles, `SHA256SUMS`, `SHA256SUMS.txt`, and `PROVENANCE.txt` to the GitHub Release.
