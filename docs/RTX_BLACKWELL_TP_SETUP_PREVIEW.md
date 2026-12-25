# VeloEngine on NVIDIA RTX / RTX PRO Blackwell (`sm_120f`) — TP=1 / TP=2 / TP=4 & Tiered MoE Launch Guide (**PREVIEW - BETA**)

> [!WARNING]
> **PREVIEW - BETA FUNCTIONALITY:** Discrete `x86_64` + NVIDIA RTX / RTX PRO Blackwell (`sm_120f`) support, single-host PCIe Tensor Parallelism (`ipc-p2p` / `ipc-shm`), Host-DDR5 PLE offload, and `13/13` Tiered MoE Expert Streaming (`--expert-tier auto`) are **PREVIEW - BETA** features in **VeloEngine `v0.9.0`** (`velo_inference`). All kernels and serving paths are `--probe-binv` verified and live-benchmarked across **4 RTX Blackwell SKUs** (`RTX PRO 6000 96 GB`, `GeForce RTX 5090 32 GB`, `RTX PRO 4000 24 GB`, and `GeForce RTX 5080 16 GB`).

This guide walks through installing (or building from source) and testing **VeloEngine `v0.9.0`** (`velo_inference`) on **1, 2, or 4 discrete RTX / RTX PRO Blackwell GPUs (`TP=1`, `TP=2`, `TP=4`)** on a single `x86_64` Linux host — including how to test **Tiered MoE Expert Streaming (`--expert-tier auto`)** on `8–32 GB` consumer GPUs.

---

## 1. Requirements & Supported Preview Hardware

- **GPUs (`Compute Capability 12.0` ONLY):** NVIDIA RTX PRO 6000 (`96 GB`), RTX PRO 5000 (`48 GB`), RTX PRO 4500 (`32 GB`), RTX PRO 4000 (`24 GB`), GeForce RTX 5090 (`32 GB`), RTX 5080 (`16 GB`), RTX 5070 Ti (`16 GB`), RTX 5070 (`12 GB`), RTX 5060 (`8–16 GB`). *(Pre-Blackwell Ada `sm_89`, Hopper `sm_90`, and datacenter `sm_100` are not supported; see [RTX_BLACKWELL_PREVIEW_OVERVIEW.md](RTX_BLACKWELL_PREVIEW_OVERVIEW.md).)*
- **OS & Driver (`Prebuilt Binary`):** `x86_64` Linux with **`glibc >= 2.35`** (Ubuntu 22.04+, Ubuntu 24.04+, Debian 12+, Fedora, Arch, RHEL 9+) and **NVIDIA Linux driver `>= 580`** (`R580+`). **Zero system CUDA Toolkit installation is required** — the `x86_64-sm120f` release bundle statically links `libcudart` and ships unmodified CUDA 13 `libcublas.so.13` + `libcublasLt.so.13` resolved automatically via `$ORIGIN/../lib`.
- **Single-Host Multi-GPU Transport (No NVLink, No NCCL, No MPI):**
  - `--tp-transport auto` (default): automatically probes `cuDeviceCanAccessPeer` and engages **BAR1 Direct GPU-to-GPU IPC-P2P (`ipc-p2p`, `7.5–18 µs`)** whenever peer access is enabled, falling back automatically to **POSIX Shared-Memory Pinned IPC (`ipc-shm`)** on `NODE`/IOMMU/containerized hosts.
  - All local ranks read directly from the same local model folder (`0 bytes` hashed or copied).

> [!TIP]
> **Choosing `TP=2` vs `TP=4` on PCIe Servers:** Check `nvidia-smi topo -m` before picking a topology.
> - On **PCIe Root-Complex (`PHB`)** or **`NODE`** hosts without a PCIe Gen5 switch, **`TP=2`** delivers the fastest single-stream and `c=32` throughput on 35B-class MoE models (`1,519 tok/s` `c=32` & `13.9K ptok/s` prefill on `2× RTX 5090`; `518–577 tok/s` Code on `2× RTX PRO 6000`) because it holds 100% of MoE weights in VRAM while avoiding 4-way SHM/I/O-die contention.
> - Use **`TP=4`** for dense models (`Qwen3.8-27B`: `2.54×` scaling) or frontier MoE models exceeding `2×` GPU VRAM (`154 GiB` `Inkling-2-Small`, `DeepSeek-V4.1-Flash`).

---

## 2. Install Prebuilt `v0.9.0` (Recommended) or Build from Source

### Option A — One-Line Prebuilt Installer (`x86_64` Auto-Detected, Zero CUDA 13 Install)

```bash
curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh

# Verify version & visible Blackwell GPUs (upgrade later anytime with `velo_inference --update`):
velo_inference --version
nvidia-smi --query-gpu=index,name,compute_cap,driver_version,memory.total --format=csv
nvidia-smi topo -m
```

### Option B — Build from Source (`CUDA 13.0+` + `Rust 1.85+`)

On `x86_64` hosts without InfiniBand / `libibverbs-dev`, build with `--no-default-features`:

```bash
export PATH="$HOME/.cargo/bin:/usr/local/cuda-13.0/bin:$PATH"
cargo build --release --no-default-features --bin velo_inference
```

---

## 3. Download Publicly Available Models & Speculative Drafters

```bash
mkdir -p ./models

# 1. Recommended 35B MoE for 16–96 GB RTX Blackwell (32.49 GiB — VeloQ2 4.00 bpw + auto INT8_g128 dense + NVFP4 PLE):
hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw \
  --local-dir ./models/Qwen4-35B-A3B-VeloQ2-4.00bpw

# 2. Recommended VeloQ2-matched PQD speculative drafter (448 MiB — +8.2% median, +27% long-ctx, 2x c=16 acc):
hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 \
  --local-dir ./models/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4

# Optional Flagship Gold-PLE Tier (64.59 GiB — runs on 1x 96 GB PRO 6000 OR 1x 32 GB RTX 5090 w/ --ple-offload auto!):
# hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.50bpw-bf16ple --local-dir ./models/Qwen4-35B-A3B-VeloQ2-4.50bpw-bf16ple

# Optional Compact Tier for 2x 16 GB RTX 5080 full-resident TP=2 (25.0 GB):
# hf download doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw --local-dir ./models/Qwen4-35B-A3B-VeloQ1-2.26bpw
# hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4 --local-dir ./models/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4

# Optional Frontier 154 GiB MoE (runs full-resident on 2x 96 GB PRO 6000 OR tiered on 1x 32 GB RTX 5090!):
# hf download doth4580/Inkling-2-Small-VeloQ1-2.00bpw --local-dir ./models/Inkling-2-Small-VeloQ1-2.00bpw
```

Set convenience variables for the commands below:

```bash
BIN=velo_inference
MODEL=./models/Qwen4-35B-A3B-VeloQ2-4.00bpw
DRAFT=./models/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4
```

---

## 4. Launch Recipes (`TP=1`, `TP=2`, `TP=4` & Tiered MoE Streaming)

> [!IMPORTANT]
> **Single-Host Multi-GPU Visibility Rule (`ipc-p2p` vs `ipc-shm`):**
> - On hosts with BAR1 P2P (`ipc-p2p`), leave all GPUs visible and assign each rank via **`--cuda-device <r>`** so CUDA establishes direct BAR1 peer handles.
> - On `ipc-shm` hosts where VRAM is tight (`16–24 GB` cards), prefixing each rank with `CUDA_VISIBLE_DEVICES=<r> ... --cuda-device 0` eliminates peer-context driver overhead.

### 4.1 `TP=1` on `1× 32 GB RTX 5090` or `1× 96 GB RTX PRO 6000` (`518–664 tok/s` Code, `1,217 tok/s` `c=16`, `192K` Prefill)

`--ple-offload auto` keeps PLE in VRAM on `96 GB` cards and automatically maps PLE into zero-copy `DEVICEMAP` Host DDR5 (`0 B` VRAM PLE, 100% CUDA graphs) on `32 GB` RTX 5090:

```bash
# On 96 GB RTX PRO 6000, raise `--kv-pool-gb 32 --prefix-pool-gb 16`
$BIN --server --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --model-dir "$MODEL" \
  --spec-source dwarp --draft-dir "$DRAFT" \
  --dense-dtype auto --ple-offload auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 6 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 4
```
*(Swap `$MODEL` to `./models/Qwen4-35B-A3B-VeloQ2-4.50bpw-bf16ple` to run the `65 GB` Gold-BF16-PLE pack on a single `32 GB` RTX 5090 at `481.6 tok/s` Code!)*

---

### 4.2 `TP=2` on `2× 32 GB RTX 5090` (`1,519 tok/s` `c=32`) or `2× 96 GB RTX PRO 6000` (`518–577 tok/s` Code)

```bash
$BIN --node --cuda-device 1 --port 29501 --discovery-port 29481 >/tmp/velo_node1.log 2>&1 &
sleep 2

# On 96 GB RTX PRO 6000: raise `--kv-pool-gb 32 --prefix-pool-gb 16`
$BIN --server --head --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --tp 2 --nodes 127.0.0.1:29501 \
  --model-dir "$MODEL" \
  --spec-source dwarp --draft-dir "$DRAFT" \
  --df2-block 16 --df2-round-shard off \
  --dense-dtype auto --ple-offload auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 8 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 4
```

---

### 4.3 `TP=4` on `4× 32 GB RTX 5090` or `4× 96 GB RTX PRO 6000` (`32` Lanes, up to `1,691 tok/s` Peak)

```bash
$BIN --node --cuda-device 1 --port 29501 --discovery-port 29481 >/tmp/velo_node1.log 2>&1 &
$BIN --node --cuda-device 2 --port 29502 --discovery-port 29482 >/tmp/velo_node2.log 2>&1 &
$BIN --node --cuda-device 3 --port 29503 --discovery-port 29483 >/tmp/velo_node3.log 2>&1 &
sleep 2

$BIN --server --head --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --tp 4 --nodes 127.0.0.1:29501,127.0.0.1:29502,127.0.0.1:29503 \
  --model-dir "$MODEL" \
  --spec-source dwarp --draft-dir "$DRAFT" \
  --df2-block 16 --df2-round-shard off \
  --dense-dtype auto --ple-offload auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 8 \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 4
```

---

### 4.4 `TP=2` on `2× 24 GB RTX PRO 4000` (`VeloQ2-4.00bpw`, `327K` Context) & `2× 16 GB RTX 5080` (`VeloQ1-2.26bpw`, `567 tok/s` `c=4`)

`v0.9.0` automatically ships `--prefill-chunk` over `TpConfig` to worker nodes:

```bash
# 2x 24 GB RTX PRO 4000 (VeloQ2-4.00bpw, 266-451 tok/s Code, 192K prefill verified)
CUDA_VISIBLE_DEVICES=1 $BIN --node --cuda-device 0 --port 29501 --discovery-port 29481 >/tmp/velo_node1.log 2>&1 &
sleep 2
CUDA_VISIBLE_DEVICES=0 $BIN --server --head --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --tp 2 --nodes 127.0.0.1:29501 \
  --model-dir "$MODEL" \
  --spec-source dwarp --draft-dir "$DRAFT" \
  --df2-block 16 --df2-round-shard on \
  --dense-dtype auto --ple-offload ram --gdn-state ruiz \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 3 --prefill-chunk 1024 \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536

# 2x 16 GB GeForce RTX 5080 (swap --model-dir to VeloQ1-2.26bpw, --kv-pool-gb 1, --max-seq-len 122880)
```

---

### 4.5 Tiered MoE Expert Streaming (`--expert-tier auto`): `154 GiB` `Inkling-2-Small` on `1× 32 GB RTX 5090` & `Qwen4-35B` on `12–16 GB` Single Cards

```bash
# A. Frontier 154 GiB Inkling-2-Small-VeloQ1-2.00bpw (4.8x VRAM!) on ONE 32 GB RTX 5090 + 192-256 GB Host DDR5
# (15.5 tok/s Code w/ bundled FP8 DSpark, 1,097 ptok/s 4K Tideway prefill, 0.00 GB NVMe decode reads!)
$BIN --server --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --model-dir ./models/Inkling-2-Small-VeloQ1-2.00bpw \
  --expert-tier auto --kv-cache nvfp4 --kv-pool lazy --kv-pool-gb 2 \
  --max-batch 2 --max-seq-len 65536 --max-tokens 32768 --mtp on

# B. Qwen4-35B-A3B-VeloQ2-4.00bpw on a SINGLE 12-16 GB RTX 5070 / 5080 (+ 64 GB Host DDR5)
# (238 tok/s Code & 685 tok/s c=32 @ 8 GiB L1; 170 tok/s Code @ 4 GiB L1!)
$BIN --server --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --model-dir "$MODEL" \
  --spec-source dwarp --draft-dir "$DRAFT" \
  --dense-dtype auto --ple-offload ram --expert-tier auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 2 \
  --max-batch 32 --max-seq-len 131072 --max-tokens 65536
```

---

## 5. How to Test & Verify Your RTX Blackwell Setup

### 1. Check `/v1/models` Health & Active Context Window
```bash
curl -sf http://127.0.0.1:9000/v1/models | jq .
```

### 2. Verify `reasoning_effort: 0` Emits `0` Reasoning Tokens
```bash
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "messages": [{"role": "user", "content": "Reply with OK only."}],
    "max_tokens": 16,
    "temperature": 0,
    "reasoning_effort": 0
  }' | jq '{content: .choices[0].message.content, reasoning_tokens: .usage.completion_tokens_details.reasoning_tokens}'
```

### 3. Verify Lossless Sampled (`temperature > 0`) Speculative Decoding
```bash
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "messages": [{"role": "user", "content": "Implement a lock-free ring buffer in C11 atomics with brief comments."}],
    "max_tokens": 768,
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "low"
  }' | jq '{finish_reason: .choices[0].finish_reason, completion_tokens: .usage.completion_tokens}'
```

### 4. Hardware Batch-Invariance Self-Check (`--probe-binv`)
```bash
$BIN --cuda-device 0 --model-dir "$MODEL" --dense-dtype auto \
  --ple-offload auto --kv-cache k8v4 --max-seq-len 4096 --probe-binv
```
Expected final line: `PASS — greedy MTP is lossless at every depth up to 16.`

### 5. Clean Multi-GPU Shutdown Hygiene (`TP=2` / `TP=4`)
```bash
pkill -TERM -x velo_inference
sleep 1
rm -f /dev/shm/velo_tp_ipc_*
```

---

## 6. Related Documentation

- **GPU Compatibility Matrix & Architecture Overview:** [RTX_BLACKWELL_PREVIEW_OVERVIEW.md](RTX_BLACKWELL_PREVIEW_OVERVIEW.md)
- **Full 4-SKU RTX Blackwell Benchmark Report:** [RTX_BLACKWELL_PERFORMANCE_PREVIEW.md](RTX_BLACKWELL_PERFORMANCE_PREVIEW.md)
- **Cognitive Runtime (`PREVIEW - BETA`):** [COGNITIVE_PREVIEW.md](COGNITIVE_PREVIEW.md)
- **All Supported Model Families:** [usage-guides/BEST_WAYS_TO_RUN.md](usage-guides/BEST_WAYS_TO_RUN.md)
