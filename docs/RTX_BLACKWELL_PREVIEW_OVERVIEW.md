# VeloEngine on NVIDIA RTX / RTX PRO Blackwell — Support Overview & Compatibility (**PREVIEW - BETA**)

> [!WARNING]
> **PREVIEW - BETA FUNCTIONALITY:** Discrete `x86_64` Linux + NVIDIA RTX / RTX PRO Blackwell (`sm_120f`) support, single-host PCIe Tensor Parallelism (`ipc-p2p` / `ipc-shm`), zero-copy Host-DDR5 PLE offload, and `13/13` Tiered MoE Expert Streaming (`--expert-tier auto`) ship as **PREVIEW - BETA** features in **VeloEngine `v0.9.0`** (`velo_inference`). All unified `sm_120f` kernels, BAR1 P2P / SHM transports, and lossless `temperature > 0` speculative paths are hardware-verified (`--probe-binv` bit-identical `N=1..64`) and live-benchmarked across **4 RTX Blackwell GPU SKUs** (`RTX PRO 6000 96 GB`, `GeForce RTX 5090 32 GB`, `RTX PRO 4000 24 GB`, and `GeForce RTX 5080 16 GB`).

---

## 1. What This Preview Adds in `v0.9.0`

VeloEngine originally targeted **NVIDIA GB10 / DGX Spark** (`aarch64`, `sm_121a`, unified 128 GB LPDDR5x, RoCEv2 Ethernet). In **`v0.9.0`**, the **exact same single source tree and unified kernel library** runs natively on **`x86_64` Linux workstations and servers equipped with discrete NVIDIA RTX / RTX PRO Blackwell GPUs (`sm_120` / `sm_120f`)**:

- **Zero-System-CUDA-13 Self-Contained Bundle (`GLIBC <= 2.35`):** `install.sh` automatically detects `x86_64` + Blackwell GPUs and installs `veloengine-v0.9.0-linux-x86_64-sm120f.tar.gz` (static `libcudart` + bundled unmodified `libcublas.so.13` & `libcublasLt.so.13` via `$ORIGIN/../lib`, linked against `glibc <= 2.35`). **Only Linux (`Ubuntu 22.04+`, `Debian 12+`, `RHEL 9+`, etc.) and an NVIDIA `R580+` driver are required** — works out of the box on bare driver-only hosts and CUDA 12.x containers!
- **Single-Host Multi-GPU PCIe Tensor Parallelism (`TP=1`, `TP=2`, `TP=4`):** Native **BAR1 Direct GPU-to-GPU IPC-P2P (`ipc-p2p`, `7.5–18 µs`)** with automatic **POSIX Shared-Memory Pinned IPC (`ipc-shm`)** fallback — **no NVLink, no NCCL, no MPI, and no InfiniBand required**.
- **Zero-Copy Host-DDR5 PLE Offload (`--ple-offload auto|ram`):** Maps 11–41 GB Per-Layer Embedding tables into zero-copy `DEVICEMAP` Host DDR5 (`0 B` GPU VRAM, **100% CUDA graphs**), allowing a **single `32 GB` RTX 5090** to run both `Qwen4-35B-A3B-VeloQ2-4.00bpw` (`518–664 tok/s` Code, `1,217 tok/s` `c=16`, `192K` prefill in `14.5 s`) and the `65 GB` `VeloQ2-4.50bpw-bf16ple` pack (`481.6 tok/s` Code)!
- **`13/13` Tiered MoE Expert Streaming (`--expert-tier auto`, `--expert-vram-gb`):** Streams cold MoE experts from `L2` Pinned Host DDR5 / `O_DIRECT` `io_uring` NVMe with lookahead prefetch and Tideway prefill (`0-ULP` exact parity, `0.00 GB` NVMe decode reads when DDR5 holds `L2`), running **`154 GiB` `Inkling-2-Small-VeloQ1-2.00bpw` (`4.8×` GPU VRAM!) live on `1× 32 GB RTX 5090`** at **`15.5 tok/s` Code** with bundled FP8 `DSpark`!

---

## 2. Exact GPU Compatibility Matrix (`Compute Capability 12.0 / 12.1` ONLY)

VeloEngine compiles its embedded CUDA kernels to **`sm_120f`** (Blackwell `12.x` family-portable PTX) and relies on hardware `sm_120`/`sm_121` instructions (`mxf4nvf4` FP4 tensor-core MMA, hardware `e2m1x2`/`e4m3x2` conversions, `bf12`, `INT8_g128`, and `TFQ5`).

### Supported GPUs

| GPU Lineup | Specific Models | Compute Cap | VRAM | Status in `v0.9.0` |
| :--- | :--- | :---: | :---: | :--- |
| **RTX PRO Blackwell (Server / Workstation)** | **RTX PRO 6000 Blackwell** (Server / Workstation / Max-Q) | `12.0` (`sm_120`) | `96 GB` GDDR7 | **Live-verified (`TP=1 / TP=2 / TP=4`):** `518–577 tok/s` Qwen4; `182–252 tok/s` (`432` `c=3`, `244.6K` PF) on `154 GiB` Inkling-2-Small |
| **GeForce RTX 50-Series (Flagship)** | **GeForce RTX 5090** | `12.0` (`sm_120`) | `32 GB` GDDR7 | **Live-verified (`TP=1 / TP=2 / TP=4`):** `518–664 tok/s` `TP=1`, `1,519 tok/s` `c=32` `TP=2`, `1,691` peak `TP=4`, `15.5 tok/s` `154 GiB` Inkling-2-Small |
| **RTX PRO Blackwell (Mid-Range)** | **RTX PRO 4000 (`24 GB`)**, RTX PRO 4500 (`32 GB`), RTX PRO 5000 (`48 GB`) | `12.0` (`sm_120`) | `24–48 GB` GDDR7 | **RTX PRO 4000 (`24 GB`) live-verified (`TP=2`):** `266–451 tok/s` Code, `192K` cold prefill on `VeloQ2-4.00bpw` |
| **GeForce RTX 50-Series (Mainstream)** | **GeForce RTX 5080 (`16 GB`)**, RTX 5070 Ti (`16 GB`), RTX 5070 (`12 GB`), RTX 5060 (`8–16 GB`) | `12.0` (`sm_120`) | `8–16 GB` GDDR7 | **RTX 5080 (`16 GB`) live-verified (`TP=2`):** `280–377 tok/s` Code, `567 tok/s` `c=4`, `64K` prefill; `8–16 GB` single-GPU supported via `--expert-tier auto` |
| **Grace Blackwell (Core Platform)** | **NVIDIA GB10 / DGX Spark** & OEM systems | `12.1` (`sm_121`) | `128 GB` UMA | **Production supported (`TP=1..8` + Elastic Pool)** |

### Explicitly NOT Supported GPUs

- **Ada Lovelace (`sm_89` — RTX 4090, RTX 6000 Ada, L40S), Hopper (`sm_90` — H100/H200), Ampere & older (`<= sm_86`):** Lack Blackwell `sm_120f` FP4 MMA instructions and will not run.
- **Datacenter Blackwell (`sm_100` — B100/B200/GB200):** Uses a separate `tcgen05` UMMA ISA distinct from `sm_120`/`sm_121` and is not targeted by `sm_120f`.
- **Non-Linux OS:** Linux `x86_64` and `aarch64` only.

---

## 3. Headline Measured Performance (`v0.9.0`, Lossless `T > 0`)

| Hardware Topology | Public HF Pack (`+ Drafter`) | Code Decode (Med / Peak) | Cold `64K` / `128K` / `192K+` Prefill | Multi-User Concurrency |
| :--- | :--- | :---: | :--- | :--- |
| **1× RTX 5090 (32 GB, `TP=1`)** | `Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-VeloQ2-PQD` | **`518–578` / `664 tok/s`** | **`3.88 s` (`16.9K/s`)** / `8.76 s` (`15.0K/s`) / **`14.51 s` (`13.6K/s`, 192K)** | **`c=16: 1,217 tok/s`** (`2,505` peak, `0%` CV) |
| **2× RTX 5090 (32 GB, `TP=2`)** | `Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-VeloQ2-PQD` | **`376–444` / `535 tok/s`** | `5.08 s` (`12.9K/s`) / `10.79 s` (`12.1K/s`) / `17.25 s` (`11.4K/s`) | **`c=32: 1,519 tok/s`** (`220 ms` TTFT, `256K` ctx) |
| **4× RTX 5090 (32 GB, `TP=4`)** | `Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-NVFP4` | — | — | **`c=32: 1,373 tok/s`** (`1,691` peak, `0%` CV) |
| **1× RTX 5090 (32 GB, `TP=1` Tiered)** | **`Inkling-2-Small-VeloQ1-2.00bpw`** (`154 GiB` = `4.8×` VRAM!) | **`15.5 tok/s` (`DSpark`)** / `14.2` (`plain`) | `4.1K` Tideway: **`1,097 ptok/s`** (`0.00 GB` NVMe decode) | `c=2`: **`15.3 tok/s`** |
| **2× RTX PRO 6000 (96 GB, `TP=2`)** | `Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-NVFP4` | **`465–518` / `577 tok/s`** | `4.94 s` (`13.3K/s`) / `11.07 s` / `18.27 s` (192K) | `c=32` RAW (`TP=4`): **`1,516 tok/s`** |
| **2× RTX PRO 6000 Max-Q (96 GB, `TP=2`)** | **`Inkling-2-Small-VeloQ1-2.00bpw`** (`154 GiB`, BAR1 `7.5 µs`) | **`182–221` / `252 tok/s`** | `26.2 s` (81K) / `61.3 s` (163K) / **`110.8 s` (`244.6K` tok!)** | **`c=3: 432 tok/s`** (`770` peak, `2%` CV) |
| **2× RTX PRO 4000 (24 GB, `TP=2`)** | `Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-NVFP4` | **`266–397` / `451 tok/s`** | `15.44 s` / `31.85 s` / **`49.19 s` (192K clean)** | `327K` ctx, `8` lanes |
| **2× RTX 5080 (16 GB, `TP=2`)** | `Qwen4-35B-A3B-VeloQ1-2.26bpw` + `DWarp-v2-NVFP4` | **`280–335` / `377 tok/s`** | `15.61 s` (`4.2K/s`, 64K clean) | **`c=4: 567 tok/s`** (`638` peak) |

Full per-turn breakdowns and 3-way drafter comparisons: **[RTX_BLACKWELL_PERFORMANCE_PREVIEW.md](RTX_BLACKWELL_PERFORMANCE_PREVIEW.md)**.

---

## 4. Quick 3-Minute Test on Any `x86_64` RTX Blackwell Machine

### Step 1 — Install Prebuilt `x86_64-sm120f` Release (No CUDA Toolkit Needed, R580+ Driver Only)

```bash
curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh
velo_inference --version
```

### Step 2 — Download Public `Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-VeloQ2-PQD` Drafter

```bash
hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw --local-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw
hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 --local-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4
```

### Step 3 — Launch & Test (`1× 32 GB RTX 5090` / `1× 96 GB RTX PRO 6000`, or Add `--expert-tier auto` on `12–24 GB` Cards!)

```bash
velo_inference --server --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 \
  --dense-dtype auto --ple-offload auto --expert-tier auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 6 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 4
```

Verify sampled `temperature > 0` speculative decoding in another terminal:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 20,
    "reasoning_effort": "low",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Write a concise thread-safe Python LRU cache with type annotations."}]
  }' | jq .
```

---

## 5. Companion Preview Documentation

- **Step-by-Step `TP=1 / TP=2 / TP=4` & Tiered MoE Setup Guide (96 GB, 32 GB, 24 GB & 16 GB Recipes):** [RTX_BLACKWELL_TP_SETUP_PREVIEW.md](RTX_BLACKWELL_TP_SETUP_PREVIEW.md)
- **Full 4-SKU Measured Benchmark Report:** [RTX_BLACKWELL_PERFORMANCE_PREVIEW.md](RTX_BLACKWELL_PERFORMANCE_PREVIEW.md)
- **Cognitive Runtime (`--cognitive-anti-spin`, `--cognitive-max-think`, `--cognitive-lookup`):** [COGNITIVE_PREVIEW.md](COGNITIVE_PREVIEW.md)
- **All Supported Model Families & Recipes:** [usage-guides/BEST_WAYS_TO_RUN.md](usage-guides/BEST_WAYS_TO_RUN.md)
