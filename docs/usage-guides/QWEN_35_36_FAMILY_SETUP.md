# Qwen 3.5 / Qwen 3.6 Family & Drop-In NVFP4 Models — step-by-step setup

This guide walks through bringing up the **Qwen 3.6** family (including **Qwen3.6-35B-A3B** paired with **DFlash** speculative decoding), the **Qwen 3.5** family (`0.8B` through `122B-A10B`), and compatible **Qwen3.5-architecture community NVFP4 packs** (`Ornith-1.5-122B`, `Kwaipilot-KAT-Coder-V2.5-Dev`, `VeriLoop-E2`) on **VeloEngine** across **TP=1, TP=2, and TP=4**.

*(For **Qwen3.8-27B + DFlash2**, see [QWEN_27B_SETUP.md](QWEN_27B_SETUP.md). For **Qwen3.8-Flash-Next**, see [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md) and [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md).)*

## Supported Model Catalog (All Verified on Hugging Face)

| Model | Verified Hugging Face Repository | Size | Architecture | Recommended Drafter | Topologies |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Qwen3.6-35B-A3B VeloQ1-3.35bpw** *(Recommended)* | [doth4580/Qwen3.6-35B-A3B-VeloQ1-3.35bpw](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-VeloQ1-3.35bpw) | `16.59 GiB` | `qwen3_5_moe` (`TFP5` + `CHALICE-NVFP4`) | Built-in `MTP.0` (`171–198` `TP=1`, `633` `c=32`, `290` `TP=8`) or [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) | TP=1, 2, 3, 4, 6, 8 |
| **Loyal-6GB Q2 Ternary (27B)** *(New in `v0.9.0`)* | [doth4580/Loyal-6GB-Q2-Ternary](https://huggingface.co/doth4580/Loyal-6GB-Q2-Ternary) | `~6.0 GiB` | `qwen3_5` (`H1024 Q2` rotated ternary 64L dense) | [z-lab/Qwen3.5-27B-DFlash](https://huggingface.co/z-lab/Qwen3.5-27B-DFlash) or [doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED) | TP=1, TP=2, TP=4 |
| **Qwen3.6-35B-A3B NVFP4-FULL** | [doth4580/Qwen3.6-35B-A3B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-NVFP4-FULL) | `20.9 GB` | `qwen3_5_moe` | [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) (`0.77 GB`) | TP=1, TP=2, TP=4 |
| **Qwen3.6-35B-A3B NVFP4-MIXED** | [doth4580/Qwen3.6-35B-A3B-NVFP4-MIXED](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-NVFP4-MIXED) | `21.4 GB` | `qwen3_5_moe` | [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) (`0.77 GB`) | TP=1, TP=2, TP=4 |
| **Qwen3.6-35B-A3B EXL3 3.5 bpw** | [doth4580/Qwen3.6-35B-A3B-exl3-3.5bpw](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-exl3-3.5bpw) | `17.4 GB` | `qwen3_5_moe` (EXL3) | Built-in MTP | TP=1, TP=2, TP=4 |
| **Qwen3.6-27B NVFP4-FULL** | [doth4580/Qwen3.6-27B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.6-27B-NVFP4-FULL) | `15.9 GB` | `qwen3_5` (64L dense) | Built-in MTP | TP=1, TP=2, TP=4 |
| **Qwen3.5-122B-A10B NVFP4-MIXED** | [doth4580/Qwen3.5-122B-A10B-NVFP4-MIXED](https://huggingface.co/doth4580/Qwen3.5-122B-A10B-NVFP4-MIXED) | `72.5 GB` | `qwen3_5_moe` (48L, 256E) | Built-in MTP | TP=1, TP=2, TP=4 |
| **Qwen3.5-27B NVFP4-FULL** | [doth4580/Qwen3.5-27B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.5-27B-NVFP4-FULL) | `15.9 GB` | `qwen3_5` (64L dense) | Built-in MTP | TP=1, TP=2, TP=4 |
| **Qwen3.5-9B NVFP4-FULL** | [doth4580/Qwen3.5-9B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.5-9B-NVFP4-FULL) | `5.7 GB` | `qwen3_5` (dense) | Built-in MTP | TP=1, TP=2, TP=4 |
| **Qwen3.5-4B / 2B / 0.8B NVFP4-MIXED** | [0.8B](https://huggingface.co/doth4580/Qwen3.5-0.8B-NVFP4-MIXED) · [2B](https://huggingface.co/doth4580/Qwen3.5-2B-NVFP4-MIXED) · [4B](https://huggingface.co/doth4580/Qwen3.5-4B-NVFP4-MIXED) | `0.7–3.3 GB` | `qwen3_5` (dense) | Built-in MTP | TP=1 |
| **Ornith-1.5-122B NVFP4-mixed** | [doth4580/Ornith-1.5-122B-NVFP4-mixed](https://huggingface.co/doth4580/Ornith-1.5-122B-NVFP4-mixed) | `72.4 GB` | `qwen3_5_moe` (48L, 256E) | Built-in MTP or [incoai/Ornith-1.5-122B-DFlash2](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2) | TP=1, TP=2, TP=4 |
| **Kwaipilot-KAT-Coder-V2.5-Dev** | [doth4580/Kwaipilot-KAT-Coder-V2.5-Dev-NVFP4-MIXED](https://huggingface.co/doth4580/Kwaipilot-KAT-Coder-V2.5-Dev-NVFP4-MIXED) | `20.0 GB` | `qwen3_5_moe` (40L, 256E) | Built-in MTP | TP=1, TP=2, TP=4 |
| **VeriLoop-E2 NVFP4-FULL** | [doth4580/VeriLoop-E2-NVFP4-FULL](https://huggingface.co/doth4580/VeriLoop-E2-NVFP4-FULL) | `16.3 GB` | `qwen3_5` (64L dense) | Built-in MTP | TP=1, TP=2, TP=4 |

> **The head ships only the shards each node needs — you do not copy models or drafters to the node machines.**
> All models above run on the single self-contained static `velo_inference` binary with zero separate `src/ptx/` folder required.

---

## 1. Download from Hugging Face (head only)

Install the Hugging Face CLI (`pip install -U huggingface_hub`) and download the model (plus drafter if using Qwen3.6-35B-A3B + DFlash):

### Example A0 — `Qwen3.6-35B-A3B-VeloQ1-3.35bpw` (`16.59 GiB`, `TP=1..8`, `633 tok/s` `c=32` on `TP=1`!) & `Loyal-6GB-Q2-Ternary` (`~6.0 GiB` 27B)

```bash
# Qwen3.6-35B-A3B VeloQ1 3.35 bpw (16.59 GiB — built-in MTP.0 + 27L Vision ViT, scales TP=1..8)
hf download doth4580/Qwen3.6-35B-A3B-VeloQ1-3.35bpw \
  --local-dir ./Qwen3.6-35B-A3B-VeloQ1-3.35bpw

# Loyal-6GB Q2 Ternary (27B Qwen3.5 fine-tune in ~6.0 GiB H1024 Walsh-Hadamard rotated ternary format; fits on any 12-16 GB RTX Blackwell GPU too!)
hf download doth4580/Loyal-6GB-Q2-Ternary \
  --local-dir ./Loyal-6GB-Q2-Ternary
hf download z-lab/Qwen3.5-27B-DFlash \
  --local-dir ./Qwen3.5-27B-DFlash
```

### Example A — Qwen3.6-35B-A3B NVFP4 + DFlash *(fast full-NVFP4 MoE)*

```bash
hf download doth4580/Qwen3.6-35B-A3B-NVFP4-FULL \
  --local-dir ./Qwen3.6-35B-A3B-NVFP4-FULL

hf download z-lab/Qwen3.6-35B-A3B-DFlash \
  --local-dir ./Qwen3.6-35B-A3B-DFlash
```

*(You can swap `Qwen3.6-35B-A3B-NVFP4-FULL` for `Qwen3.6-35B-A3B-NVFP4-MIXED` with the exact same DFlash drafter.)*

### Example B — Qwen3.5-122B-A10B or Ornith-1.5-122B (`~72.5 GB`)

```bash
hf download doth4580/Qwen3.5-122B-A10B-NVFP4-MIXED \
  --local-dir ./Qwen3.5-122B-A10B-NVFP4-MIXED

# Or Ornith-1.5-122B:
# hf download doth4580/Ornith-1.5-122B-NVFP4-mixed --local-dir ./Ornith-1.5-122B-NVFP4-mixed
```

### Example C — Dense 27B / Coder / Compact Models

```bash
# Kwaipilot KAT-Coder V2.5 Dev (20.0 GB)
hf download doth4580/Kwaipilot-KAT-Coder-V2.5-Dev-NVFP4-MIXED \
  --local-dir ./Kwaipilot-KAT-Coder-V2.5-Dev-NVFP4-MIXED

# VeriLoop-E2 (16.3 GB)
hf download doth4580/VeriLoop-E2-NVFP4-FULL \
  --local-dir ./VeriLoop-E2-NVFP4-FULL

# Qwen3.5-0.8B (0.66 GB — great for instant smoke tests)
hf download doth4580/Qwen3.5-0.8B-NVFP4-MIXED \
  --local-dir ./Qwen3.5-0.8B-NVFP4-MIXED
```

---

## 2. Start the nodes (multi-node TP=2 / TP=4 only)

> **Single machine (TP=1) needs no node process.** Skip directly to §3.

On **each peer machine**, start the worker node daemon:

```bash
./velo_inference --node --port 29500
```

Replace the example RFC 5737 `192.0.2.x` peer addresses below with your own node IPs.

---

## 3. Launch commands

### `Qwen3.6-35B-A3B-VeloQ1-3.35bpw` (`TP=1..8`, `32` Concurrent Lanes, `256K` Context) & `Loyal-6GB-Q2-Ternary`

```bash
# Qwen3.6-35B-A3B VeloQ1 3.35 bpw on TP=1 (171 tok/s Python, 198 tok/s JSON, 633.4 tok/s @ c=32 T=0.7; add --tp 2|4|8 --nodes ... for multi-node up to 289.8 tok/s!)
./velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen3.6-35B-A3B-VeloQ1-3.35bpw \
  --max-batch 32 --kv-pool lazy --kv-pool-gb 32 \
  --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --lm-head-dtype nvfp4 \
  --mtp-lanes auto --mtp-depth 4

# Loyal-6GB-Q2-Ternary (27B rotated H1024 Q2 ternary in ~6 GiB, lossless T>0 DFlash speculation, 32 lanes)
./velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Loyal-6GB-Q2-Ternary \
  --draft-dir ./Qwen3.5-27B-DFlash \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 16 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on
```

### Qwen3.6-35B-A3B NVFP4 + DFlash (`--spec-source dflash --draft-dir`)

#### Single machine (TP=1)

```bash
./velo_inference --server --port 9000 \
  --model-dir ./Qwen3.6-35B-A3B-NVFP4-FULL \
  --kv-cache k8v8 --fp8-prefill off \
  --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --default-presence-penalty 0.0 --prefix-cache on --mtp auto \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash --draft-dir ./Qwen3.6-35B-A3B-DFlash
```

#### TP=2 (1 node + head)

```bash
./velo_inference --server --port 9000 \
  --model-dir ./Qwen3.6-35B-A3B-NVFP4-FULL \
  --tp 2 --nodes 192.0.2.12:29500 \
  --kv-cache k8v8 --fp8-prefill off \
  --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --default-presence-penalty 0.0 --prefix-cache on --mtp auto \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash --draft-dir ./Qwen3.6-35B-A3B-DFlash
```

#### TP=4 (3 nodes + head)

```bash
./velo_inference --server --port 9000 \
  --model-dir ./Qwen3.6-35B-A3B-NVFP4-FULL \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v8 --fp8-prefill off \
  --max-seq-len 262144 --max-batch 1 --max-tokens 65536 \
  --default-presence-penalty 0.0 --prefix-cache on --mtp auto \
  --df2-block 16 --df2-round-shard on \
  --spec-source dflash --draft-dir ./Qwen3.6-35B-A3B-DFlash
```

---

### Qwen3.5-122B-A10B / Ornith-1.5-122B (`72.5 GB`)

Fits on a **single 128 GB DGX Spark (TP=1)** or scales across **TP=2 / TP=4**:

```bash
# Single machine (TP=1)
./velo_inference --server --port 9000 \
  --model-dir ./Qwen3.5-122B-A10B-NVFP4-MIXED \
  --kv-cache k8v8 --max-seq-len 131072 --max-batch 4 --max-tokens 32768 \
  --prefix-cache on --mtp auto

# TP=4 (3 nodes + head, full 256K context)
./velo_inference --server --port 9000 \
  --model-dir ./Qwen3.5-122B-A10B-NVFP4-MIXED \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 8 --max-tokens 65536 \
  --prefix-cache on --mtp auto
```

---

### Dense 27B / Coder / Compact Models (`Qwen3.6-27B`, `Qwen3.5-0.8B..27B`, `Kwaipilot-KAT-Coder-V2.5`, `VeriLoop-E2`)

All run out of the box on a single DGX Spark (TP=1) or TP=2/TP=4:

```bash
./velo_inference --server --port 9000 \
  --model-dir ./Kwaipilot-KAT-Coder-V2.5-Dev-NVFP4-MIXED \
  --kv-cache k8v8 --max-seq-len 262144 --max-batch 4 --max-tokens 65536 \
  --prefix-cache on --mtp auto
```

*(On `Qwen3.5-0.8B-NVFP4-MIXED` TP=1, warm boot takes `~3 s`, greedy code reaches `270.7 tok/s`, `c=4` reaches `706.4 tok/s` sustained, and two-tier prefix cache hits drop `~3.8K` TTFT from `260 ms` to `40–42 ms` — a `6.5×` speedup.)*

### Verify the server

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.6-35B-A3B-NVFP4-FULL","temperature":0,"max_tokens":64,"messages":[{"role":"user","content":"What is 17 * 23? Answer with the number only."}]}'
```

---

## 4. Operational Notes

- **Single-user speculation vs multi-user batching:** On the NVFP4 trunk, `--max-batch 1` with `--spec-source dflash` (or `dflash2`) delivers peak single-user latency. Raise `--max-batch` (e.g. `4` or `8`) for concurrent serving; `--kv-cache k8v8` supports any batch size.
- **Prefix cache (`--prefix-cache on`):** Supports two-tier/decode/short-turn prefix cache hits and reports cached tokens via Prometheus `/metrics`.
- **Vision:** Multimodal image inputs are supported automatically for packs that carry a vision tower (including `Qwen3.6-35B-A3B-exl3-3.5bpw`).
- **No environment variables:** All configuration is passed via CLI flags and automatically shipped from the head to every peer node.

---

## 5. Credits & References

- **Base Models:** Qwen Team (Alibaba), Kwaipilot, Ornith, VeriLoop.
- **NVFP4 / EXL3 Quantized Packs:** [`huggingface.co/doth4580`](https://huggingface.co/doth4580).
- **Qwen3.6-35B-A3B DFlash Drafter:** `z-lab` ([`z-lab/Qwen3.6-35B-A3B-DFlash`](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash)).
- **Companion Guides:** [QWEN_27B_SETUP.md](QWEN_27B_SETUP.md), [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md), [BEST_WAYS_TO_RUN.md](BEST_WAYS_TO_RUN.md).
