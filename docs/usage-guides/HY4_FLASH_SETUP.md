# Tencent Hy4-flash (`VeloQ1-3.35bpw-Quality` & `2.00bpw-Speed` + External Engram + Zero-Retrain DWarp on `DFly2`) — step-by-step setup

This guide walks through bringing up **[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash)** (`42`-layer hybrid `Indexed-Sparse MLA + SWA-512 + 4-stream IHC4 + Latent-MoE + 4-layer External Engram + Vision ViT + bundled 5-layer DFly2 block-diffusion speculator`) on **VeloEngine** (`velo_inference v0.9.0+`) across **`TP=1..8`** on NVIDIA GB10 / DGX Spark and discrete NVIDIA RTX Blackwell systems.

> **Highlights in `VeloEngine v0.9.0`:**
> - **Two Public Self-Contained `VeloQ1` Tiers + Zero-Duplication Upstream Engram:**
>   - **[`doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality`](https://huggingface.co/doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality)** (`70.6 GiB` pack — maximum quantized fidelity; fits `1× 128 GB GB10` solo or `TP=2..8`).
>   - **[`doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed`](https://huggingface.co/doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed)** (`47.0 GiB` pack — highest single-box speed & largest KV headroom).
>   - **External Engram Shards (`model-00001..00004-of-00148.safetensors`, `118.0 GiB`):** Read directly via `O_DIRECT` + `io_uring` + auto-sized CLOCK RAM cache (`4.0–16.0 GiB`) from the official public **[`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash)** repository — VeloEngine auto-discovers those 4 shards right out of your local Hugging Face cache with **zero symlinks and zero duplicate 118 GiB repack**!
> - **Zero-Retrain DWarp on Bundled 5-Layer `DFly2` (`T > 0` Faster Than Greedy!):**
>   - Combines adaptive verify width `M ∈ {2..6}` (`--dfly-adapt on`), shared-seed Coupled Gumbel-Max 2-branch `PivotTree` (`--dfly-tree on`, `40%` live alt-branch rescue rate at `T > 0`) + Sun et al. Algorithm 2 block verification, and packed `c=2..4` multi-lane speculative verify (`--dfly-pack-batch on`) inside a **single CUDA graph across `TP >= 1`**.
>   - Delivers **`39.1 tok/s` (`TP=1`) / `63.5 tok/s` (`TP=2`)** solo Code at `T=0.7` (faster than `T=0.0` greedy while 100% mathematically lossless!), **`70.5 tok/s` at `c=4`**, **`76.0 tok/s` at `c=8`**, and **`1.77 s` `1024×1024` (`4096`-patch) Tensor-Core Vision ViT**.

---

## 1. Verified Public Model & Engram Sources on Hugging Face

| Hugging Face Repository | Role & Format | Download Size | Notes |
| :--- | :--- | :---: | :--- |
| **[`doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality`](https://huggingface.co/doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality)** *(Recommended Quality)* | `VeloQ1` `3.35 bpw` `TFP5` Latent-MoE + `CHALICE-NVFP4` / Gold `BF16` (`bf12`) spine + bundled 5L `DFly2` + ViT | **`70.58 GiB`** | Fits `TP=1` (`1× GB10`) through `TP=8`; `327,680` (`320K`) context |
| **[`doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed`](https://huggingface.co/doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed)** *(Recommended Speed)* | `VeloQ1` `2.00 bpw` `TFP5` Latent-MoE + `CHALICE-NVFP4` / Gold `BF16` (`bf12`) spine + bundled 5L `DFly2` + ViT | **`47.03 GiB`** | Fastest `TP=1` footprint; leaves `>55 GiB` UMA for KV/Engram cache |
| **[`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash)** *(4 Engram Shards Only)* | Shards `model-00001-of-00148.safetensors` through `model-00004-of-00148.safetensors` (`L01, L11, L21, L31` Engram tables) | **`118.02 GiB`** *(4 files)* | Auto-discovered from `~/.cache/huggingface/hub` (or pass `--engram-dir`) |

*(No separate `--draft-dir` download is needed — the 5-layer `DFly2` speculator is bundled inside both `VeloQ1` packs!)*

---

## 2. Download the Pack + 4 Upstream Engram Shards (Head Only)

```bash
# 1. Choose either 3.35bpw-Quality (70.6 GiB) or 2.00bpw-Speed (47.0 GiB):
hf download doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality
# (or: hf download doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed)

# 2. Download ONLY the 4 external Engram shards (shards 1..4 of 148) from upstream tencent/Hy4-flash:
hf download tencent/Hy4-flash --include "model-0000[1-4]-of-00148.safetensors"
```

> **If you download with `--local-dir` instead of the default HF cache:** Pass `--engram-dir ./Hy4-flash-engram` pointing at the folder holding `model-00001..00004-of-00148.safetensors` (or symlink it as `<model-dir>/engram_source`). When using the default HF cache as shown above, no extra flag or symlink is required.

---

## 3. Launch Recipes (`320K` Context, `64K` Max Output, `32` Lanes, Port `9000`)

### 3.1 Single DGX Spark / GB10 (`TP=1`)

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536
```
*(Optional: add `--dfly-nvfp4 on` on `2.00bpw-Speed` to quantize the 5L `DFly2` drafter backbone from `1,064 MiB` to `399 MiB` in `~3s` at boot.)*

### 3.2 Multi-Node GB10 Cluster (`TP=2`, `TP=4`, `TP=8` over Velo-Fabric RoCEv2)

Start `velo_inference --node --port 29500` on each peer machine first, then run on the head:

```bash
# TP=2 (head + 1 peer — 63.5 tok/s Code @ T=0.7, 70.5 tok/s c=4, 76.0 tok/s c=8, ~11.7 GiB auto Engram RAM cache)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality \
  --tp 2 --nodes 192.0.2.12:29500 \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536

# TP=4 / TP=8 (on TP>=4 with sufficient RAM, `--engram-ram auto` pins owned Engram rows in THP host RAM for ~0 us lookup!)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --engram-ram auto --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536
```

### 3.3 Discrete NVIDIA RTX Blackwell (`x86_64` PREVIEW)

- **1× `RTX PRO 6000 Blackwell (96 GB)` (`TP=1`):** `Hy4-flash-VeloQ1-2.00bpw-Speed` (`47 GiB`) or `3.35bpw-Quality` (`70.6 GiB`) runs resident in GDDR7 VRAM while external Engram shards stream from NVMe / host DDR5 CLOCK cache!
- **1× `RTX 5090 (32 GB)` (`TP=1` with `128+ GiB` Host DDR5):** Add `--expert-tier auto` to tier Latent-MoE experts across L1 GDDR7 VRAM + L2 pinned Host DDR5.

---

## 4. Key `Hy4-flash` CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--engram-dir <DIR_OR_REPO>` | *(auto `tencent/Hy4-flash`)* | Explicit path or cached HF repo ID holding `model-00001..00004-of-00148.safetensors` |
| `--engram-ram <auto\|on\|off>` | `auto` | Pin rank-owned Engram tables in THP host RAM (`auto` enables on `TP>=4` when RAM permits; `off` uses `O_DIRECT` + CLOCK cache) |
| `--dfly-adapt <on\|off>` | `on` | Online hardware-cost & survival-calibrated verify depth `M ∈ {2..6}` |
| `--dfly-tree <on\|off>` | `on` | Lossless Shared-Seed Coupled Gumbel-Max 2-branch `PivotTree` rescue at `temperature > 0` |
| `--dfly-pack-batch <on\|off>` | `on` | Pack `c = 2..4` concurrent active lanes into a single CUDA-graphed speculative verify step |
| `--dfly-nvfp4 <on\|off>` | `off` | Load-time `4/6-MSE` `NVFP4` quantization of the 5-layer `DFly2` backbone (`2.67×` smaller drafter) |
| `--kv-cache <bf12\|fp8\|nvfp4\|bf16>` | `bf12` | Compressed 576-dim MLA KV cache format (`864 B`, `656 B`, `432 B`, or `1152 B`/token/layer) |

---

## 5. Verification Smoke Checks (`reasoning_effort: 0`, Sampled `T > 0` & Vision)

```bash
# 1. Verify thinking disabled (`reasoning_effort: 0` -> 0 reasoning tokens)
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy4-flash",
    "messages": [{"role": "user", "content": "Reply with PONG only."}],
    "max_tokens": 16,
    "temperature": 0,
    "reasoning_effort": 0
  }'

# 2. Verify lossless sampled (`T = 0.7`) Zero-Retrain DWarp on DFly2
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "hy4-flash",
    "messages": [{"role": "user", "content": "Write an async Python HTTP client retry decorator with jittered exponential backoff."}],
    "max_tokens": 768,
    "temperature": 0.7,
    "top_p": 0.95,
    "reasoning_effort": "low"
  }'
```
