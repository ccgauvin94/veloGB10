# Muse-Glimmer-1.5-30B (`NVFP4` & Stock `BF16`/`BF12` + `DFlash2` Speculator + Image/Video ViT) — step-by-step setup

This guide walks through bringing up **[meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** and **[meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (`52`-layer dense `30B` multimodal text/image/video model, `39` sliding-2048 NeoX RoPE + `13` full NoPE layers, `32Q/2KV` GQA, `202,048` vocab, `1,048,576` trained context, 50-layer Perception Encoder ViT) paired with its official 5-layer **`DFlash2` block-diffusion assistant** on **VeloEngine** (`velo_inference v0.9.0+`) across **`TP=1..8`** on NVIDIA GB10 / DGX Spark and discrete NVIDIA RTX Blackwell GPUs (`24 GB+` VRAM).

> **Highlights in `VeloEngine v0.9.0`:**
> - **100% Ungated Public Official Checkpoints + Drafters:** Both `NVFP4` (`17 GiB`) and `BF16` (`56 GiB`, served in `0-ULP` lossless `BF12` `-25%` memory) target checkpoints and their matching 5-layer `DFlash2` assistants (`1.8 GiB` `NVFP4-assistant` and `5.2 GiB` `BF16-assistant`) are publicly downloadable from `meta-models/*` with zero gating.
> - **Native Blackwell `W4A4` OMMA Prefill + `BM=32` Weight-Reuse Decode + TP-Sharded 5L `DFlash2`:**
>   - `0` PTX `.local` register spills across every kernel in `gpu_muse_glimmer.ptx`, fused `LM Head` output multiplier + `tanh` softcap epilogue, 256-bin GPU log-histogram nucleus sampler, and continuous batch-width CUDA graph precapture (`32` concurrent lanes).
>   - Delivers **`103.2–110.4 tok/s` Math / `60.5–74.7 tok/s` Code** solo on `1× GB10` (`TP=1`, `12.0 s` boot) and **`180.0–184.5 tok/s` Math / `118.1 tok/s` Code / `241–250 tok/s` `c=8`** on `2× GB10` (`TP=2` RoCEv2), while fitting comfortably on a **single `24 GB` RTX PRO 4000, `32 GB` RTX 5090, or `96 GB` RTX PRO 6000**!
> - **Multimodal Vision & Video:** Native 50-layer `MXFP8` + Tensor-Core Perception Encoder ViT (`vid_pool=2x`) on Rank 0 with automatic TP feature scatter.

---

## 1. Verified Public Model & Drafter Packs on Hugging Face

### Target Model Packs (Choose One — Ungated Public)

| Hugging Face Repository | Format & Precision | On-Disk Size | Minimum Hardware (`TP=1`) |
| :--- | :--- | :---: | :--- |
| **[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** *(Recommended)* | ModelOpt `NVFP4` (`W4A4` OMMA prefill + `F128` decode) + 50L ViT | **`17.0 GiB`** (`5` shards) | `1× GB10 (128 GB)` or `1× RTX PRO 4000 (24 GB)` / `RTX 5090 (32 GB)` / `RTX PRO 6000 (96 GB)` |
| **[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** | Stock `BF16` (auto-packed to `0-ULP` lossless `BF12` `~42 GiB` via `--muse-stock-weights bf12`) | `56.0 GiB` (`12` shards) | `1× GB10 (128 GB)` or `1× RTX PRO 6000 (96 GB)` (or `2× RTX 5090` `TP=2`) |

### Companion 5-Layer `DFlash2` Speculators (`--draft-dir`, `block_size=16`, Lossless `T == 0` & `T > 0`)

| Hugging Face Repository | Format | On-Disk Size | Recommended Pairing |
| :--- | :--- | :---: | :--- |
| **[`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** *(Recommended)* | `NVFP4` 5-layer `DFlash2` assistant (`--muse-df2-weights nvfp4`) | **`1.75 GiB`** | `Muse-Glimmer-1.5-30B-NVFP4` |
| **[`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)** | `BF16` 5-layer `DFlash2` assistant (served in lossless `BF12`) | `5.16 GiB` | `Muse-Glimmer-1.5-30B` (`BF12`/`BF16`) or `NVFP4` |

---

## 2. Download Target & Assistant (Head Only)

```bash
# Recommended NVFP4 target + NVFP4 DFlash2 assistant (~18.8 GiB total):
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant

# Optional: Unquantized BF16 target + BF16 assistant (served in 0-ULP lossless BF12):
# hf download meta-models/Muse-Glimmer-1.5-30B
# hf download meta-models/Muse-Glimmer-1.5-30B-assistant
```

---

## 3. Launch Recipes (`256K` Context, `64K` Max Output, `32` Lanes, Port `9000`)

### 3.1 Single DGX Spark / GB10 (`TP=1`) or Single `32 GB` RTX 5090 / `96 GB` RTX PRO 6000 (`NVFP4`)

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(On a single `24 GB` RTX PRO 4000 Blackwell, add `--kv-cache fp8 --kv-pool-gb 3` to reserve compact KV headroom within 24 GB GDDR7. Trained context extends up to `--max-seq-len 1048576` (`1M`) on `128 GB` GB10 or multi-GPU clusters!)*

### 3.2 Multi-Node GB10 Cluster (`TP=2`, `TP=4`, `TP=8` over Velo-Fabric RoCEv2)

Start `velo_inference --node --port 29500` on each peer machine first, then launch on the head:

```bash
# TP=2 (184.5 tok/s Math, 118.1 tok/s Code, 241-250 tok/s c=8) or TP=4 / TP=8
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --tp 2 --nodes 192.0.2.12:29500 \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

### 3.3 Lossless `0-ULP` `BF12` Reference Mode (`TP=1..8`)

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir meta-models/Muse-Glimmer-1.5-30B \
  --draft-dir meta-models/Muse-Glimmer-1.5-30B-assistant \
  --muse-stock-weights bf12 \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

---

## 4. Verification Smoke Checks (`reasoning_effort: 0` & Sampled `T > 0`)

```bash
# 1. Verify thinking disabled (`reasoning_effort: 0` -> 0 reasoning tokens)
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "Reply with OK only."}],
    "max_tokens": 16,
    "temperature": 0,
    "reasoning_effort": 0
  }'

# 2. Verify lossless sampled (`T = 1.0`) 5-layer DFlash2 decoding
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "Derive the closed-form generating function for the Catalan numbers and verify the first 5 terms."}],
    "max_tokens": 768,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "reasoning_effort": "low"
  }'
```
