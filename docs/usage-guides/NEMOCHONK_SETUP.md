# NemoChonk (`NemoChonk-Nano-95B-A7B` + `DWarp-v2.5` & `NemoChonk-Flash-422B-A24B` Pruned/Stock `MXFP4`) — step-by-step setup

This guide walks through bringing up both **[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** (`95B` total / `7B` active) and **[doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4)** / **[mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)** (`422B` total / `24B` active) on **VeloEngine** (`velo_inference v0.9.0+`) across **`TP = 1, 2, 3, 4, 6, 8`** (and `PP = 2`) on NVIDIA GB10 / DGX Spark and discrete NVIDIA RTX Blackwell GPUs.

> **Highlights in `VeloEngine v0.9.0`:**
> - **Full Native Hybrid `GDP-J3 + DSA MQA + Wide Residual + Latent-MoE + 30L Pixtral Vision` Engine:**
>   - Tensor-Core / Split-K lossless `DSA MQA`, FP8 TC batched indexer with Box+Ball pruning, Hydragen shared-prefix decode, read-only `GDP/SIMT16`, `BM=32` dense split-K, `MXFP4 NT=2` swizzled grouped MoE, `BF16` wire + `DPDL` + `SP` prefill + `EP2D` / circulant EP, and `32`-lane continuous batching (`--max-batch 32`).
> - **Custom `DWarp v2.5 + OPQSpec NVFP4` Drafter for `Nano-95B-A7B` ([`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25)):**
>   - Post-Layer-0 slot & sampling conditioning + `DSA-Global` (`>2,500` tok) + `SoftCarry`, shipping **both** `OPQSpec NVFP4` (`--df2-dtype nvfp4`, `0.58 GiB` VRAM, `51.3 tok/s` long-DSA `T=1.0`, `59.9 tok/s` code `T=1.0`) and `BF16`/`BF12` (`331.2 tok/s` `c=32` at `TP=1`, **`576.7 tok/s`** at `TP=2`, **`640.9 tok/s` `c=32` & `136.9 tok/s` `16K` `T=1.0`** at `TP=4`)!
> - **Pruned `206.5 GiB` `Flash-422B-A24B` Pack ([`doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4)):**
>   - Cuts `-34.03 GiB` (`240.53 -> 206.50 GiB`) via exact ReLU² cubic output-energy pruning on 16 early MoE layers (`< 0.40%` max layer energy drop, `100%` untouched late MoE, `MTP.0`, dense `BF16`, and Pixtral vision), unlocking comfortable **2-node `TP=2` GB10 serving** (`~97 GiB/rank` with `--dense-dtype mxfp8`) and scaling across `TP = 2, 3, 4, 6, 8`!

---

## 1. Verified Public Model & Drafter Packs on Hugging Face

### Part A — `NemoChonk-Nano-95B-A7B` (`59.0 GiB`, Fits `1× GB10` or `1× 96 GB RTX PRO 6000` Solo!)

| Hugging Face Repository | Role & Format | On-Disk Size | Notes |
| :--- | :--- | :---: | :--- |
| **[`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** *(Target)* | Official Stock OCP `MXFP4` MoE + `BF16` dense + 30L Pixtral Vision + built-in `mtp_layers.0` | **`58.98 GiB`** | Runs `TP=1..8` (`bf12` lossless dense default, or `--dense-dtype mxfp8`) |
| **[`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25)** *(Recommended Drafter)* | **DWarp v2.5** (`model.safetensors` `BF16` + `nvfp4.safetensors` `OPQSpec NVFP4` `prot=4`) | **`1.30 GiB`** | Use `--df2-dtype nvfp4` for `0.58 GiB` interactive `TP=1`, or default `bf12` for `c=32` / `TP=2..4` |
| **[`tlwu/NemoChonk-Nano-95B-A7B-UBTree`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-UBTree)** *(Alt Drafter)* | `UBTree` block-diffusion speculator (`b=6`, `tree=8`) | `1.04 GiB` | Compatible via `--draft-dir` |
| **[`tlwu/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2)** / **[`TensorFold/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2)** / **[`DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2`](https://huggingface.co/DominicVonk/NemoChonk-Nano-95B-A7B-DFlash2)** | Community `DFlash2` speculators | `~1.0–1.1 GiB` | Auto-detected via `--draft-dir` |

*(You may also omit `--draft-dir` completely to run `Nano-95B`'s built-in `mtp_layers.0` multi-step `MTP` drafter!)*

### Part B — `NemoChonk-Flash-422B-A24B` (`206.5 GiB` Pruned / `240.6 GiB` Stock)

| Hugging Face Repository | Role & Format | On-Disk Size | Topologies |
| :--- | :--- | :---: | :--- |
| **[`doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4`](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4)** *(Recommended)* | Early-layer (`L05..L40`) ReLU² energy-pruned OCP `MXFP4` (`-34.0 GiB`) + untouched `L42..L86`, `MTP.0`, dense `BF16` & 30L Pixtral ViT | **`206.50 GiB`** | **`TP=2, 3, 4, 6, 8`** (`TP=1` via `--expert-tier auto`) |
| **[`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview)** | Official Stock Unpruned OCP `MXFP4` + `BF16` dense + 30L Pixtral ViT + `MTP.0` | `240.57 GiB` | `TP=3, 4, 6, 8` (`TP=1/2` via `--expert-tier auto`) |

---

## 2. Download Commands (Head Only)

```bash
# Option A: NemoChonk-Nano-95B-A7B + our DWarp v2.5 + OPQSpec NVFP4 drafter (60.3 GiB total)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview
hf download doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25

# Option B: NemoChonk-Flash-422B-A24B Pruned MXFP4 (206.5 GiB; includes built-in MTP.0 + Pixtral vision)
# hf download doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4
```

---

## 3. Launch Recipes (`256K` Context, `64K` Max Output, `32` Lanes, Port `9000`)

### 3.1 `NemoChonk-Nano-95B-A7B` — Single GB10 (`TP=1`) or `1× 96 GB RTX PRO 6000`

```bash
# Interactive / T>0 recommended: OPQSpec NVFP4 drafter (0.58 GiB VRAM, 48.8-59.9 tok/s Code T=1.0, 273 tok/s c=32)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --draft-dir doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --df2-dtype nvfp4 --df2-block 6 --df2-tree 8 --df2-cand-sel on \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(For peak `c=32` batch throughput on `TP=1` — `331.2 tok/s` `T=1.0` / `352.3 tok/s` `T=0.0` — omit `--df2-dtype nvfp4` to run the `BF12` drafter path.)*

### 3.2 `NemoChonk-Nano-95B-A7B` — Multi-Node `TP=2` / `TP=4` (`640.9 tok/s` `c=32` @ `T=1.0`)

Start `velo_inference --node --port 29500` on each peer machine first:

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --draft-dir doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --df2-block 6 --df2-tree 8 --df2-cand-sel on \
  --kv-pool lazy --kv-pool-gb 24 --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```

### 3.3 `NemoChonk-Flash-422B-A24B-Pruned-MXFP4` — `TP=2`, `TP=4`, or `TP=8` (Built-In `MTP` + Pixtral Vision)

```bash
# TP=2 (2x 128 GB GB10 — ~97.1 GiB/rank with --dense-dtype mxfp8 + lazy FP8 KV)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 2 --nodes 192.0.2.12:29500 \
  --dense-dtype mxfp8 --kv-cache fp8 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536

# TP=4 or TP=8 (lossless bf12 dense + bf12 KV, ~48.6 GiB/rank at TP=4 / ~24.3 GiB/rank at TP=8)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(On smaller discrete RTX Blackwell setups such as `1× 32 GB RTX 5090` with `96+ GiB` Host DDR5 for `Nano-95B`, or `2× 96 GB RTX PRO 6000` with `256+ GiB` DDR5 for `Flash-422B`, add `--expert-tier auto` to enable L1 VRAM + L2 DDR5 tiered MoE expert streaming!)*

---

## 4. Verification Smoke Checks (`reasoning_effort: 0` & Sampled `T > 0`)

```bash
# 1. Verify thinking disabled (`reasoning_effort: 0` -> 0 reasoning tokens)
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Reply with READY only."}],
    "max_tokens": 16,
    "temperature": 0,
    "reasoning_effort": 0
  }'

# 2. Verify lossless sampled (`T = 0.8`) DWarp v2.5 / MTP decoding
curl -sf http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Write a SIMD-friendly C++20 radix sort for uint64_t keys."}],
    "max_tokens": 1024,
    "temperature": 0.8,
    "top_p": 0.95,
    "reasoning_effort": "low"
  }'
```
