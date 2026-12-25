# Best ways to run — all supported models & recommended recipes (`v0.9.0`)

Copy-paste launch recipes and verified public Hugging Face sources for **every model family and target + drafter combination** supported on **VeloEngine `v0.9.0`** (`velo_inference`, single unified Blackwell codebase supporting both **NVIDIA GB10 / DGX Spark `aarch64-sm121`** and **PREVIEW discrete NVIDIA RTX / RTX PRO Blackwell `x86_64-sm120f`**).

> **New in `v0.9.0` — PREVIEW - BETA Features:**
> - **[Cognitive Runtime (`--cognitive-anti-spin`, `--cognitive-max-think`, `--cognitive-lookup`)](../COGNITIVE_PREVIEW.md):** Zero-VRAM dual-mode spin rescue (`+27.7` to `+38.9 pts`, `2.29×` faster at 8K), soft+hard thinking budget guardrail, and `13.5M` CPU-native mid-thought epistemic Web-RAG (`100%` multi-hop vs `60%` Pre-Turn RAG).
> - **[Discrete NVIDIA RTX / RTX PRO Blackwell (`x86_64-sm120f`)](../RTX_BLACKWELL_PREVIEW_OVERVIEW.md):** Single-host PCIe `TP=1/2/4` (`ipc-p2p` / `ipc-shm`), zero-copy Host-DDR5 PLE offload, and **`13/13` Tiered MoE Streaming (`--expert-tier auto`)** (`154 GiB` `Inkling-2-Small` on `1× 32 GB RTX 5090` @ `15.5 tok/s`; `Qwen4-35B VeloQ2-4.00bpw` up to `664 tok/s` `TP=1` / `1,519 tok/s` `c=32` `TP=2`).

---

## Complete Model Setup Index (`v0.9.0` — All Public on Hugging Face)

| Model Family | Recommended Sources (Verified Public on Hugging Face) | Supported Topologies & Measured Speed Highlights | Detailed Setup Guide |
| :--- | :--- | :--- | :--- |
| **GLM-5.3-Flash & GLM-5.3** *(MLA + DSA + KDA MoE: `VeloQ1 2.25 bpw`, `EXL3` & Stock `BF16` + `DFlash2-LiteTree` / Native `MTP`)* | [**doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw**](https://huggingface.co/doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw) (`97.6 GiB`, **Fits 1× GB10!**) · [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) + [**doth4580/GLM-5.3-Flash-DFlash2-LiteTree**](https://huggingface.co/doth4580/GLM-5.3-Flash-DFlash2-LiteTree) (`2.19 GiB`) | **TP=1 (`41.8` `T=0.6`, `256K` ctx), TP=2/4 (`107.2` `T=0.6`), TP=8 (`150.7` `T=0.6` / `117.5` `T=1.0` / `155.0` `T=0.0`, `8.4 s` warm boot)** | [GLM_53_FLASH_SETUP.md](GLM_53_FLASH_SETUP.md) |
| **Tencent Hy4-flash** *(42L Hybrid Indexed-Sparse MLA + SWA-512 + IHC4 + Latent-MoE + 4L External Engram + ViT + Bundled 5L `DFly2` `DWarp`)* | [**doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality**](https://huggingface.co/doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality) (`70.6 GiB`) · [**doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed**](https://huggingface.co/doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed) (`47.0 GiB`) + [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) *(4 Engram shards auto-discovered from HF cache)* | **TP=1 (`39.1` Code `T=0.7`, `320K` ctx), TP=2 (`63.5` Code `T=0.7` / `70.5` `c=4` / `76.0` `c=8`), TP=4/6/8** | [HY4_FLASH_SETUP.md](HY4_FLASH_SETUP.md) |
| **Mistral NemoChonk** *(Nano-95B-A7B & Flash-422B-A24B Hybrid GDP-J3 + DSA + Latent-MoE + Pixtral Vision + `DWarp-v25`)* | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) + [**doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25**](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25) (`1.30 GiB`) · [**doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4**](https://huggingface.co/doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4) (`206.5 GiB`) · [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | **Nano-95B: TP=1 (`59.9` C `T=1.0` / `331.2` `c=32`), TP=2 (`576.7` `c=32`), TP=4 (`136.9` 16K / `640.9` `c=32` `T=1.0`), TP=8 · Flash-422B: TP=2..8** | [NEMOCHONK_SETUP.md](NEMOCHONK_SETUP.md) |
| **Meta Muse-Glimmer-1.5-30B** *(52L Dense 30B Multimodal Text/Image/Video: `NVFP4` & `BF16`/`BF12` + Official 5L `DFlash2` Assistant)* | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) (`17.0 GiB`) · [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) + [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) (`1.75 GiB`) · [BF16 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | **TP=1 (`103–110` Math / `61–75` Code, fits `24 GB+` RTX too!), TP=2 (`184.5` Math / `118.1` Code / `241–250` `c=8`), TP=4/8 (`256K`–`1M` ctx, 50L Image/Video ViT)** | [MUSE_GLIMMER_SETUP.md](MUSE_GLIMMER_SETUP.md) |
| **Qwen4-35B-A3B** *(`VeloQ2` 3-Tier Ladder, `VeloQ1`, `Asym-TFQ5` 5-Tier Ladder, Stock `FP8`/`BF16` & `RadixArk` NVFP4 + `DotH-DWarp-v2-VeloQ2-PQD` / `DWarp-v2`)* | [**doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw**](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw) (`32.5 GiB`, **Recommended**) · [**VeloQ2-4.50bpw-bf16ple**](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ2-4.50bpw-bf16ple) · [VeloQ2-3.67bpw-rt-bf16ple](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ2-3.67bpw-rt-bf16ple) · [VeloQ1-3.35bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-3.35bpw) · [VeloQ1-2.26bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw) · [Asym-TFQ5 2.33..4.00bpw](https://huggingface.co/doth4580/Qwen4-35B-A3B-Asym-TFQ5-4.00bpw) · [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) · [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) + [**DotH-DWarp-v2-VeloQ2-PQD-NVFP4**](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4) · [DotH-DWarp-v2-NVFP4](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4) | **GB10 TP=1..8 (`107–149` `TP=1`, `232` C `TP=2`, `235–304` `TP=8`, `1M` SealKV) · RTX 5090 `TP=1`: `518–664` (`1,217` `c=16`) / `TP=2`: `1,519` `c=32` · PRO 6000 `TP=2`: `518–577`** | [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md) |
| **DeepSeek-V4.1-Flash** *(`1214 VeloQ1 2.50 bpw`, `1017 EXL3 2.9 bpw + Engram`, & Stock Native `1214`/`1017`)* | [**doth4580/DeepSeek-V4.1-Flash-1214-VeloQ1-2.50bpw**](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1214-VeloQ1-2.50bpw) + [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram](https://huggingface.co/doth4580/DeepSeek-V4.1-Flash-1017-Mia-EXL3-2.9bpw-Engram) · [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | **TP=1 Solo Tiered (`8.0` C / `56.1` `c=32` on 1× GB10!), TP=2/3/4/6, TP=8 (`141.5` `T=0` / `149.3` `T=0.85`, `6,864 pf_tok/s`, `1M` ctx)** | [DEEPSEEK_V41_FLASH_SETUP.md](DEEPSEEK_V41_FLASH_SETUP.md) |
| **Google Gemma 4** *(31B Dense `VeloQ1-7.83bpw`, NVFP4, EXL3 `mul1` & 26B-A4B MoE + DFlash / DFlash2)* | [**doth4580/Gemma-4-31B-it-VeloQ1-7.83bpw**](https://huggingface.co/doth4580/Gemma-4-31B-it-VeloQ1-7.83bpw) (`30.4 GiB`, Gold-BF16 Attn/ViT/Head) · [RedHatAI/gemma-4-31B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-31B-it-NVFP4) + [z-lab/gemma-4-31B-it-DFlash](https://huggingface.co/z-lab/gemma-4-31B-it-DFlash) · [RedHatAI/gemma-4-26B-A4B-it-NVFP4](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-NVFP4) + [z-lab/gemma-4-26B-A4B-it-DFlash](https://huggingface.co/z-lab/gemma-4-26B-A4B-it-DFlash) | **TP=1..8 (`73.7` `TP=4` `T=0.8` VeloQ1 31B; `120.9` / `580` `c=8` 31B NVFP4; `240.1` / `1,107` `c=8` 26B-A4B `TP=8`)** | [GEMMA_4_SETUP.md](GEMMA_4_SETUP.md) |
| **Qwen3.8-27B** *(`VeloQ1-4.50bpw`, NVFP4, FP8 & EXL3 `1.5..3.5bpw` + DFlash 2)* | [**doth4580/Qwen3.8-27B-VeloQ1-4.50bpw**](https://huggingface.co/doth4580/Qwen3.8-27B-VeloQ1-4.50bpw) (`18.6 GiB`) · [doth4580/Qwen3.8-27B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.8-27B-NVFP4-FULL) · [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) + [doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED](https://huggingface.co/doth4580/Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED) | **TP=1 (`59.1` `T=0.6`), TP=2/4 (`70–88`), TP=8 (`190.3` `T=0.6`), 4× RTX PRO 6000 (`249.3` `T=0` / `736` `c=32`)** | [QWEN_27B_SETUP.md](QWEN_27B_SETUP.md) |
| **Qwen3.5 / Qwen3.6 & `Loyal-6GB` Ternary** *(`Qwen3.6-35B VeloQ1-3.35bpw`, `Loyal-6GB Q2`, `0.8B..122B`, `Ornith`, `KAT-Coder`, `VeriLoop`)* | [**doth4580/Qwen3.6-35B-A3B-VeloQ1-3.35bpw**](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-VeloQ1-3.35bpw) (`16.6 GiB`) · [**doth4580/Loyal-6GB-Q2-Ternary**](https://huggingface.co/doth4580/Loyal-6GB-Q2-Ternary) (`~6 GiB` 27B H1024 Q2) · [Qwen3.6-35B-A3B-NVFP4-FULL](https://huggingface.co/doth4580/Qwen3.6-35B-A3B-NVFP4-FULL) + [z-lab/Qwen3.6-35B-A3B-DFlash](https://huggingface.co/z-lab/Qwen3.6-35B-A3B-DFlash) | **Qwen3.6 VeloQ1: TP=1 (`171–198`, `633` `c=32` `T=0.7`), TP=2..8 (`290` `TP=8`) · Loyal-6GB: TP=1..4 (`~6 GiB` 27B)** | [QWEN_35_36_FAMILY_SETUP.md](QWEN_35_36_FAMILY_SETUP.md) |
| **MiniCPM5-15B-A2.5B** *(`VeloQ1-4.00bpw`, `Asym-TFQ5-3.00bpw` & `BF16` + `SealKV 512K` + `DotH-DWarp-v1`)* | [**doth4580/MiniCPM5-15B-A2.5B-VeloQ1-4.00bpw**](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-VeloQ1-4.00bpw) (`9.04 GiB`, `KL=0.0237`) · [Asym-TFQ5-3.00bpw](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw) (`8.01 GB`) · [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) + [doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1](https://huggingface.co/doth4580/MiniCPM5-15B-A2.5B-DotH-DWarp-v1) | **TP=1 (`357 tok/s` `T=1.0`, `775` `c=32`), TP=2..8 (`682` math / `473` think), 8-Box Elastic Pool (`2,351 tok/s` `c=32`)** | [MINICPM5_SETUP.md](MINICPM5_SETUP.md) |
| **Inkling-2-Small** *(`VeloQ1 2.00 bpw` `154 GiB` + Bundled 5L/8-tap MTP + 23L Vision)* | [**doth4580/Inkling-2-Small-VeloQ1-2.00bpw**](https://huggingface.co/doth4580/Inkling-2-Small-VeloQ1-2.00bpw) (`154 GiB`) | **Solo `1× RTX 5090` Tiered (`15.5 tok/s` `DSpark`), `2× RTX PRO 6000` (`182–252` C / `432` `c=3`), GB10 `TP=1..8` (`94.6` / `115.7` math / `266` `c=8`)** | [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md) |
| **Inkling-2-Mini (+ DotH-DWarp-v1)** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) + [doth4580/Inkling-2-Mini-DotH-DWarp-v1](https://huggingface.co/doth4580/Inkling-2-Mini-DotH-DWarp-v1) | **TP=1..8 + Elastic Pool (`168` med `TP=4`, `647` `c=8`)** | [INKLING_2_MINI_SETUP.md](INKLING_2_MINI_SETUP.md) |
| **Qwen3.8-Flash-Next EXL3** *(`1.66..6.05 bpw` + `DotH-MTP` / `DFlash2`)* | [doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-3.05bpw-DotH-MTP) · [4.05bpw](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-EXL3-4.05bpw-DotH-MTP) · [1.66bpw](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-DotH-MTP-EXL3-1.66bpw) | **TP=1, TP=2, TP=4 (`127.7` / `113.5` `T=0.85`), TP=6, TP=8 (`282.3` `c=8`, `4,209 pf_tok/s`)** | [QWEN_38_FLASH_NEXT_SETUP.md](QWEN_38_FLASH_NEXT_SETUP.md) |
| **Qwen3.8-Flash-Next FP4-Local** *(+ DotH-MTP Sidecar)* | [doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP](https://huggingface.co/doth4580/Qwen3.8-Flash-Next-FP4-Local-DotH-MTP) · [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | **TP=1, TP=2, TP=4, TP=6, TP=8 (`95.3` / `4,300 pf_tok/s`)** | [QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md](QWEN_38_FLASH_NEXT_FP4_LOCAL_SETUP.md) |
| **Ling-3.2-Air** *(NVFP4 & Stock FP8 + Bundled NextN v2)* | [timbuksu/Ling-3.2-Air-NVFP4](https://huggingface.co/timbuksu/Ling-3.2-Air-NVFP4) · [inclusionAI/Ling-3.2-air](https://huggingface.co/inclusionAI/Ling-3.2-air) | **TP=1..8 (`175.7` `TP=8`, `1,015` `c=32` `DP2×TP4`)** | [LING_32_AIR_SETUP.md](LING_32_AIR_SETUP.md) |
| **Naive-N0.5-Flash EXL3 (+ FP8 Draft)** *(309B MoE)* | [doth4580/Naive-N0.5-Flash-EXL3-3.5bpw](https://huggingface.co/doth4580/Naive-N0.5-Flash-EXL3-3.5bpw) + [NaiveAI/Naive-N0.5-Flash-FP8-Draft](https://huggingface.co/NaiveAI/Naive-N0.5-Flash-FP8-Draft) | **TP=1 Solo Tiered (`--expert-tier auto`), TP=2..8 (`80.8` `T=0.85` / `134.6` `c=4`)** | [NAIVE_N0.5_FLASH_SETUP.md](NAIVE_N0.5_FLASH_SETUP.md) |
| **RecursiveSI Flint 1.1** *(39.8B-A2.5B `Asym-TFQ5`, `NVFP4`, `Bf12` + `Flint-DFlash2`)* | [doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw](https://huggingface.co/doth4580/Flint-v1.1-Asym-TFQ5-3.0bpw) · [RecursiveSI/flint-v1.1-nvfp4](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4) + [incoai/Flint-DFlash2](https://huggingface.co/incoai/Flint-DFlash2) | **TP=1 (`161–185 tok/s` math `T=1.0`, `256` `B=4`), TP=2..8** | [FLINT_V11_SETUP.md](FLINT_V11_SETUP.md) |
| **Amazon Ergo** *(1.1T / 56.9B `Asym-TFQ5` + `SealKV` & MXFP4 + `Ergo-DSpark`)* | [doth4580/Ergo-Asym-TFQ5-3.0bpw](https://huggingface.co/doth4580/Ergo-Asym-TFQ5-3.0bpw) (`426.4 GiB`) · [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) + [Amazon-FMR/Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark) | **TP=4 (`20–27`), TP=6 (`29–35`), TP=8 (`35–51 tok/s`, `726 pf_tok/s`, `131K` SealKV)** | [ERGO_SETUP.md](ERGO_SETUP.md) |
| **Kimi-K3.1-Pro** *(~2.8T `VeloQ1-1.86bpw` + `KDA` + `DSA` + `MoonViT-V2` + `DSpark-CHALICE-NVFP4`)* | [**doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw**](https://huggingface.co/doth4580/Kimi-K3.1-Pro-VeloQ1-1.86bpw) (`665.4 GiB`) + [**doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4**](https://huggingface.co/doth4580/Kimi-K3.1-Pro-DSpark-CHALICE-NVFP4) (`1.52 GiB`) | **TP=8 (`32.2–45.6` solo `T=1.0`, `75.0–80.3` `c=8`, `782 pf_tok/s`, `256K` ctx / `64K` out, GPU `MoonViT-V2`)** | [KIMI_K31_PRO_SETUP.md](KIMI_K31_PRO_SETUP.md) |
| **Tencent Hy3** *(295B-A21B NVFP4)* | [doth4580/Tencent-Hy3-295B-A21B-NVFP4](https://huggingface.co/doth4580/Tencent-Hy3-295B-A21B-NVFP4) | **TP=2 (`~25 tok/s`, `256K` ctx)** | [HY3_SETUP.md](HY3_SETUP.md) |

---

## Before You Start

1. **One-line install (auto-detects `aarch64` GB10 vs `x86_64` RTX Blackwell PREVIEW):**
   ```bash
   curl -fsSL https://raw.githubusercontent.com/sf-stav/VeloEngine/main/install.sh | sh
   ```
   Self-update later on any platform with `velo_inference --update`.
2. **Start peer nodes once (multi-node GB10 or multi-GPU single-host RTX TP=2/4):**
   ```bash
   # Multi-node GB10 peer:
   velo_inference --node --port 29500

   # Single-host RTX Blackwell peer (e.g. GPU 1):
   velo_inference --node --cuda-device 1 --port 29501 --discovery-port 29481 &
   ```
3. **Download models on the head only (or pass a cached Hugging Face `org/repo` ID directly to `--model-dir` / `--draft-dir`!):** You never copy models or drafters to peer nodes — the head ships each rank's required shards automatically into `~/.cache/gb10_tp` (see [MANAGING_CACHE.md](MANAGING_CACHE.md)).
4. **Universal `32`-lane concurrency & `256K`+ defaults:** Every serving family supports `--max-batch 1..=32` (use `--kv-pool lazy --kv-pool-gb <N>` so idle lanes cost zero KV VRAM), lossless `temperature > 0` speculative decoding, and universal `reasoning_effort` (`0`, `"none"`, `"low"`, `"medium"`, `"high"`).

---

## Quick-Start Launch Recipes (`v0.9.0` Highlights)

### 1. Qwen4-35B-A3B `VeloQ2-4.00bpw` + `DotH-DWarp-v2-VeloQ2-PQD-NVFP4` (`TP=1..8` GB10 & `1×/2×/4×` RTX Blackwell)

```bash
hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw --local-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw
hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 --local-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4

# Single box (1x GB10 OR 1x RTX PRO 6000 OR 1x 32 GB RTX 5090 — --ple-offload auto maps PLE to Host DDR5 on 32 GB!)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 \
  --dense-dtype auto --ple-offload auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 32 \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536 \
  --prefix-cache on --prefix-pool-gb 32 --thermal-guard off
```
*(On `1× 32 GB RTX 5090`, lower `--kv-pool-gb 6 --prefix-pool-gb 4` for `518–664 tok/s` Code and `1,217 tok/s` `c=16`! Add `--cognitive-anti-spin on` to enable zero-VRAM reasoning spin rescue; see [QWEN4_35B_SETUP.md](QWEN4_35B_SETUP.md).)*

### 2. GLM-5.3-Flash `VeloQ1-2.25bpw` + `DFlash2-LiteTree` (`TP=1..8` — Fits on ONE GB10!)

```bash
hf download doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw
hf download doth4580/GLM-5.3-Flash-DFlash2-LiteTree

# Single 128 GB GB10 (TP=1 — 97.6 GiB pack, 41.8 tok/s @ T=0.6, 256K ctx, 32 lanes)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/GLM-5.3-Flash-VeloQ1-2.25bpw \
  --draft-dir doth4580/GLM-5.3-Flash-DFlash2-LiteTree \
  --glm53-litetree auto \
  --kv-cache fp8 --kv-pool lazy --prefix-cache on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(Add `--tp 8 --nodes ... --kv-cache bf12` for `150.7 tok/s` `T=0.6` / `117.5 tok/s` `T=1.0` / `155.0 tok/s` `T=0.0`; see [GLM_53_FLASH_SETUP.md](GLM_53_FLASH_SETUP.md).)*

### 3. Tencent Hy4-flash `VeloQ1-3.35bpw-Quality` / `2.00bpw-Speed` (`TP=1..8` + Zero-Duplication HF-Cache Engram)

```bash
hf download doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality
hf download tencent/Hy4-flash --include "model-0000[1-4]-of-00148.safetensors"

# Single GB10 (TP=1 — 39.1 tok/s Code @ T=0.7, bundled zero-retrain 5L DFly2 DWarp, auto-discovers Engram shards!)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/Hy4-flash-VeloQ1-3.35bpw-Quality \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536
```
*(Swap to `doth4580/Hy4-flash-VeloQ1-2.00bpw-Speed` (`47.0 GiB`) for maximum single-box KV headroom or add `--tp 2|4|8 --nodes ...` for `63.5 tok/s` Code / `76.0 tok/s` `c=8` on `TP=2`; see [HY4_FLASH_SETUP.md](HY4_FLASH_SETUP.md).)*

### 4. Mistral NemoChonk-Nano-95B (`+ DWarp-v25`) & NemoChonk-Flash-422B (`Pruned-MXFP4`)

```bash
# Flash-422B-A24B Pruned-MXFP4 (206.5 GiB, TP=2..8 — built-in MTP.0 + 30L Pixtral Vision)
hf download doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4

velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir doth4580/NemoChonk-Flash-422B-A24B-Pruned-MXFP4 \
  --tp 4 --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500 \
  --kv-cache bf12 --kv-pool lazy \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --thermal-guard off
```
*(For `mistralai/NemoChonk-Nano-95B-A7B-Preview` + `doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25` at `59.9 tok/s` Code `TP=1` / `331.2` `c=32` `TP=1` / `640.9` `c=32` `TP=4`, see [NEMOCHONK_SETUP.md](NEMOCHONK_SETUP.md).)*

### 5. Meta Muse-Glimmer-1.5-30B-NVFP4 + Official 5-Layer `DFlash2` Assistant (`TP=1..8`, Multimodal Image/Video)

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant

velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-dir meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --kv-cache bf12 --kv-pool lazy --prefix-cache on \
  --json-schema-enforce on \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536
```
*(See [MUSE_GLIMMER_SETUP.md](MUSE_GLIMMER_SETUP.md) for BF16/`BF12`, `24 GB+` RTX Blackwell, and multi-node `TP=2/4/8` recipes.)*

### 6. DeepSeek-V4.1-Flash (`1214 VeloQ1 2.50 bpw` & `1017 EXL3 2.9 bpw + Engram`)

```bash
# TP=8 peak decode (141.5 T=0 / 149.3 T=0.85, 6,864 pf_tok/s, 1M context)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./DeepSeek-V4.1-Flash-1214-VeloQ1-2.50bpw \
  --max-batch 32 --kv-pool lazy --kv-pool-gb 48 \
  --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on --tp 8 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --thermal-guard off
```
*(Or run `378 GiB` `DeepSeek-V4.1-Flash-1214-VeloQ1-2.50bpw` Solo `TP=1` on ONE `128 GB` GB10 via `--expert-tier auto`; see [DEEPSEEK_V41_FLASH_SETUP.md](DEEPSEEK_V41_FLASH_SETUP.md).)*

### 7. Frontier Tiered MoE Unlock: `154 GiB` `Inkling-2-Small-VeloQ1-2.00bpw` on `1× 32 GB RTX 5090` (or `TP=2..8`)

```bash
# 1x 32 GB RTX 5090 + Host DDR5 (`154 GiB` = 4.8x GPU VRAM! 15.5 tok/s Code w/ bundled FP8 DSpark, 0.00 GB NVMe decode!)
velo_inference --server --cuda-device 0 --host 0.0.0.0 --port 9000 \
  --model-dir ./Inkling-2-Small-VeloQ1-2.00bpw \
  --expert-tier auto --kv-cache nvfp4 --kv-pool lazy --kv-pool-gb 2 \
  --max-batch 2 --max-seq-len 65536 --max-tokens 32768 --mtp on
```
*(See [INKLING_2_SMALL_SETUP.md](INKLING_2_SMALL_SETUP.md) for `2× 96 GB RTX PRO 6000` `TP=2` at `182–252 tok/s` Code / `432 tok/s` `c=3` and `8× GB10` `TP=8` at `115.7 tok/s` math.)*

### 8. Dense & Ultra-Compact Models (`Gemma-4-31B VeloQ1`, `Qwen3.8-27B VeloQ1`, `Loyal-6GB Q2 Ternary`, `MiniCPM5 VeloQ1`)

```bash
# Gemma 4 31B-it VeloQ1-7.83bpw (Gold-BF16 Attention/ViT/Head + CHALICE-NVFP4 MLP) + DFlash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Gemma-4-31B-it-VeloQ1-7.83bpw \
  --draft-dir ./gemma-4-31B-it-DFlash \
  --kv-cache bf12 --kv-pool lazy --kv-pool-gb 32 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 --prefix-cache on

# Qwen3.8-27B VeloQ1-4.50bpw + DFlash2-FIXED
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen3.8-27B-VeloQ1-4.50bpw \
  --draft-dir ./Qwen3.8-27B-DFlash2-NVFP4-RTNcal-FIXED \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 32 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 --prefix-cache on

# Loyal-6GB-Q2-Ternary (~6.0 GiB rotated H1024 ternary 27B + DFlash)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Loyal-6GB-Q2-Ternary \
  --draft-dir ./Qwen3.5-27B-DFlash \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 16 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 --prefix-cache on

# MiniCPM5-15B-A2.5B VeloQ1-4.00bpw + DotH-DWarp-v1 (KL = 0.0237 nats, up to 682 tok/s TP=8 / 2,351 tok/s DP4xTP2!)
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./MiniCPM5-15B-A2.5B-VeloQ1-4.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --minicpm5-dense-dtype bf12 --minicpm5-kv-dtype sealkv-k4v2 \
  --kv-pool lazy --kv-pool-gb 32 \
  --max-batch 32 --max-seq-len 327680 --max-tokens 65536 --prefix-cache on
```

### 9. Multi-User Elastic Pool (`DP2 × TP4` / `DP4 × TP2` — Any Model Family on 4–8 Nodes)

Add `--exec-mode elastic-pool --pool-tp 4` (or `2` or `1`) on 8 nodes to split into independent TP sub-clusters behind a prefix-affinity streaming HTTP router — delivering **`+43–52%` higher `c=32` e2e throughput** and **`5.7×–10.5×` lower TTFT** than a single symmetric TP=8 group:

```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --exec-mode elastic-pool --pool-tp 2 \
  --model-dir ./MiniCPM5-15B-A2.5B-Asym-TFQ5-3.00bpw \
  --draft-dir ./MiniCPM5-15B-A2.5B-DotH-DWarp-v1 \
  --nodes 192.0.2.12:29500,192.0.2.13:29500,192.0.2.14:29500,192.0.2.15:29500,192.0.2.16:29500,192.0.2.17:29500,192.0.2.18:29500 \
  --minicpm5-dense-dtype fp8 --minicpm5-kv-dtype sealkv-k4v2 --minicpm5-moe-layout dyn-ep \
  --max-batch 32 --max-seq-len 65536 --max-tokens 65536 --thermal-guard off
```
