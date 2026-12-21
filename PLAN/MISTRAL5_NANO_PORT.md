# Mistral 5 Nano (NemoChonk-Nano-95B-A7B) — survey + port plan for veloGB10

Status: survey complete (2026-12-18). Nothing implemented yet. Branch: `feature/kv-pool-tp`
(v0.8.3 base; upstream main is at v0.8.6 and has no Mistral support either — decide whether to
rebase/merge before starting the family tree).

## 1. Target checkpoint

**Recommended NVFP4 pack for now:** `sojufx/NemoChonk-Nano-95B-A7B-Preview-NVFP4` (public,
created 2026-12-17, 66.2 GB across 4 consolidated shards: `consolidated-0000{1..4}-of-00004.safetensors`
+ `consolidated.safetensors.index.json` + `params.json` + `tekken.json` + `verification.json`).
- Same tensor names and file layout as `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral's
  consolidated checkpoint format; no config.json — everything is in `params.json`).
- Routed experts (28 MoE layers + MTP layer, `layers.N.experts.M.w1|w2.*`) are NVFP4:
  - `.weight` U8 `[N, K/2]` (two E2M1 codes/byte, low nibble = earlier element),
  - `.weight_scale` F8_E4M3 `[N, K/16]` row-major, no swizzle,
  - `.weight_scale_2` F32 `[1]` per matrix = **multiplier** (largest source block / 256).
  Dequant: `e2m1(q) * e4m3(scale) * weight_scale_2`.
- Everything else is byte-identical to Mistral's release: BF16 trunk/vision/embed/head/MTP with
  F32 `*.qscale_weight` block-32 calibrated scales on the projections Mistral quantizes to MXFP8
  (GDP, sparse attention, dense/shared FFNs, MTP linear), and 8 sparse-attention layers also carry
  `qscale_weight` on wq/wk/wv/wo/indexer.wq_b.
- `params.json` adds `quantization.routed_experts_qformat:"nvfp4"`,
  `routed_experts_source_qformat:"mxfp4"`, `routed_experts_block_size_in:16`,
  `routed_experts_scale_format:"float8_e4m3fn"`,
  `routed_experts_global_scale_format:"float32_multiplier"`,
  `converted.PackNvfp4RoutedExperts:true` (and `moe.experts_fake_quant` remains `"mxfp4"`).
- Verified on a DGX Spark in the author's vLLM recipe: 50.8 tok/s single, 121 tok/s at 4 users,
  full 1M context, vision, tools, MTP. Conversion check: 99.325% of expert blocks bit-exact vs
  source MXFP4, worst per-matrix rel-L2 9.4e-7.

Other NVFP4/FP4 candidates checked (not primary):
- `primitive-ai/NemoChonk-Nano-95B-A7B-Preview-NVFP4A16` — same consolidated layout + sm120
  recipe/patch and `sm120/convert_nvfp4.py` (use this script if we convert the archived MXFP4
  pack ourselves). Tested on RTX PRO 6000 only; 0 downloads; created Dec 18 08:21Z.
- `Xylolabs/NemoChonk-Nano-95B-A7B-Preview-NVFP4` — compressed-tensors (`nvfp4-pack-quantized`),
  quantizes routed experts **and** the 4 dense FFN blocks to FP4 with calibrated global
  weight/activation scales; has WikiText/chat KL tables (W4A16 mean KL 0.00298, W4A4 0.02599).
  Different format (not Mistral consolidated) and no Spark-specific evidence — interesting later
  for an aggressive speed lever, not the first loader target.
- `hxyulin/NemoChonk-Nano-95B-A7B-NVFP4` — lossless MXFP4→NVFP4 repack, 58.4 GiB, 15 standard
  shards, per-layer `weight_scale_2` naming, vision encoder stripped, text-only; custom engine.
- `PCIFIC/NemoChonk-Nano-5-NVFP4` — custom `.ncbin` format, not safetensors; skip.
- `pribeiro99/...-NVFP4-Thor` — same 66.3 GB files + Thor recipe; likely re-upload/mirror.
- GGUF NVFP4 repos (`Nu0p`, `WhiskyAKM`) and custom block formats (`Grawnch Weave`) — not
  usable by velo's native loaders.

Local copies: official MXFP4 preview is archived on phaethon at
`/mnt/data/model-archive/mistral-5-nano-95b-a7b-preview-mxfp4` (58 GB) and present on both Sparks
(`~/models/NemoChonk-Nano-95B-A7B-Preview`, 59 GB); phaethon also has
`mistral-5-flash-422b-a24b-preview-mxfp4`.

## 2. Architecture (from official params.json + 60,861-tensor census)

Shapes: dim 3072, `n_layers: 72` sublayer slots in **44 physical layer indices** (indices are not
contiguous; driven by `hybrid_layer_pattern`, `layer_naming_convention:"megatron"`), 44 layer
indices. Sublayers = 40 attention-like mixers + 32 FFNs:
- **32 GDP linear-attention mixers** (Gated DeltaProduct): 24 qk/v heads, qk dim 128, v dim 64,
  3 Householder factors, causal conv1d width 4, softplus decay (`decay.A_log`, `dt_bias`,
  `w_decay`), `w_beta`, output gate (`wo_gate`, Mamba2-style), `o_norm`. Tensors:
  `layers.N.attention.{wq,wk,wv,wo,w_beta,w_decay,wo_gate,q/k/v_conv1d,o_norm,decay.*}`.
- **8 DSA NoPE sparse MQA mixers** (layers 5,12,21,30,39,48,57,64 and MTP layer): 16 query heads,
  1 KV head, head_dim 256, NoPE, top_k 2048, FP8 indexer (4 heads × dim 128, q_input_norm,
  k_norm, weights_proj, wq_b/wk), `dsa.sharing` per-layer list, `fp8_kv_cache:true`,
  `fp8_indexer:true`, `match_nope:true`. Tensors: `attention.{wq,wk,wv,wo}`, `attention.indexer.*`.
- **28 shortcut latent MoE FFNs**: 512 routed experts, top-10, latent dim 768, expert hidden 4096,
  routed_scale 3.16, `renorm_strategy: NORMALIZED_SIGMOID`, `use_load_balancing_bias: true`
  (`router_biases` in score space), shared expert ×1, latent down/up projection with RMSNorm
  (`routed_expert_{down,up}_proj`, `routed_expert_norm`, `shortcut_moe_pre_norm`,
  `shortcut_moe_reader.read_logit`), clamped squared-ReLU (scale 16: `ffn_type: squared_relu`,
  `squared_relu_tanh_clamp_scale: 16.0`). Tensors: `gate.weight`, `router_biases`,
  `shared_experts.w{1,2}`, `experts.M.w{1,2}`.
- **4 dense squared-ReLU FFNs**: `layers.N.ffn.ffn.w{1,2}` (indices 1,3,69,71).
- **Wide residual**: 3-stream BF16 residual (`num_residuals: 3`, retention `write_init 0.01`,
  `max_forget 0.1`), per-sublayer `attention_connection` / `ffn_connection`
  `.reader.read_logit` [3], `.writer.write_logit` [3], `.writer.discount.retention_logit` [3];
  final `wide_residual_readout.read_logit` [3]. `residual.wide_embedding:false`,
  `residual_discount:null`.
- **MTP**: 1 layer (`depth: 3`), DSA + MoE + shared expert + `mtp_linear`, `mtp_norm*`,
  `target_activation_layers:"-1"`, `norm_strategy:"megatron"`, `is_moe:true`,
  `shortcut_moe:true`. MTP KV cache is BF16 per params.json.
- **Vision**: Pixtral 30-layer ViT (`hidden 2048`, 16 heads, 6144 SwiGLU, patch 14, image max
  1540, spatial merge 2×2, patch conv, interleaved complex 2D RoPE, GeLU-tanh projector,
  `pre_mm_projector_norm`, `vision_language_adapter.w_in/w_out`, `patch_merger`); image tokens
  10/12/13.
- **Tokenizer/chat**: `tekken.json` (Tekken v15, 262144 vocab), Mistral v15 wire format
  (`[INST]`, `[THINK]..[/THINK]`, `[TOOL_CALLS]..[ARGS]`, `[MODEL_SETTINGS]`),
  `reasoning_effort` low/high/max (default max in our recipe), recommended sampling
  temp 1.0 / top_p 1.0 / min_p 0.005.
- Context: max_position_embeddings 1,048,576; cos/sin rope_theta 10,000 for DSA; vocab 262,144;
  `unemb_logits_in_fp32:true`.

## 3. What veloGB10 already has (and the gaps)

Existing assets to reuse:
- **NVFP4 is already first-class in the engine.** `W::Nvfp4` / `W::Nvfp4Raw` (`src/gpu/mod.rs`),
  loaders for ModelOpt triples (`weight` U8 + `weight_scale` E4M3 + `weight_scale_2` multiplier)
  at `src/gpu/load.rs:1884`, per-expert NVFP4 stacking at `src/gpu/load.rs:929`,
  `src/dsv4_moe.rs` (`fuse_nvfp4` + `repack_nvfp4_mma`), `src/mxfp4.rs` (OMMA `mxf4nvf4`
  repack), `src/w4a4.rs` + `kernels/gpu_w4a4.cu`, `kernels/gpu_batch/{09_gemm_mma_fp4,
  11_moe_fp4_warp_tc,12_moe_fold_descriptor}.cuh` (`gemm_moe_mma_fp4`,
  `gemm_moe_grouped_mma_fp4`), `kernels/gpu_gemma4/60_nvfp4.cuh` (W4A4 prefill + grouped GEMV),
  `kernels/gpu_flint/10_nvfp4_gemm.cuh` (W4A16 NVFP4 GEMM/MoE), `src/fp4l` (CSF codec),
  `src/ling32` ModelOpt NVFP4 loading, `src/gptq`.
- **MXFP8 block-32** path and block dequant helpers (`src/ling32/pack.rs::dequant_mxfp8`,
  `W::Fp8Blk`/`W::Fp8`), useful for the trunk's calibrated `qscale_weight` projections.
- **Family templates** (own `src/<fam>/` tree, own `kernels/gpu_<fam>.cu`, own `serve` shell,
  registered in `src/lib.rs` + `src/cli/serve.rs` + `src/family_caps.rs` + `build.rs` kernel table):
  - `src/ling32` — hybrid KDA linear attention + MLA+DSA + latent MoE + ViT + ModelOpt
    MXFP8/NVFP4, TP=1..8. Closest overall skeleton (28 files).
  - `src/kimi31` — KDA + DSA lightning indexer + Block AttnRes + latent MoE + SiTU-GLU + MoonViT
    + DSpark/MTP; 30 files / ~15k LOC, 73 kernels. Closest DSA + linear-attention kernels.
  - `src/dsv41` — DSA indexer, sparse attention, native MXFP4 MoE, vision, TP; big tree, good
    reference for band layout/tests/gates.
  - `src/gemma4` / `src/flint` / `src/inkling2` — NVFP4 dense/MoE kernels, MTP and vision.
  - Shared server shell pieces: `crate::server::{apply_common_shell, health_response,
    model_one_response}`, `family_caps`, tool scrub/trace, prefix/stage cache helpers.
- **Working oracle/reference on phaethon's Spark:** `~/chonkengine-dual-sparks` on pyrois
  (Apache-2.0 C++20/CUDA engine, 43k LOC, 66 files; source + tests) implements this exact model
  (GDP, DSA, wide residual, shortcut MoE, MTP-3, Pixtral, Tekken/Mistral v15) and currently
  serves `mistral-5-nano` TP=1 on pyrois:8002 for golden token/logit comparisons.

Gaps that need new work:
1. `src/mistral5/` family tree: `config.rs` (parse `params.json`, validate all geometry/census),
   consolidated-shard loader (`consolidated.safetensors.index.json`, 4 shards), weight binder
   supporting both official MXFP4 (`UE8M0` block-32 scales) and sojufx NVFP4 (`weight_scale_2`
   multiplier) formats, detection `is_mistral5_pack` (no `config.json`; key on `params.json`
   keys + `converted.Pack*RoutedExperts`).
2. New kernels (`kernels/gpu_mistral5.cu` bands): **GDP** (3-Householder DeltaProduct, conv1d 4,
   softplus decay, output gate, BF16 state checkpoints), **wide 3-stream residual** (reader/
   writer/retention logits, readout; not Kimi's AttnRes), **DSA MQA** (16 Q / 1 KV / head 256 /
   top-2048 + 4-head FP8 indexer with sharing + fp8 KV 528B/tok), **shortcut latent MoE**
   (latent 768 ↔ 4096 experts NVFP4, shared expert, normalized-sigmoid router + bias,
   clamped squared-ReLU, latent RMSNorm), **Pixtral-30L ViT**, **MTP-3** (1-layer DSA+MoE draft,
   CUDA-graphed draft+verify, dynamic depth/auto-nomtp).
3. Mistral MXFP8 load-time quantization using the checkpoint's F32 `qscale_weight` block-32
   power-of-two scales (reference semantics in chonkengine `kernels/linear/linear.h`:
   BF16 → E4M3FN + UE8M0 with checkpoint scales) — or a data-free quant path as fallback.
4. Tekken v15 tokenizer (`tekken.json`) + Mistral v15 chat/tool/thinking renderer
   (`reasoning_effort` low/high/max) — `src/mistral5/{tok,chat}.rs`.
5. MTP/latent engine integration: 1-layer built-in MTP at depth 3, MTP KV BF16 cache,
   spec-compatible lossless verification, plus batching/prefix cache/scheduler wiring in a
   `serve` shell (pattern on ling32/kimi31).

## 4. Phased plan (TP=1 on eous first; TP=2+ later)

**P0 — bootstrap + golden data (1-2 d)**
- Branch `feature/mistral5-nano` (decide base: current kv-pool-tp or upstream main v0.8.6).
- Stage target pack on eous (`~/models/NemoChonk-Nano-95B-A7B-Preview-NVFP4` from sojufx, 66 GB;
  eous has 535 GB free) or generate locally from archived MXFP4 with `convert_nvfp4.py`.
- Write `Mistral5Config` (params.json typed/validated), tensor census test (60,861 tensors,
  expected formats per category), `is_mistral5_pack`, dispatch stub in `cli/serve.rs` and
  `family_caps`.
- Tekken v15 tokenizer + Mistral v15 chat/tool renderer; verify token ids/prompt strings against
  chonkengine `/tokenize` and the reference encoding on prose/code/tools/thinking/vision prompts.
- Capture golden fixtures from chonkengine TP1 on pyrois: prompt token ids, greedy generations
  (prose/code/math/tool-call/JSON), sampled outputs at fixed seed, MTP drafts, needle, image
  prompt; also verify against official MXFP4 reference build.

**P1 — CPU oracles + weights (2-4 d)**
- Host dequant/req helpers: NVFP4 (`weight_scale_2` multiplier), MXFP4, MXFP8+`qscale_weight`,
  BF16/F32. Unit tests with tiny synthetic tensors + one real expert matrix.
- Per-layer CPU F32 oracles for GDP, DSA/indexer, wide residual, router/shortcut MoE (clamped
  squared-ReLU, shared), MTP, Pixtral block; compare against reference dumps.
- Loader that binds every checkpoint group to the family's device structs; supports TP slicing
  from day 1 in the design (expert/row/col layout), even if TP=1 first.

**P2 — GPU forward, TP=1 eager (5-10 d)**
- `kernels/gpu_mistral5.cu` bands, starting with simplest numerics:
  1. norms + wide-residual reader/writer + readout,
  2. GDP decode + chunked prefill,
  3. DSA MQA attention + FP8 indexer + KV pages,
  4. router (normalized sigmoid + score bias) + shared expert + NVFP4 routed expert grouped MoE,
  5. dense FFN + lm_head + sampling,
  6. MTP-3 layer + draft/verify,
  7. Pixtral vision tower + vision splice.
- Single-layer GPU parity vs CPU oracle / reference dumps; then full 44-layer forward.
- Server shell: OpenAI chat/completions (SSE streaming, `reasoning_content`, tools/JSON schema,
  `reasoning_effort`, thinking budget, stop/loop handling), `/v1/models`, `/health`,
  `/v1/tokenize`/`detokenize`, `/metrics`, prefix cache, continuous batching.

**P3 — correctness gates (2-3 d)**
- Greedy bit-exact parity vs chonkengine/reference on MXFP4 first, then NVFP4 pack (expect tiny
  NV4 conversion drift vs MXFP4; record KL/top-1 on a fixed eval set like primitive-ai's drift
  table and the recipe's GSM8K-50 / 174-task suites).
- Batch invariance (column 0 identical across batch widths), verify-batch invariance, MTP
  losslessness (greedy verify == sequential), TP byte-identity later.
- 1M context needle smoke, prefix-cache hits, vision/tool/JSON e2e tests (port chonkengine
  `e2e_verify.py` checks).

**P4 — make it fast on one GB10 (then TP=2)**
Targets to beat: sojufx vLLM TP1 50.8 tok/s single / 121 @4 users; chonkengine TP2 112-124 tok/s
B=1, 220/283/361/541 B=4/8/16/32, ~5.9k tok/s pure prefill. Baseline velo goal on TP=1:
decode ~2-3 GB/token bandwidth-bound; full 1M ctx; MTP-3 + dynamic depth + auto-nomtp at B>=4;
CUDA graphs across (B,T,max_keys); chunked/packed prefill (2048 chunk, 512-token GDP panels);
radix prefix cache; continuous batching 32 lanes.
Kernel priorities:
- NVFP4 experts: grouped W4A16 decode + W4A4/W4A16 prefill tuned for K=768/N=4096, fuse
  router+quant, T<=32 grouped path, launch-bound fixes (PDL, persistent CTAs, L2 hints where
  measured beneficial). Reuse `gpu_w4a4.cu`/`gpu_batch` MoE FP4 kernels & OMMA repack.
- Dense/GDP/shared: load as MXFP8 using checkpoint `qscale_weight` (matches reference); optional
  MSE-clipped NVFP4 quant for bandwidth-bound GDP/shared/MTP-head as a flag (`--mistral5-nvfp4-*`),
  gated on quality (chonkengine measured +12% live decode, zero task score loss under gate).
- GDP decode: register-resident state, zero-barrier single-warp CTAs, bank-conflict-free swizzle;
  chunked WY Tensor-Core prefill; BF16 radix checkpoints for prefix cache.
- DSA: FP8 TC indexer + radix top-2048, paged fp8 KV (528 B/tok/layer), 4-key split-K decode.
- Wide residual: fused RDMA AllReduce (TP2+) + WideRes write/read + RMSNorm + optional quant in
  one kernel; on TP1 pure fused elementwise + norm.
- MTP: CUDA-graphed draft, lossless rejection sampling (temp/top_p/min_p/top_k/penalties),
  adaptive per-request depth {1,2,3}, auto-no-MTP at B>=4; fast prompt-lookup/suffix draft toggles
  if velo's shared drafters plug in.
- Track every change with A/B bench (chonkengine `ab_bench.py` + e2e_verify) and retain a
  lossless fallback mode (`--mistral5-nvfp4-gdp 0` etc.) for validation.

**P5 — deploy on eous / Spark switcher**
- `spark-weights` pack + manifest entry, server launch script/unit under `services/llm/spark-velo`
  or new `spark-mistral5`, llama-swap/guard wiring when ready. (Currently pyrois runs chonkengine
  TP1:8002; eous is the velo dev box.)

## 5. Immediate next actions
1. Fetch/verify sojufx pack metadata (already checked) and download to eous (or convert from the
   archived MXFP4 pack) once the plan is accepted.
2. Read chonkengine's exact reference semantics for GDP (`src/kernels/gdp`), wide residual
   (`src/kernels/wide_res`), DSA (`src/kernels/dsa`), MoE/router (`src/kernels/moe`),
   vision and text chat/tokenizer; mirror its test vectors.
3. Branch `feature/mistral5-nano`; scaffold `src/mistral5/{config,census,tok,chat}.rs`,
   detection/dispatch, and the census test. Sync dev checkout on eous (`~/velo-src`).

## 6. Status (2026-12-18): TP1 + TP2 working on eous/pyrois

- TP1 on eous: NVFP4 (sojufx) and MXFP4 (official) packs both serve through
  `/v1/chat/completions`; MTP greedy speculation, NVFP4 dense GDP/shared copies,
  grouped expert prefill, long-context (>2048) sparse DSA verified.
- TP2 on eous (head, rank 0) + pyrois (node, rank 1) over Velo-Fabric dual-rail RDMA:
  - `mistral5::tp::{shard,xport,launch,mod}` + `TpBranch::Mistral5` + node dispatch
    in `cli/tp_cluster.rs` + `--tp` head boot in `mistral5::serve`.
  - Sharded: GDP (12 heads/rank), DSA (8 Q heads/rank, KV replicated), dense FFN,
    shared expert, routed expert inner dim (2048/rank); embedding, lm_head, wide
    residual, indexer, norms, MTP draft head replicated (draft head run on head only).
  - Head broadcasts lockstep ops over the retained cluster control stream:
    `Reset`, `Forward{tokens}`, `Verify{tokens}`, `Commit{acc}`.
  - Measured official pack: Count 1..30 ~108 tok/s (TP1 ~70), essay ~66 tok/s
    (TP1 ~45), temp=1 essay ~51 tok/s (TP1 ~39); TP2 verify 25.6ms/rd + draft 7.6ms/rd.
  - Start:
    - node: `~/velo-dev/bin/gb10_inference --node --port 29500` on pyrois
    - head: `./target/release/gb10_inference --server --model-dir <pack> --host 127.0.0.1
      --port 9100 --max-seq-len 4096 --tp 2 --nodes 10.0.0.1:29500` on eous
  - First head sync ships the whole pack (~63 GB, cached afterwards in `~/.cache/gb10_tp`).
  - Note: pyrois chonkengine `mistral5-nano.service` is stopped while the TP2 node runs.
- Next TP2 optimizations: vocab-sharded lm_head (trunk + MTP draft), node skipping
  redundant lm_head/MTP loads, fused/shared collectives, sequence-parallel prefill.

### Adaptive routed top-k (2026-12-20)

- `m5_route_top10` takes `keep_full`; with adaptive enabled it keeps the fewest
  experts covering >= 90% of the top-10 sigmoid routing weight (min 6, max 10),
  keeping MoE ordinals 0, 1, 27 and the MTP draft MoE at full top-10. Retained
  weights are unchanged (normalization still uses the full top-10 sum); dropped
  slots point at the token's top expert with weight 0.
- Ungrouped `T<=8` up/down kernels skip expert weight reads and write zero for
  weight-0 pairs; grouped/TC `T>8` paths dedup the top expert in the active list
  and multiply the duplicate pair's down output by weight 0 (bit-exact for
  retained experts).
- `MISTRAL5_TOPK_ADAPTIVE` defaults ON; set `0` (or false/no/off) to restore
  full top-10 on every layer. Under TP2 set it identically on head and node.
  Default adaptive output intentionally differs slightly from full top-10
  because dropped experts contribute zero; use the env opt-out as the exact
  parity/quality escape hatch.

### Lossless production + stochastic MTP depth (2026-12-20)

- Production units are lossless: `MISTRAL5_NV4=0` (GDP/shared keep calibrated MXFP8
  weights) and `MISTRAL5_TOPK_ADAPTIVE=0` (full top-10 routing). A/B on the 32,065-token
  essay: prefill unchanged (10.86 s vs 10.84 s), short-context decode ~10–15% lower;
  at 32K decode was within noise (~63.5 vs 64.2 tok/s overall). The lossy knobs were not
  what kept temp=1 prose at ~50 tok/s.
- Stochastic MTP now uses **2 drafts by default** (`stochastic_mtp_depth()`,
  `MISTRAL5_STOCHASTIC_MTP_DEPTH` override; greedy keeps `MTP_DEPTH`/adaptive slot policy).
  On lossless: short temp=1 essay 66.8 → 77.9 tok/s overall (content 61.8 → 75.2),
  32K essay content 58.1 → 64.6 (with same seed). Depth 1 was worse (69.7 short / 61.8
  content) and depth 3 greedy is better (count 104.5 vs 93.2 at depth 2), so the split is
  greedy 3 / stochastic 2 — same policy as chonkengine `--spec auto` for temp>0.
- `MISTRAL5_DRAFT_TEMP_FACTOR=1.0` was slightly worse than the 0.7 default on temp=1
  (short content 64.2 vs 61.8, 32K overall 58.4 vs 64.2); keep 0.7.
- `MISTRAL5_MOE_OVERLAP_DECODE=1` (enable alt-stream routed-MoE overlap at t<=8) matched
  outputs exactly but was ~2% slower on all three probes; opt-in, default off.
- **Lossless 64K MTP draft-lm_head shortlist** (`DRAFT_VOCAB=65536` in config.rs, kernel
  `m5_fill_neg_inf_rows`). Tekken ids 0..65535 are specials + raw bytes + the 64,280 most
  frequent BPE merges. Rank 0 (whose vocab half starts at id 0) computes only those rows of its
  NVFP4 draft head; node skips its draft gemv; both ranks fill logits[65536..VOCAB) with -inf
  and keep the existing full-vocab logits all-reduce/softmax/sampling, so target verification
  stays full-vocab and rejection sampling remains exact (any proposal q is valid). Same-output
  A/B vs previous build: greedy count 104.7 -> 109.5 tok/s (+4.6%), greedy 32K needle 74.2 ->
  76.6 (+3.2%), outputs byte-identical (`cf993766…`, `f2ec6c89…`); temp=1 essay 3-seed content
  average 72.3 -> 71.6 (flat/noise; draft RNG stream differs so texts differ).
  Per-depth draft lm_head work is still asymmetric (rank 0 does 65K rows, rank 1 none) — a
  future split 32K/32K would need the node to hold shortlist rows 32768..65535.

### Draft loop: no host sync between MTP depths (2026-12-20)

- `slot_mtp_draft_batch` no longer round-trips draft tokens through the host between depth
  steps. Depth 0 writes its chosen tokens to device scratch `ws.draft_toks` with a 4-byte
  `d2d_copy`; depth d > 0 copies the previous depth's token into `ws.tokens` via D2D and
  calls `slot_mtp_prepare_batch(..., tokens_ready=true)` (which skips the H2D of tokens);
  one `dtoh_at` after the loop returns all drafts. Outputs verified byte-identical on the
  shortlist A/B suite (greedy count + greedy 32K sha, 3 seeded temp=1 essays); timings
  flat (the removed syncs were already overlapped with GPU work) — kept as structural
  cleanup and as a prerequisite for keeping the whole draft loop device-side.

### Software-pipelined GDP recurrence (2026-12-20)

- `m5_gdp_recurrent` (contiguous prefill) now software-pipelines across tokens:
  the four 128-d vectors for token t+1 are L2-normalized into the alternate
  shared-memory buffer while token t's recurrence runs, and raw q/k plus
  g/beta/v for t+1 are prefetched a full token ahead. Per-token state layout
  and arithmetic order are unchanged — standalone T=4096 A/B is byte-identical
  (`out` and final state diff = 0).
- Standalone one-layer timing (H=12 TP2, T=4096): 6.02 → 4.98 ms (−17%).
  Production 32K cold prefill TTFT 10.96 → 10.52 s (−0.44 s, ~2925 → ~3050
  tok/s); greedy 32K output hash unchanged (`f2ec6c89…`), short decode unchanged.
- Tried and rejected: MoE TC route tiles of 128 pairs (halving tile count,
  `acc[16][4]`, 41 KB shared). It *slowed* `m5_moe_up_mx4_tc_q` 104 → 143 ms
  and `m5_moe_down_mx4_tc` 109 → 134 ms per chunk (register pressure 61 → 99
  cuts occupancy; duplicated-expert tile pairs were already hitting L2), so
  tile size stays 64. (Also confirmed: bumping tile capacity in the kernel
  without the matching `tc_tile_cap`/`max_tiles` in model.rs overruns the tile
  arrays and traps — keep the two in sync in the same commit.)

### Lossless decode: LBF12 BF16 GEMV + activation-sparse MXFP4 W2 (2026-12-20)

- **LBF12** (`MISTRAL5_LBF12`, default ON; `0` disables): bit-exact packed BF16 shadow for the
  MoE `gate`, `down_proj` and `up_proj` matrices (28 layers + MTP). Per 32-weight block it stores
  sign+mant7 (1 B/wt), 4-bit exponent delta from the block e_base (0.5 B/wt) and e_base
  (1/32 B/wt), with raw-BF16 fallback (e_base=255) for subnormal/Inf/NaN or exponent span >14.
  `m5_pack_lbf12` builds the shadow at load time; `m5_bf16_gemv_lbf12` (T <= 8) reconstructs the
  exact BF16→FP32 weight bits and keeps the identical accumulation/reduction order.
  Verified byte-identical: greedy short/32K shas and all 3 temp=1 essay hashes unchanged.
  Profile: `m5_bf16_gemv` 2.47 ms → `m5_bf16_gemv_lbf12` (1.95 ms, x84) +
  `m5_bf16_gemv` (0.31 ms, x40: decay/idx) = 2.26 ms per verify round.
- **Activation-sparse MXFP4 W2 decode** (`MISTRAL5_SPARSE_W2`, default ON; `0` disables):
  load-time column-major shadow `w2_col[e][k][384]` + `w2_col_scale[e][k_blocks][768]` + static
  `w2_live` mask (~12 GB/rank for the 28 MoE layers + ~0.85 GB for the MTP layer). The decode
  down kernel builds the 32-bit nonzero-activation mask per block with one warp ballot
  (bf16 bits & 0x7fff), ANDs it with `w2_live`, and reads only active columns (E2M1 nibbles for
  8 latent rows/lane). Skips exact-zero clamped-ReLU² activations (~85% sparsity), which is
  mathematically exact; only the cross-block FP32 summation order differs from dense.
  Profile: `m5_moe_down_mx4` 2.46 ms → `m5_moe_down_sparse_mx4` ~1.44 ms (−1.0 ms/round);
  verify round total 20.65 → 19.7 ms (with LBF12). Clean A/B (no MISTRAL5_PROF):
  greedy count 108.2 → 114.3 tok/s (+5.6%), greedy 32K needle 76.7 → 78.2 (+2.0%),
  temp=1 essay content avg 70.5 → 75.3 tok/s (+6.8%); greedy output hashes byte-identical
  (`cf993766…`, `f2ec6c89…`), temp=1 hashes differ only from 1-ulp logit reordering.
  Prefill TTFT unchanged (10.53 → 10.55 s at 32K).
- Unit files set `MISTRAL5_LBF12=1` and `MISTRAL5_SPARSE_W2=1` on BOTH head and node — the flags
  choose weights/kernels and must match or the TP2 ranks desync.
- Production 32K cold prefill TTFT is ~10.5 s (~3,050 tok/s) after the GDP pipeline.

### Per-request dynamic MTP depth (2026-12-20)

- Previously "adaptive" MTP only meant `greedy_mtp_depth_for_slots` (drops greedy
  depth 3 -> 1 when >= 2 MTP slots are active); stochastic stayed at fixed depth 2.
- Added a ChonkEngine patch-2-style acceptance EMA per request (`MISTRAL5_DYN_MTP`,
  default ON; `0` restores fixed stochastic depth / slot-adaptive greedy). Each
  verify round updates `p_ema = 0.85*p_ema + 0.15 * acc/min(acc+1, k)` (start 0.5)
  and moves depth 1..3 with thresholds `drop1=0.44`, `rise2=0.50`, `rise3=0.68`,
  `drop2=0.60` (env overrides `MISTRAL5_DYN_DROP1/RISE2/RISE3/DROP2`). Stochastic
  starts at depth 2, greedy at `mtp_depth()` (3, capped to 1 for multi-slot).
  `MISTRAL5_SPEC_LOG=1` prints per-round `[spec] dt_ms=... k=... acc=... depth=... p=...`.
- Measured on the same ChonkEngine ab_bench prompts (code/math/prose, effort=max,
  temp=1, min_p=0.005): stochastic avg 78.6 -> 78.8 tok/s (flat: code 74.8 -> 75.7,
  math 95.9 -> 92.7, prose 65.3 -> 67.8); greedy avg 82.5 -> 85.2 (+3.2%: code
  68.1 -> 71.9, math 96.9 -> 98.5). SPEC_LOG showed stochastic rounds averaging
  k=1.94, acc=1.03, p=0.54 and `dt_ms=24.6` — so the remaining decode gap is
  per-round latency (our ~24.6 ms vs ChonkEngine's ~16 ms fused/graphed step),
  not acceptance alone. Next levers: fused TP2 allreduce+wideres/norm and fused
  MoE mixer+latent allreduce, then CUDA graphs for the decode round.

### Decode MoE/mixer stream overlap + 16-warp sparse W2 (2026-12-20)

- Fixed the decoder routed-MoE overlap: the old `begin_alt_from_main` -> launch ->
  `join_alt_to_main` sequence left the active stream on the alternate stream for
  EVERYTHING launched in between (mixer write/norm + shared expert), so nothing was
  actually concurrent. Now on decode (T <= 8, `MISTRAL5_MOE_OVERLAP_DECODE`, default
  ON; `0` disables):
  1. `begin_alt_from_main()` forks stream2 from main;
  2. `run_moe_routed_partial` (gate/down bf16 GEMV + route + up/down sparse + combine)
     launches on stream2 BEFORE the mixer — it reads `norm_b`, which is already ready
     from the previous block's wide-res write;
  3. `set_alt_stream(false)` switches launches back to main, which then runs the block's
     GDP/DSA mixer, attention all-reduce, wide-res write+norm and shared expert GEMMs
     concurrently with the routed MoE;
  4. `wait_alt_on_main()` joins stream2 before `tp_allreduce_y_lat` / `latent_rmsnorm`.
  `Gpu::wait_alt_on_main()` is the new waiter (records alt_ev on stream2 and makes main
  wait; unlike `join_alt_to_main`, it does not depend on the active stream flag).
- `m5_moe_down_sparse_mx4` now uses 16 warps/block (512 threads, `kb += 16`,
  `s_red[16][256]`, 16 KB smem) instead of 8 — doubles occupancy on the 3x30 grid
  (standalone cached microbench 19 -> 15 us/layer; outputs unchanged up to the expected
  cross-warp FP32 sum reorder).
- Same ChonkEngine ab_bench prompts (code/math/prose, effort=max, temp=1, min_p=0.005):
  - stochastic avg 78.8 -> **92.6 tok/s** (+17.6%: code 75.7->88.2, math 92.7->115.2,
    prose 67.8->74.3)
  - greedy avg 85.2 -> **97.4 tok/s** (+14.3%: code 71.9->82.9, math 98.5->111.8)
  - `shortlist_ab`: greedy count 114.3 -> **123.1 tok/s** (+7.7%), greedy 32K needle
    78.2 -> **91.5 tok/s** (+17.0%), both greedy output hashes byte-identical
    (`cf993766…`, `f2ec6c89…`); temp=1 essay content 75.3 -> ~96 (noisy: 86.5/84.3/117.0)
  - prefill unchanged (~3.4k tok/s on the 3.9K needle prompt).

### Specialized MXFP8 decode GEMV (2026-12-21)

- Ported ChonkEngine's decode MXFP8 GEMV shape/config idea (`mxfp8_kernels.cu`):
  templated `m5_mxfp8_gemv_impl<Tokens, R, RW, KS>` with RNG=2 rows/warp,
  KSplit K-warps per row (shared-memory partial reduction when KS>1), 2 lanes per
  32-element MXFP8 block (16-byte coalesced loads), software-pipelined next-block
  weight prefetch, dual accumulator FMA chains (even/odd weights), and
  `ld.global.nc.L1::no_allocate.L2::256B` weight loads. 20 `extern "C"` wrappers
  (`m5_mxfp8_gemv_c{0..3}_t{1,2,3,4,8}`) for Tokens in {1,2,3,4,8} (t 5..7 reuse
  the t8 instantiation with runtime T); t 9..32 and K%32!=0 fall back to the old
  kernels. Config dispatch (N,K):
  - K <= 1024 : R=2 RW=8 KS=1 (16 rows/CTA, 256 thr) — e.g. GDP wo (N=3072, K=768)
  - N <= 512  : R=2 RW=2 KS=4 ( 4 rows/CTA, 256 thr) — idx_wq_b (512x3072)
  - N <= 4096 : R=2 RW=2 KS=2 ( 4 rows/CTA, 128 thr) — shared_w1 (2048x3072),
    DSA qkv/wo, shared_w2, dense w2
  - else      : R=2 RW=4 KS=2 ( 8 rows/CTA, 256 thr) — GDP wqkv (9216x3072),
    dense w1 (6144x3072), lm_head
- Clean A/B with MISTRAL5_SPEC_LOG on the identical greedy "count 1..100" 256-token
  output (both hashes `2f865ac6…`): mean round dt 24.695 -> 23.94 ms (−3.0%;
  k=3 25.07 -> 24.31, k=2 22.62 -> 21.91), same 72 rounds/252 tokens, 144.6 -> 149.2
  tok/s. `shortlist_ab`: greedy count 123.0 -> 127.3 (+3.5%), greedy 32K needle
  93.1 -> 95.2 (+2.3%, same hashes `cf993766…`, `f2ec6c89…`).
- Note: the FP32 reduction order differs from the old kernel, so long deterministic
  greedy outputs on some prompts can pick a different near-tie token (hashes changed
  on 2 of 4 256-token prompts); it is not quantization loss. Plain decode (MTP=0,
  T=1) is bandwidth-bound and flat (62.75 vs 62.70 tok/s).
- Abandoned: TP-balanced 32K/32K MTP draft shortlist split. The node loads a
  presliced per-rank shard (`gb10_shard.json`); rank 1's `output.weight` holds
  rows 131072..262143, not 32768..65535, so `lm_head_draft_short` was None on the
  node while Some on the head — the head computed only ids 0..32767 and the upper
  half of the 64K shortlist stayed at logit 0.0 (lossless but degraded proposals,
  and deterministic temp1 hashes changed). Reverted to rank-0-only 64K shortlist;
  splitting it would require shipping the extra 32K rows to the node.

### Tensor-core DSA indexer scores for long-context prefill (2026-12-21)

- New `m5_dsa_indexer_score_range_tc`: 16 query rows x 64 keys per CTA (8 warps,
  each warp one m16n8k32 `mma.sync...f32.e4m3.e4m3.f32` tile of 8 keys), with the
  four indexer heads kept as four separate 128-d FP32 accumulators and recombined
  in the epilogue with the same per-head ReLU-then-weight sum and key-scale
  multiply. Q is staged once per CTA in shared (16 x 512 B, row stride 528 B for
  conflict-free 4-byte fragment loads); K fragments load directly from the FP8
  indexer cache (4 k-steps, reused across all 4 heads); grid =
  (ceil((pos0+T)/64), ceil(T/16)), block 256. Replaces the scalar
  `m5_dsa_indexer_score_range` call in the contiguous tiled prefill path
  (`run_dsa_kv`); scalar and row-batched paths untouched.
- Cold 32K prefill (cleared disk prefix cache, exact prompt32k_greedy): TTFT
  10.652 -> **9.973 s**, 3010 -> **3215 tok/s** (+6.8% prefill; wall 10.59 -> 9.97
  with unique-prefix cold run = 3029 -> 3216), greedy output hash unchanged
  (`f2ec6c89b7d500a8`). Profile: `score_range_tc` ~17-21 ms per captured 732-call
  slice vs scalar 29 -> 115 ms (growing with context) across the seven later
  chunks; `select_from_scores` is now the remaining indexer cost (~59-64 ms per
  slice).

- Follow-up: tiled indexer tile rows 32 -> 64 (`DSA_SCORE_TILE_ROWS=64`,
  `DSA_SCORE_ROWS` sizes `dsa_scores`/parallel-select workspaces to 64 rows;
  `dsa_scores` 128 -> 256 MB). Halves the tile kernel launches and doubles the
  blocks per `select_from_scores` launch (64 blocks vs 32 on 48 SMs). Cold 32K
  TTFT 9.973 -> **9.805 s** (3215 -> **3270 tok/s**), same greedy hash
  (`f2ec6c89b7d500a8`).

### Q_HEADS=8 sparse DSA attention specialization (2026-12-21)

- New `m5_dsa_attention_tc_sparse_q8` (used when `q_heads == 8`, i.e. TP2;
  Q_HEADS=16/TP1 keeps `m5_dsa_attention_tc_sparse`). Two changes at once:
  BC=16 keys per shared tile (Ks+Vs 16 KB instead of 34.6 KB) and the
  never-used second head group (h+8) is removed from Q registers, FP16
  accumulators, softmax and the O array. The m16n8k16 MMA still runs 16 rows
  (upper 8 rows feed zeros via `m5_mma_f16_k16_h0`), but the persistent
  register footprint drops from 255 (hard cap) to ~150 and shared halves, so
  far more of the one-warp query-token blocks are resident per SM.
- Cold 32K prefill (exact prompt32k_greedy, cleared prefix cache): TTFT
  9.805 -> **8.830 s**, 3270 -> **3631 tok/s** (+11.1%; cumulative from the
  pre-TC 10.652 s = **+20.6%**), greedy output hash still
  `f2ec6c89b7d500a8`. Decode unchanged (~93 tok/s on the 26-token continuation).

### Long-context decode measurements + rejected row-batch TC indexer attempt (2026-12-21)

- Clean measurements on the committed build (`4bd92e11`): 32K cold prefill
  8.83 s / 3631 tok/s; 128K cold prefill 40.17 s / 3191 tok/s; 256-token greedy
  continuation decode 66.7 tok/s at 32K context and 61.1 tok/s at 128K context.
- Tried a tensor-core row-batched indexer score kernel (`m5_dsa_indexer_score_rows_tc`,
  16 query rows x 64 keys, group-aware descriptor tiles) and a head-packed
  variant (`_tc_h4`): M rows = 4 query rows x 4 indexer heads, heads combined
  with one shfl_xor 16, 4x fewer MMA ops for T<=4. Both produced identical
  output hashes (`f2ec6c89…`, `319ea8c1…`) but were speed-neutral: at 32K
  context the 8-layer score_rows cost was ~0.38 ms (h4) / ~0.32-0.76 ms (16-row)
  vs ~0.41 ms scalar; at 128K decode tps 60.9 vs 61.1. That path is bound by
  K-cache streaming/latency, not MMA. Reverted; the scalar row-batched kernel
  stays. Next long-context decode levers: `m5_dsa_attention_rows` (2.5 ms/round
  at sparse contexts) and `select_rows_from_scores` (0.8-1.0 ms/round at 32K).

### Decode cap probes (2026-12-21, all reverted / instrumentation only)

- MXFP8 RowsPerWarp=1 variants for the small configs (c4 for K<=1024,
  c5 for N<=4096) were speed-neutral/slightly worse: c2_t3 3.74 -> 3.88 ms,
  c0_t3 0.85 -> 0.80 ms; reverted.
- Warp-per-row templated LBF12 GEMV (one warp/row, KS=2 for gate/down,
  KS=1 for up) was also neutral in the overlapped round: new c1 (gate+down)
  4.13 ms + c0 (up) 0.67 ms = 4.80 ms vs old 4.73 ms. The alt-stream MoE
  path is sharing DRAM bandwidth with the main mixer, so per-kernel speed
  does not move the round. Reverted.
- Instrumented the `tp_allreduce_bf16` / `tp_allreduce_y_lat` collectives:
  1.42 ms x72 + 0.40 ms x28 = **1.82 ms per verify round**. With those
  labelled, the verify-round profiled total is 27.84 ms (events 737):
  mxfp8 c3 6.41, lbf12 4.74 (alt), mxfp8 c2 3.81, moe_up 3.20 (alt),
  gdp_out_norm 1.70, allreduce 1.82, down_sparse 1.36 (alt), c0 0.87,
  gdp_recurrent 0.80, wr_write_norm 0.64, etc.
- Estimate of per-rank verify-round DRAM traffic is ~3.4 GB, so the ~24 ms
  round is at ~160 GB/s effective vs 273 GB/s peak (ChonkEngine's ~16 ms
  round is ~240 GB/s). Remaining cap is aggregate bandwidth efficiency +
  ~1.8 ms collectives + ~2.5-3.5 ms draft phase (currently head-only) +
  launch/dependency gaps, not any single kernel.

### Long-context decode fix: 512-thread DSA attention + tiled indexer from 2K (2026-12-21)

- `m5_dsa_attention_body` rewritten for 512 threads (launch_bounds 512 on
  `m5_dsa_attention` and `m5_dsa_attention_rows`):
  - Pass 1 scoring: 16 warps x 8 keys per iteration (same per-key arithmetic and
    warp-reduction order as the old 8-warp kernel).
  - Softmax kept on the first 256 threads with the original `k += 256` stride and
    reduction tree, so `gmax`, `lsum` and the probabilities are bit-identical.
  - Pass 3 output: 8 key-groups x 64 threads; each thread owns 4 adjacent dims,
    loads V with a 4-byte vector (`uint32` + `m5_fast_e4m3x4`), accumulates 8
    interleaved key chains, then reduces the 8 groups through `s_part[8][256]`.
    This halves the round latency vs the old 256-thread single ascending chain.
- Decode rows in the 2K-4K key range now use the tiled indexer score/select path:
  the two decode thresholds changed from `> DSA_SEL_SCORE_CACHE` (4096) to
  `> INDEXER_TOPK` (2048) in `run_dsa_batch` and `run_dsa_mtp_rows`; the
  contiguous prefill threshold stays 4096.

Measured (production lossless config, TP2, cold prefill / stochastic temp=1):
- 3K prose 59.0 -> **72.85** tok/s, 32K prose 63.3 -> **72.75**, 128K prose
  63.5 -> **69.21** (the first two cells had used the slower fused select path
  at 2K-4K; all three regained the ~10 tok/s DSA attention/indexer tax).
- Prefill unchanged: 3K 782 ms / 3836 tok/s, 32K 8677 ms / 3688 tok/s, 128K
  40135 ms / 3189 tok/s.
- Correctness: 32K greedy needle hash unchanged (`f2ec6c89b7d500a8`). The pass-3
  key-group reduction is an FP32 reassociation (no precision reduction), so
  seeded temp=1 trajectories shift on every prompt and greedy can flip a near-tie
  token (short count-256 hash `2f865ac6edcec82b` -> `83f91976e7c3d7fe`).

### Full benchmark matrix: TP2 and TP1 (2026-12-21, fixed build `1ab0c8e1`)

Harness `/tmp/bench_matrix.py` (same prompts for TP2/TP1): cold prefill once per
context with a unique-nonce prompt and max_tokens=1; 5 stochastic repeats per
context/task (`temp=1, top_p=1, min_p=0.005, seed=123, reasoning_effort=max,
max_tokens=768`, context = repeated filler sentence + ab_bench task prompt) -
each repeat uses the same seed, so the ±sd is timing variance on one deterministic
trajectory; concurrency = short task prompts, `max_tokens=512`, seeds 123+i,
B=1/2/4/8. TP2 results saved at `~/bench_results_tp2_fixed_2026-12-21.json`, TP1
at `~/bench_results_tp1_2026-12-21.json`.

TP2 (production, `--tp 2`):

| context | prompt tokens | prefill TTFT | prefill tok/s | prose_max | code_max | math_max |
|---|---:|---:|---:|---|---|---|
| 3K | 3,002 | 782 ms | 3,836 | **72.71 ± 0.04** | **81.18 ± 0.05** | **100.99 ± 0.26** |
| 32K | 32,004 | 8,677 ms | 3,688 | **72.75 ± 0.11** | **77.57 ± 0.08** | **102.92 ± 0.09** |
| 128K | 128,005 | 40,135 ms | 3,189 | **68.94 ± 0.52** | **71.41 ± 0.04** | **88.84 ± 0.05** |

TP2 concurrency (aggregate tok/s, per-stream in parentheses):

| task | B=1 | B=2 | B=4 | B=8 |
|---|---:|---:|---:|---:|
| prose_max | 78.8 (80.5) | 130.5 (67.4) | 146.8 (38.2) | 149.4 (19.5) |
| code_max | 83.6 (85.3) | 134.9 (69.5) | 142.3 (37.2) | 154.8 (20.3) |
| math_max | 113.2 (116.6) | 174.4 (90.8) | 164.5 (43.7) | 180.5 (24.2) |

Mean TTFT at B=1/2/4/8: ~125-135 / 224-247 / 455-480 / 891-934 ms. Cached
repeats: ~52-54 ms at 3K and ~130-135 ms at 32K; 128K repeats all cold (~40.4 s)
because the default prefix budgets skip the ~1.5 GB/rank snapshot.

TP1 (single eous, `--max-batch 8`, same env without `--tp`):

| context | prompt tokens | prefill TTFT | prefill tok/s | prose_max | code_max | math_max |
|---|---:|---:|---:|---|---|---|
| 3K | 3,001 | 1,090 ms | 2,752 | **43.30 ± 0.01** | **44.02 ± 0.02** | **54.50 ± 0.06** |
| 32K | 32,004 | 11,842 ms | 2,702 | **42.29 ± 0.01** | **42.67 ± 0.02** | **54.16 ± 0.07** |
| 128K | 128,005 | 52,774 ms | 2,426 | **40.29 ± 0.01** | **44.50 ± 0.02** | **52.15 ± 0.04** |

TP1 concurrency (aggregate tok/s, per-stream):

| task | B=1 | B=2 | B=4 | B=8 |
|---|---:|---:|---:|---:|
| prose_max | 43.0 (43.8) | 72.7 (37.4) | 85.1 (22.2) | 88.4 (11.6) |
| code_max | 45.8 (46.7) | 76.4 (39.3) | 84.3 (21.9) | 90.5 (12.1) |
| math_max | 58.5 (60.0) | 94.0 (48.8) | 96.9 (25.4) | 107.3 (14.4) |

TP1 mean TTFT at B=1/2/4/8: ~204-219 / 374-408 / 732-805 / 1,440-1,580 ms; cached
repeats ~69-71 ms (3K) and ~131-136 ms (32K); 128K repeats all cold (~53.1 s).

TP1 is ~0.70-0.76x TP2 per token prefill and ~0.57-0.60x decode throughput
(weight bandwidth), and ~0.58-0.59x aggregate concurrency. TP1 long-context
decode stays flat across 3K-128K (prose 43.3 -> 40.3, -7%), the same shape as
TP2 after the fix. TP1 quick parity suite: all 10 cases captured, deterministic
repeat cases pass; TP1-vs-TP2 quick-suite outputs differ on 4/10 cases (greedy
near-ties from TP arithmetic order), and the concurrency harness parity/mixed
suites show the same zero-vs-multi-slot greedy near-tie differences on both TP1
and TP2 (temp1 seeded, cancel and stress pass on both). Production was restored
to the fixed TP2 binary (`1ab0c8e1`, `.prev=4bd92e11`) on eous+pyrois after the
TP1 run.

### Fused allreduce+wide-res and CUDA-graphed decode verify round (2026-12-21)

- `m5_collect_wr_norm` (gpu_mistral5.cu): consumer-fused world-2 Velo-Fabric
  BF16 allreduce + 3-stream wide-res write + one/two read+RMSNorm outputs.
  `RdmaXport::m5_stage_plan` launches the existing raw-bytes stage kernel
  (same ring/epoch/doorbell protocol) and returns the rail plan; the fused
  kernel gates on the peer tail (GPU-validated world-2 gate, same
  `ld.global.cv` peer reads), sums rank0+rank1 in FP32 and rounds once to
  BF16 exactly like `d41x_xc_collect_bf16_io`, then applies the wide-res
  write and norm arithmetic with the same 384-thread 8-element/thread
  ownership as `m5_wr_write_norm`. Fuses all decode wide-res boundaries
  (prefill chunks larger than one exchange slot fall back to chunked
  allreduce + wr_write_norm).
- CUDA graphs for the packed slot verify round (`execute_slot_round`):
  capture/replay `forward_core(Rows, logits_rows=3)` keyed by
  `(t, n_groups, any_sparse, parallel_select, DSA score bucket,
  any_hidden_dst)`. Tokens and the row-batch descriptor are uploaded on the
  main stream before capture/replay, so per-row slot pointers / positions /
  tokens stay dynamic; DSA score grid uses a power-of-two key-count bucket
  (kernel early-exits blocks past each group's max_n) and parallel select
  uses chunks from the bucket, so one graph survives context growth and only
  recaptures at bucket/threshold crossings. First sight runs eager (same
  launch shape), second sight captures, later rounds replay. `MISTRAL5_GRAPH=0`
  disables; capture failure logs and falls back to eager with the same
  launch sequence so TP ranks stay collective-synchronized.
- Measured A/B on the same quick bench (lossless production config, TP2):
  - short ab_bench prose 80.29 -> **84.18** tok/s (+4.8%), code 86.96 ->
    **90.95** (+4.6%), math 115.57 -> **120.09** (+3.9%)
  - 3K filler prose 73.69 -> **77.13** (+4.7%), 32K filler prose 73.49 ->
    **76.84** (+4.6%)
  - prose concurrency B=1/4/8 aggregate: 78.8/146.8/149.4 (pre-fusion fixed
    matrix) -> **84.0/154.2/153.7** tok/s (graph + fusion).
- Output hashes unchanged: quick parity 10/10 PASS against the pre-graph
  reference, and all quick-bench prompt hashes are identical. Captured graphs
  observed mirror-identical keys on head and node (t=1..4 single-slot dense and
  sparse through bucket 131072 parallel-select; multi-group t=2..30). Bucket
  recapture verified mid-decode crossing 4096 -> 8192.

### Graphs extended to the MTP draft layer and draft lm_head (2026-12-21)

- `slot_mtp_prepare_batch` split into host prep (hidden-row d2d copies, token
  upload, DSA MTP row-batch descriptor upload) plus `mtp_layer_forward_body`
  (capture-safe, head-only, no TP collectives). `run_dsa_mtp_rows` now takes
  the uploaded descriptor + DSA score-grid bucket and uses row-batched
  `dsa_kv_append_rows` instead of a per-row `dsa_kv_append` loop. Graph cache
  key: `Mtp(rows, any_sparse, parallel_select, score_bucket)`.
- `draft_lm_head_batch` split into the host `Op::Draft { rows }` handshake
  (sent outside capture, once per real execution) and `draft_lm_head_gpu_body`
  (d2d copy, BF16 allreduce, memset, shortlist NVFP4 gemv, -inf fill, FP32
  logits allreduce). TP2 head captures key `DraftLm(rows, tp_node=false)`;
  node `tp_node_draft` captures `DraftLm(rows, tp_node=true)` — both ranks
  execute the identical collective sequence whether eager, capturing, or
  replaying. TP1 draft lm_head is graphed via its local body.
- Graph cache generalized to `MistralGraphKey::{Verify,Mtp,DraftLm}` (LRU cap
  128) with one `run_graph_or_eager` capture/replay/fallback path.
- Back-to-back A/B against the verify-graph-only binary (same thermal state):
  short prose 82.40 -> **83.05**, code 89.28 -> **90.01**, math 118.59 ->
  **119.87**; 3K prose 75.70 -> **76.38**; 32K prose 75.59 -> **76.21** tok/s
  (+0.8-1.1%). Quick parity 10/10 PASS, all output hashes identical; 4-slot
  concurrency captured mirrored DraftLm rows=2/4 keys on head+node and
  returned 200. Remaining un-graphed GPU ops are only the small sampling /
  commit kernels (~a handful of launches per round).
