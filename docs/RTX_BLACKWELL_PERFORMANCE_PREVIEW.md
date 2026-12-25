# VeloEngine on NVIDIA RTX / RTX PRO Blackwell (`sm_120f`) — Performance Report (**PREVIEW - BETA**)

> [!WARNING]
> **PREVIEW - BETA FUNCTIONALITY:** All measurements in this report cover **PREVIEW - BETA** discrete `x86_64` + NVIDIA RTX / RTX PRO Blackwell (`sm_120f`) single-host PCIe Tensor Parallelism (`ipc-p2p` / `ipc-shm`), zero-copy Host-DDR5 PLE offload (`0 B` VRAM PLE), `13/13` Tiered MoE Expert Streaming (`L1 VRAM + L2 Pinned DDR5 + Tideway`), zero-checkpoint `gdn_ro` verify (`-3.36 GiB` VRAM reclaimed), zero-system-CUDA-13 `$ORIGIN/../lib` deployment (`GLIBC_2.34` max), and unified high-SM Blackwell kernels in **VeloEngine `v0.9.0`** (`velo_inference`).

---

## 1. Cross-SKU RTX Blackwell Headline Matrix (All 4 Live-Tested SKUs + Frontier MoE)

Every row below was measured live with the **same single unified `sm_120f` `velo_inference v0.9.0` binary** (exact lossless `T > 0` speculation via `DWarp-v2` / bundled FP8 `MTP`, `VeloBenchmark 0.4.7`):

| Hardware Topology | Transport | Public HF Pack | Code Decode (Med / Peak) | Prose / Reason (Med) | Cold `64K` / `128K` / `192K+` Prefill | Concurrency Measured |
|---|---|---|---:|---:|---|---|
| **2× RTX PRO 6000 Max-Q (96 GB, `TP=2`)** | `ipc-p2p` (`BAR1`, `7.5 µs`) | **`Inkling-2-Small-VeloQ1-2.00bpw`** (`154 GB`, 48L, 384E) | **`182–221` / `252 tok/s`** | **`57–79 tok/s`** | `26.2 s` (`3.1K/s`, 81K) / `61.3 s` (`2.7K/s`, 163K) / **`110.8 s` (`2.2K/s`, `244.6K` tok, `68.3 tok/s` decode!)** | **`c=3: 432 tok/s`** (**`770` peak**, `144/worker`, `90%` acc / `10.0` depth, `2%` CV) |
| **4× RTX PRO 6000 (96 GB, `TP=2`)** | `ipc-p2p` (`PHB`) | `Qwen4-35B-VeloQ2-4.00bpw` | **`465–518` / `577 tok/s`** | **`182–194 tok/s`** | **`4.94 s` (`13.3K/s`)** / `11.07 s` (`11.8K/s`) / `18.27 s` (`10.8K/s`) | `c=32` RAW: **`1,516 tok/s`** (`TP=4`) |
| **RTX PRO 6000 (96 GB)** (`TP` not recorded, see §2.4) | — | **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** + `DWarp-v25` (`59.0 GiB`, 95B-A7B) | **`365–370` / `420 tok/s`** (overall med `170`) | **`137–166 tok/s`** | `6.01 s` (`9,223/s`, 64K) / `11.39 s` (`9,734/s`, 128K) / **`12.53 s` (`13,274/s`, `192K` tok)** | **`c=32: 1,467 tok/s`** (`45.8/worker`), `c=16: 1,070`, `c=8: 985`, `c=4: 775` |
| **4× RTX 5090 (32 GB, `TP=4`)** | `ipc-shm` (`NODE`) | `Qwen4-35B-VeloQ2-4.00bpw` | — | — | — | **`c=4: 847`**, **`c=8: 872`**, **`c=16: 1,076`**, **`c=32: 1,373 tok/s`** (**`1,691` peak**, `0%` CV) |
| **2× RTX 5090 (32 GB, `TP=2`, `v0.9.0`)** | `ipc-shm` (`NODE`) + DDR5 PLE | `Qwen4-35B-VeloQ2-4.00bpw` + `DWarp-v2-VeloQ2-PQD` | **`376–444` / `535 tok/s`** | **`156–195 tok/s`** | `5.08 s` (`12.9K/s`) / **`10.79 s` (`12.1K/s`)** / **`17.25 s` (`11.4K/s`)** | **`c=32: 1,519 tok/s`** (`220 ms` TTFT, `256K` ctx, `max_verify_live=64`) |
| **1× RTX 5090 (32 GB, `TP=1`, `v0.9.0`)** | solo + DDR5 PLE | **`Qwen4-35B-VeloQ2-4.00bpw`** + `DWarp-v2-VeloQ2-PQD` | **`518–578` / `664 tok/s`** | **`196–251 tok/s`** | **`3.88 s` (`16.9K/s`, server)** / **`8.76 s` (`15.0K/s`)** / **`14.51 s` (`13.6K/s`, `192K` clean!)** | **`c=16: 1,217 tok/s`** (**`2,505` peak**, `76.1/worker`, **`0%` CV**, `262K` ctx) |
| **1× RTX 5090 (32 GB, `TP=1`, Tiered L1+L2)** | solo + `136.6 GiB` L2 DDR5 | **`Inkling-2-Small-VeloQ1-2.00bpw`** (`154 GB`, `4.8×` VRAM!) | **`14.2` (`plain`) / `15.5 tok/s` (`DSpark`)** | **`14.4 tok/s`** | `4.1K` Tideway: **`1,097 ptok/s`** (`0.00 GB` NVMe decode!) | **`c=2` (`DSpark`): `15.3 tok/s`**, `c=4` (`plain`): `12.5 tok/s` |
| **1× RTX 5090 (32 GB, `TP=1`, DDR5 Gold PLE)** | solo + DDR5 PLE | **`Qwen4-35B-VeloQ2-4.50bpw-bf16ple`** (`65 GB` Gold PLE) | **`481.6 tok/s`** | **`196.8 tok/s`** | `32K`: **`12,425 ptok/s`** (`0 B` VRAM PLE, 100% CUDA graphs) | `T=0.8` smoke verified |
| **1× RTX 5090 (32 GB, `TP=1`)** | solo | `Qwen4-35B-VeloQ1-2.26bpw` | **`409` / `428 tok/s`** | — | — | `99%` stability (`Quick` Code) |
| **2× RTX PRO 4000 (24 GB, `TP=2`)** | `ipc-shm` (`PHB`) | `Qwen4-35B-VeloQ2-4.00bpw` | **`266–397` / `451 tok/s`** | **`106–130 tok/s`** | `15.44 s` (`4.2K/s`) / `31.85 s` (`4.1K/s`) / **`49.19 s` (`4.0K/s`)** | `14/14` turns clean (`327K` ctx, `8` lanes) |
| **2× RTX 5080 (16 GB, `TP=2`)** | `ipc-shm` (`PHB`) | `Qwen4-35B-VeloQ1-2.26bpw` | **`280–335` / `377 tok/s`** | **`124–148 tok/s`** | `15.61 s` (`4.2K/s`, clean through `64K`) | **`c=4: 567 tok/s`** (**`638` peak**, `142/worker`) |

> [!NOTE]
> **All Referenced Models Are Public on Hugging Face (HTTP 200 verified unauthenticated):**
> - [`doth4580/Inkling-2-Small-VeloQ1-2.00bpw`](https://huggingface.co/doth4580/Inkling-2-Small-VeloQ1-2.00bpw) (`154 GB`, 48-layer, 384-expert frontier MoE + bundled 5-layer FP8 MTP drafter + vision tower, 1M trained context)
> - [`doth4580/Qwen4-35B-A3B-VeloQ2-4.50bpw-bf16ple`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ2-4.50bpw-bf16ple) (Gold BF16 PLE — runs on `1× 32 GB` RTX 5090 via zero-copy Host-DDR5 PLE!)
> - [`doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw) (compact `32.49 GiB` NVFP4 PLE + auto `INT8_g128` dense)
> - [`doth4580/Qwen4-35B-A3B-VeloQ2-3.67bpw-rt-bf16ple`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ2-3.67bpw-rt-bf16ple) (compact Gold-PLE tier)
> - [`doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw`](https://huggingface.co/doth4580/Qwen4-35B-A3B-VeloQ1-2.26bpw) (`24.84 GiB`, fits `1× 32 GB` & `2× 16 GB`)
> - [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4) (recommended `VeloQ2`-matched PQD drafter: `+8.2%` overall median, `+27%` long-context decode, `2×` `c=16` acceptance)
> - [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-NVFP4) (`448 MiB`, lossless `T=0` & `T>0` speculative drafter)
> - [`doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-PQD-NVFP4`](https://huggingface.co/doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-PQD-NVFP4) (base PQD drafter)
> - [`doth4580/Qwen3.8-27B-VeloQ1-4.50bpw`](https://huggingface.co/doth4580/Qwen3.8-27B-VeloQ1-4.50bpw) (dense 27B reference)
> - [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`58.98 GiB`, 95B-A7B Mistral 5 hybrid `GDP-J3 + DSA MQA + Latent-MoE` + 30L Pixtral vision + built-in `mtp_layers.0`)
> - [`doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25`](https://huggingface.co/doth4580/NemoChonk-Nano-95B-A7B-DWarp-v25) (`1.30 GiB`, `DWarp v2.5` / `OPQSpec NVFP4` drafter for `Nano-95B`)

---

## 2. NVIDIA RTX PRO 6000 Blackwell (96 GB) — Full `1_FULL_TEST` & `TP=1 / TP=2 / TP=4` Sweep

### 2.1 `1_FULL_TEST` (`TP=2`, `VeloQ2-4.00bpw`, `327K` Context, `ipc-p2p` `PHB`)

Live end-to-end **VeloBenchmark 0.4.7 `1_FULL_TEST`** (14 sequential turns, `--prefix-cache off`, `reasoning_effort = low`, `327,680` ctx, `65,536` max output, `32` lanes, `--dense-dtype auto` → `1.65 GiB` `INT8_g128` + `DotH-DWarp-v2-NVFP4`):

- **Total session wall time (all 14 turns, `14,774` output tokens + `459K` total prompt tokens):** **`48.1 s`**
- **Overall median / p90 / p99 decode:** **`208`** / **`540`** / **`567 tok/s`** (`min 172` / `max 577 tok/s`)
- **TPOT (per output token):** **`5.1 ms`** | **TTFT p50:** **`0.36 s`** | **Stability (sustain / peak):** **`95%`**

| # | Turn | Prompt Tok | Out Tok | TTFT | Prefill Rate | Med Decode | Min / Max Decode | Draft Acc % | Avg Depth |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Ansi C pure code** | `61` | `5,173` | `114 ms` | `536` | **`518 tok/s`** | `386` / **`569 tok/s`** | `89%` | `8.1` |
| 2 | **Python Code** | `73` | `4,526` | `89 ms` | `823` | **`465 tok/s`** | `327` / **`577 tok/s`** | `87%` | `7.1` |
| 3 | **Philosophy** | `38` | `1,582` | `78 ms` | `490` | **`194 tok/s`** | `182` / `220 tok/s` | `79%` | `4.1` |
| 4 | **Story** | `41` | `1,529` | `82 ms` | `500` | **`182 tok/s`** | `172` / `190 tok/s` | `78%` | `3.9` |
| 5 | **Reasoning** | `34` | `1,793` | `87 ms` | `389` | **`191 tok/s`** | `180` / `234 tok/s` | `79%` | `4.1` |
| 6 | Prefill 1K | `2,090` | `28` | `236 ms` | `8,858 ptok/s` | `235 tok/s` | `235` / `235` | `84%` | `5.3` |
| 7 | Prefill 2K | `2,090` | `10` | `189 ms` | `11,040 ptok/s` | `249 tok/s` | `249` / `249` | `71%` | `4.0` |
| 8 | Prefill 4K | `4,138` | `10` | `364 ms` | `11,359 ptok/s` | `251 tok/s` | `251` / `251` | `71%` | `4.0` |
| 9 | Prefill 8K | `8,234` | `11` | `660 ms` | `12,473 ptok/s` | `283 tok/s` | `283` / `283` | `75%` | `3.0` |
| 10 | Prefill 16K | `16,426` | `11` | `1.35 s` | `12,169 ptok/s` | `139 tok/s` | `139` / `139` | `88%` | `7.0` |
| 11 | Prefill 32K | `32,810` | `38` | `2.48 s` | **`13,204 ptok/s`** | `240 tok/s` | `240` / `240` | `86%` | `7.3` |
| 12 | Prefill 64K | `65,578` | `26` | `4.94 s` | **`13,267 ptok/s`** | `164 tok/s` | `164` / `164` | `78%` | `4.5` |
| 13 | Prefill 128K | `131,114` | `12` | `11.07 s` | **`11,843 ptok/s`** | `150 tok/s` | `150` / `150` | `67%` | `3.0` |
| 14 | **Prefill 192K** | `196,650` | `25` | `18.27 s` | **`10,761 ptok/s`** | **`159 tok/s`** | `159` / `159` | `68%` | `3.5` |

### 2.2 Controlled `TP=1 / TP=2 / TP=4` Sweep on 4× RTX PRO 6000 (`--kv-cache k8v4 --kv-pool lazy --kv-pool-gb 32 --max-batch 32 --prefix-cache off`, `reasoning_effort = 0`)

#### `Qwen4-35B-A3B-VeloQ2-4.00bpw` (`--dense-dtype auto` → `INT8_g128` + `DotH-DWarp-v2-NVFP4`)

| Topology | RAW `B=1` (`T=0`) | RAW `c=16` (`T=0.7`) | RAW `c=32` (`T=0.7`) | `DWarp` Fresh / Warm Code (`T=0`) | `DWarp` Prose (`T=0.7`) | `DWarp` `c=4` (`T=0.7`) | `15.5K` Prefill | VRAM / GPU (`32G` lazy KV) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`TP=1`** | **`135.6 tok/s`** (`7.37 ms`) | **`1,022.9 tok/s`** (`63.9/lane`) | **`1,491.0 tok/s`** (`46.6/lane`) | **`282.1`** / **`301.9 tok/s`** | **`156.6 tok/s`** | **`452.8 tok/s`** | **`15,877 ptok/s`** (`0.975 s`) | `73.8 GiB` |
| **`TP=2`** | **`148.0 tok/s`** (`6.76 ms`) | — | — | **`305.5`** / **`324.1 tok/s`** | **`172.5 tok/s`** | **`532.0 tok/s`** | **`13,954 ptok/s`** (`1.109 s`) | `63.6 GiB` |
| **`TP=4`** | **`157.0 tok/s`** (`6.37 ms`) | **`1,147.0 tok/s`** (`71.7/lane`) | **`1,515.9 tok/s`** (`47.4/lane`) | **`278.1`** / **`294.1 tok/s`** | **`152.0 tok/s`** | **`472.1 tok/s`** | `8,005 ptok/s` (`1.934 s`, PHB) | `58.7 GiB` |

**Why `VeloQ2-4.00bpw` is ~30% faster than `VeloQ1-2.26bpw` despite being larger on disk:** On a sparse 35B-A3B MoE (only `8 / 256` experts active per token), increasing expert precision from `2.26 → 4.00 bpw` adds only **`+0.05 ms/tok`**, whereas packing dense weights at load time into **`1.65 GiB` `INT8_g128`** (vs `2.46 GiB` `bf12` in `VeloQ1-2.26bpw`) + fused `INT8_g128` Hyper-Connections saves **`-2.28 ms/tok`** on the dense layers touched 100% every token.

#### `Qwen3.8-27B-VeloQ1-4.50bpw` (Dense 27B + Native `MTP`)

| Topology | Mode | `B=1` / Fresh / Warm Code (`T=0`) | Prose (`T=0.7`) | `c=4` (`T=0.7`) | `c=16` (`T=0.7`) | `c=32` (`T=0.7`) | VRAM / GPU |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TP=1`** | RAW | `41.4 tok/s` (`24.18 ms`) | — | — | `349.6 tok/s` | `573.7 tok/s` | `65.5 GiB` |
| **`TP=4`** | RAW | **`105.0 tok/s`** (`9.52 ms`, **`2.54×`** scaling) | — | — | **`567.4 tok/s`** | **`735.9 tok/s`** | `50.7 GiB` |
| **`TP=4`** | Native `MTP` | **`238.9`** / **`249.3 tok/s`** | **`144.7 tok/s`** | **`373.7 tok/s`** | — | — | `52.8 GiB` |

### 2.3 Frontier MoE: `Inkling-2-Small-VeloQ1-2.00bpw` (`154 GB`, `TP=2`, `2× RTX PRO 6000 Max-Q`, BAR1 P2P)

Tested on a **CUDA 12-only host** (`Linux 7.0`, driver `620.70.10`, zero system CUDA 13 via bundled `$ORIGIN/../lib/libcublas*.so.13`) with **2× NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition (`97,887 MiB × 2`)**, `--tp 2 --kv-cache nvfp4 --max-batch 3 --max-seq-len 262144 --max-tokens 65536`, bundled 5-layer FP8 MTP drafter (`spec=dspark`, vocab-parallel `1/2`), full vision tower (`1.45 GiB`), and **direct BAR1 GPU-to-GPU P2P (`7.5 µs` 1-row all-reduce)**:

- **Overall median / p90 / peak decode (`1_FULL_TEST`, `14/14` turns through `244,564` input tokens):** **`179`** / **`229`** / **`252 tok/s`** (Ansi C **`221` med / `252` peak**, Python **`182` med / `197` peak**, `244.6K` prefill **`110.8 s`** @ `68.3 tok/s` post-244K decode).
- **`3×` Concurrent Code (`3 × 2,048` out tokens):** **`432 tok/s` aggregate sustained** (**`770 tok/s` peak**, `144 tok/s/worker`, `90%` draft acceptance, `10.0` avg depth, `2%` CV).

### 2.4 `NemoChonk-Nano-95B-A7B-Preview` + `DWarp-v25` on RTX PRO 6000 (96 GB) — `1_FULL_TEST` & `c=4 / 8 / 16 / 32`

Live **VeloBenchmark 0.4.7** sessions on **NVIDIA RTX PRO 6000 Blackwell (96 GB)**, `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`59.0 GiB`, 95B-A7B) with the `DWarp-v25` drafter. `1_FULL_TEST` ran with `reasoning_effort = low`, `max_tokens 65,536`; the concurrent sessions with reasoning off, `2,048` output tokens per worker. All five sessions ran on the same single server (`~/.velobenchmark` `veloGB10` provider); **the session reports do not record the launch topology (`TP=1` vs `TP=2` or lane count), so the topology is not claimed here** — 1× 96 GB RTX PRO 6000 is the documented solo recipe for `Nano-95B` (see [NEMOCHONK_SETUP.md](usage-guides/NEMOCHONK_SETUP.md)).

**`1_FULL_TEST`** (14 sequential turns, `147` → `166,345` prompt tokens):

- **Overall median decode:** **`170 tok/s`** (`min 127` / `max 420`, `p50 / p90 / p99 = 170 / 379 / 400 tok/s`)
- **TTFT p50:** **`0.79 s`** (`p95 / p99 12.53 s`) | **TPOT:** `5.2 ms` | **Stability:** `95%` | **Run-to-run CV:** `33%`
- **Tokens:** `8,739` total (`2,249` reasoning / `6,490` output, `26%` reasoning share)

| # | Turn | Prompt Tok | Out Tok | TTFT | Prefill Rate | Median Decode | Min / Max Decode | Draft Acc % | Avg Depth |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Ansi C pure code | `147` | `3,103` | `104 ms` | `1,412` | **`370 tok/s`** | `311` / `406 tok/s` | `83%` | `5.0` |
| 2 | Python Code | `121` | `1,612` | `160 ms` | `755` | **`365 tok/s`** | `351` / **`420 tok/s`** | `83%` | `5.2` |
| 3 | Philosophy | `33` | `742` | `154 ms` | `214` | **`166 tok/s`** | `150` / `187 tok/s` | `78%` | `4.0` |
| 4 | Story | `35` | `1,024` | `145 ms` | `241` | **`137 tok/s`** | `127` / `155 tok/s` | `76%` | `3.6` |
| 5 | Reasoning | `27` | `1,748` | `116 ms` | `233` | **`159 tok/s`** | `152` / `179 tok/s` | `76%` | `3.6` |
| 6 | Prefill 1K | `906` | `48` | `244 ms` | `3,709 ptok/s` | `241 tok/s` | `241` / `241` | `80%` | `4.9` |
| 7 | Prefill 2K | `1,776` | `57` | `407 ms` | `4,364 ptok/s` | `288 tok/s` | `288` / `288` | `81%` | `4.0` |
| 8 | Prefill 4K | `3,504` | `76` | `791 ms` | `4,430 ptok/s` | `189 tok/s` | `189` / `189` | `74%` | `3.2` |
| 9 | Prefill 8K | `6,975` | `55` | `1.40 s` | `4,989 ptok/s` | `197 tok/s` | `197` / `197` | `75%` | `3.2` |
| 10 | Prefill 16K | `13,898` | `27` | `2.70 s` | `5,140 ptok/s` | `135 tok/s` | `135` / `135` | `71%` | `3.0` |
| 11 | Prefill 32K | `27,762` | `57` | `3.07 s` | `9,057 ptok/s` | `234 tok/s` | `234` / `234` | `81%` | `4.7` |
| 12 | Prefill 64K | `55,473` | `67` | `6.01 s` | `9,223 ptok/s` | `239 tok/s` | `239` / `239` | `78%` | `4.0` |
| 13 | Prefill 128K | `110,909` | `65` | `11.39 s` | `9,734 ptok/s` | `180 tok/s` | `180` / `180` | `77%` | `3.5` |
| 14 | **Prefill 192K** | `166,345` | `58` | `12.53 s` | **`13,274 ptok/s`** | **`207 tok/s`** | `207` / `207` | `78%` | `3.8` |

**Concurrent Code (`C1_CODE`, `T>0`, 1 step, `2,048` out tokens per worker, reasoning off):**

| Workers | Aggregate Sustained | End-to-End (sum / wall) | Mean Worker | Avg TTFT | Avg Depth | Stability | CV |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`c=4`** | `775 tok/s` | `738 tok/s` | `194 tok/s` | `183 ms` | `4.7` | `98%` | `2%` |
| **`c=8`** | `985 tok/s` | `952 tok/s` | `123 tok/s` | `96 ms` | `3.1` | `97%` | `2%` |
| **`c=16`** | `1,070 tok/s` | `1,058 tok/s` | `66.9 tok/s` | `199 ms` | `2.5` | `96%` | `1%` |
| **`c=32`** | **`1,467 tok/s`** | `1,458 tok/s` | `45.8 tok/s` | `185 ms` | `22.4` † | `94%` | `0%` |

† `c=32` depth is the report's Σ/avg row; the per-lane depth column contains a few extreme outliers (`2045.0`, `510.8`) so the average is not representative — per-lane medians are dominated by `~20–70`.

- Per-worker spread at `c=32`: `45.8 / 45.9 tok/s` (min / max) — the load is flat across all 32 lanes; `65,536` tokens in `44.9 s` wall.

---

## 3. NVIDIA GeForce RTX 5090 (32 GB) — `TP=1`, `TP=2`, `TP=4` & Tiered `154 GiB` Frontier Streaming

### 3.1 `TP=1` & `TP=2` Highlights (`Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2-VeloQ2-PQD`, Zero-Copy Host-DDR5 PLE)

- **`1× RTX 5090` (`TP=1`, `262K` ctx, `1_FULL_TEST`):** **`258 tok/s` overall median**, **`518–578 tok/s` Code median / `664 tok/s` peak**, **`17.6K ptok/s`** 16K prefill / **`16.9K`** 64K / **`15.0K`** 128K / **`13.6K ptok/s` (`14.51 s`) `192K` clean prefill**, and **`1,217 tok/s` sustained (`2,505` peak, `0%` CV)** at `c=16`!
- **`1× RTX 5090` (`TP=1`, `65 GB` `VeloQ2-4.50bpw-bf16ple` Gold PLE in Host DDR5):** **`481.6 tok/s`** Code, **`196.8 tok/s`** Prose, **`12,425 ptok/s`** 32K prefill (`0 B` VRAM PLE, 100% CUDA graphs).
- **`2× RTX 5090` (`TP=2`, `256K` ctx, `32` lanes, `gdn_ro` `-1.68 GiB` → `max_verify_live=64`):** **`1,519.0 tok/s` aggregate at `c=32`** (`220 ms` TTFT), `444 / 535 tok/s` C Code, `12.1K ptok/s` 128K prefill.
- **`4× RTX 5090` (`TP=4`, `327K` ctx, `32` lanes):** `c=4: 847`, `c=8: 872`, `c=16: 1,076`, **`c=32: 1,373 tok/s` sustained (`1,691` peak, `0%` CV)**.

### 3.2 `TP=1` Tiered MoE Streaming (`L1 VRAM + L2 Pinned DDR5`, `0.00 GB` NVMe Decode)

| Model & Simulated Consumer GPU (`--expert-vram-gb`) | Active L1 Share | `C1_CODE` (`T=0.8`) | `C1_PROSE` (`T=0.8`) | Tideway Prefill | **`CONC` (`T=0.8`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen4-VeloQ2-4.00bpw`** · `12.0 GiB` (tight `24–32 GB`) | `75%` MoE | **`272.6 tok/s`** | `179.3 tok/s` | `11,993 tok/s` | **`c=32: 734.5 tok/s`** |
| **`Qwen4-VeloQ2-4.00bpw`** · `8.0 GiB` (sim **`16 GB` RTX 5080**) | `48%` MoE | **`238.1 tok/s`** | `174.5 tok/s` | `12,027 tok/s` | **`c=32: 685.2 tok/s`** |
| **`Qwen4-VeloQ2-4.00bpw`** · `4.0 GiB` (sim **`12 GB` RTX 5070**) | `22%` MoE | **`156.6–170.2 tok/s`** | `135.0–137.5 tok/s` | `11,908 tok/s` | **`c=32: 451.6 tok/s`** |
| **`Qwen4-VeloQ2-4.00bpw`** · `2.0 GiB` (sim **`8 GB` RTX 5060**) | `8.3%` MoE | **`102.1 tok/s`** | `82.2 tok/s` | `11,985 tok/s` | **`c=32: 381.0 tok/s`** |
| **`Inkling-2-Small-VeloQ1` (`154 GiB`)** · `1× 32 GB RTX 5090` (`DSpark`) | `2.1%` MoE (`4.82 GiB`) | **`15.5 tok/s`** | `11.0–14.4 tok/s` | `1,090–1,097 tok/s` | **`c=2: 15.3 tok/s`** |

---

## 4. NVIDIA RTX PRO 4000 (24 GB) & GeForce RTX 5080 (16 GB) — `TP=2`

- **2× RTX PRO 4000 (`24 GB`, `TP=2`, `VeloQ2-4.00bpw`, `327K` ctx, `14/14` turns clean through `192K`):** Ansi C **`266–358 tok/s`** (`415` peak), Python **`277–397 tok/s`** (**`451` peak**), `192K` cold prefill **`49.19 s` (`3,998 ptok/s`)**.
- **2× GeForce RTX 5080 (`16 GB`, `TP=2`, `VeloQ1-2.26bpw`, `120K` ctx, `12/12` turns clean through `64K`):** Ansi C **`318–335 tok/s`** (**`377` peak**), Python **`280–286 tok/s`**, **`c=4` Code: `567 tok/s` sustained (`638` peak)**.

---

## 5. Cross-Platform Unified Kernel Gain on NVIDIA GB10 `TP=2` (`+71.4%`)

Because VeloEngine keeps **one unified `sm_120f` kernel codebase** parameterized by `device_sm_count()`, the RTX Blackwell optimizations (vocab-parallel `Screen2Bit` `DWarp-v2` and fused `bf12` Hyper-Connections) simultaneously lifted dual-rail RoCEv2 **GB10 `TP=2`** (`Qwen4-35B-A3B-VeloQ1-2.26bpw`, `1_FULL_TEST`) from `63.5 tok/s` to **`109 tok/s` median (`+71.4%`)** and `179 → 232 tok/s` on Ansi C!

---

## 6. Setup & Testing Instructions

See **[RTX_BLACKWELL_TP_SETUP_PREVIEW.md](RTX_BLACKWELL_TP_SETUP_PREVIEW.md)** for one-line installation, model downloads, `TP=1 / TP=2 / TP=4` and `--expert-tier auto` launch recipes, and `curl` / `--probe-binv` test commands.
