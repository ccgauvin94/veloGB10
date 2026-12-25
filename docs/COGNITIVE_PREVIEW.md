# VeloEngine Cognitive Runtime (`--cognitive-*`) — Overview, Benchmarks & Testing Guide (**PREVIEW - BETA**)

> [!WARNING]
> **PREVIEW - BETA FUNCTIONALITY:** VeloEngine's native Cognitive Runtime (`--cognitive-anti-spin`, `--cognitive-max-think`, and `--cognitive-lookup`) is shipped as a **PREVIEW - BETA** feature set in `velo_inference v0.9.0`. All three flags default to **`off`** (`0 B` extra memory, `0` log lines, `0` latency overhead, untouched baseline behavior) and can be enabled independently or composed together on standard OpenAI-compatible `/v1/chat/completions` and `/v1/completions` endpoints.

---

## 1. Overview: Three Orthogonal Zero-VRAM Cognitive Controls

Modern reasoning models (`<think>...</think>`) fail in three predictable ways during production sampled inference (`temperature > 0`):
1. **Closed-world overthinking spirals:** The model solves the problem halfway through `<think>`, then burns thousands of tokens in compulsive re-verification loops (`"Wait, let me double-check with another method..."`) until hitting `max_tokens` without emitting a final answer.
2. **Hard output-ceiling truncation:** Long reasoning chains hit `max_tokens` mid-sentence or mid-code-fence inside `<think>`, leaving `content` empty.
3. **Open-world factual / API uncertainty:** On niche specs, RFCs, CVEs, or post-cutoff releases, the model hesitates between competing identifiers inside `<think>` and either guesses wrong or paces in circles, while standard Pre-Turn RAG fails on multi-hop prompts by cramming multiple sub-questions into one search query.

VeloEngine `v0.9.0` addresses all three natively inside the Rust engine — **with `0 B` GPU VRAM overhead, zero Python subprocesses, and full compatibility with `temperature > 0` speculative decoding and `32`-lane concurrency**:

| CLI Flag | Default | GPU VRAM | Scope | What It Solves |
| :--- | :---: | :---: | :--- | :--- |
| **`--cognitive-anti-spin <off\|on>`** | `off` | **`0 B`** | Closed-world reasoning (all families, `32` lanes, `TP=1..8`) | Detects local micro-stutter & long-range compulsive re-verification loops inside `<think>` and rescues them via non-destructive commit nudges. |
| **`--cognitive-max-think <off\|%N\|N>`** | `off` | **`0 B`** | Budget guardrail (all families, `32` lanes, `TP=1..8`, + API `thinking_token_budget`) | Injects a boundary-deferred soft wrap-up at `85%` of budget (closing open code fences cleanly) and forces `</think>` at `100%` while blocking `<think>` reopen. |
| **`--cognitive-lookup <off\|brave\|endpoint\|on>`** | `off` | **`0 B`** | Open-world mid-thought Web-RAG (`13.55M` pure-Rust CPU classifier) | Monitors token-level entropy + top-5 candidates inside `<think>`, pauses on factual lookup spikes (`p_lookup >= 0.55`), frees the GPU lane during web search, and injects verified snippets directly into `<think>` with prefix-cache KV reuse. |

> **No-think requests are never touched:** Whenever thinking is disabled for a request (`reasoning_effort: 0`, `"reasoning_effort": "none"`, `"thinking": false`, `"thinking": {"type": "disabled"}`), all three cognitive mechanisms bypass the request completely (`0` interventions, `0` web calls, `0` reasoning tokens).

---

## 2. Architecture & Measured Performance Numbers

### 2.1 `--cognitive-anti-spin on` — Dual-Mode Semantic Spin-Loop Detector

Runs strictly on emitted `u32` token IDs inside `<think>` in exact SPMD lockstep across all TP ranks (`~10–512 KiB` CPU ring/hash state per active lane, `~0.01 ms` CPU cost every `24` thinking tokens):

- **Mode A — Micro-Spin (Sustained Local Circular Stutter):** Monitors a rolling `140`-token window across consecutive checks for 4-gram lexical collapse (`uniq4 < 0.45`, or dense hesitation bursts `hes >= 7 && uniq4 < 0.72`). Injects a first-person commit pivot (`micro_pivot`) and clears rolling counters.
- **Mode B — Macro-Spin (Long-Range Verbatim Echo & Compulsive Re-Checking):** Compares `12`-token FNV-1a hashes (`echo12`) in the trailing `160` tokens against `<think>` history strictly older than `240` tokens, paired with a rolling `1,800`-token window of high-specificity re-check phrases (`double check`, `re-check`, `another method`, `recalculate`, `start over`), gated past `1,200` thinking tokens (`never` triggers when `echo12 == 0.00`).
  - **Stage 1 (`soft_commit_nudge`, non-destructive):** Preserves the entire valid derivation and injects a concise in-thought nudge instructing the model to stop redundant re-checks if verified, or advance directly to the next unresolved step.
  - **Stage 2 (`force_close_think`):** Reserved strictly for unmistakable post-nudge loops (`>= 800` tokens after a prior nudge with sustained collapse or `echo12 >= 0.70`).
- **CUDA-Graph & Speculation Safe:** Interventions arm `32` tokens ahead so speculative depth clamps cleanly to `0` at the injection boundary with `0%` TPS penalty during normal generation.

#### Measured Controlled A/B Results (`Qwen4-35B-A3B-VeloQ2-4.00bpw` + `DWarp-v2`, `TP=2`, `T=0.7, top_p=0.95`)

Evaluated across `36` programmatically verified closed-world prompts (`10` exact arithmetic/bitwise `calc`, `10` conceptual/code branch traps `fork`, `8` multi-constraint deduction `spin`, `8` confident controls `ctrl`):

| Evaluation Regime | Baseline (`off`) | **`--cognitive-anti-spin on`** | Measured Gain |
| :--- | :---: | :---: | :--- |
| **`2,048`-Token Budget (`36` prompts)** | `50.0%` (`18/36`) | **`88.9%` (`32/36`)** | **`+38.9 pts` (`+14` fixed / `0` broken)**, `-12%` tokens, **`0` triggers on `8/8` controls** |
| **`8,192`-Token Generous Budget (`18` hardest prompts)** | `66.7%` (`12/18`) | **`94.4%` (`17/18`)** | **`+27.7 pts` (`+5` fixed / `0` broken)**; **`97.2%` (`35/36`)** full-suite equivalent |
| **Average Tokens (`8,192` hard suite)** | `5,554.2 tok` | **`2,368.7 tok`** | **`-57.4%` (`2.34×` fewer tokens)** (`15/17` resolved from a single `soft_commit_nudge`!) |
| **Average Wall Time (`8,192` hard suite)** | `134.94 s` | **`58.97 s`** | **`-56.3%` (`2.29×` faster end-to-end)** |

---

### 2.2 `--cognitive-max-think <off|%N|N>` — Soft + Hard Thinking Budget Guardrail

Caps reasoning length either as a percentage of the request's effective `max_tokens` (e.g. `--cognitive-max-think %75`, activating on requests with `max_tokens >= 500`) or as an absolute token count (e.g. `--cognitive-max-think 4096`):
- **85% Regime-Aware Soft Wrap-Up:** At `85%` of the resolved thinking budget, waits for the next clean sentence, paragraph, or Markdown code-fence boundary (up to `384` tokens; automatically closes an open ```` ``` ```` fence if needed) and injects a natural first-person wrap-up cue so the model summarizes its derivation instead of cutting off abruptly.
- **100% Hard `</think>` Close + Reopen Guard:** If the model is still inside `<think>` at `100%` of budget, emits the family's exact end-of-thinking sequence (`</think>`) and monitors the next `8` answer steps to block any immediate `<think>` reopen before KV commit.
- **Per-Request API Override:** Clients can also pass `"thinking_token_budget": 2048` (or `-1` for unlimited) per request in `/v1/chat/completions` or `/v1/completions` JSON bodies even when `--cognitive-max-think` is `off`.

---

### 2.3 `--cognitive-lookup <off|brave|endpoint|on>` — Mid-Thought Epistemic Web-RAG

Uses our open-weights **`13.55M`-parameter distilled ELECTRA sensor** (**[`doth4580/velo-epistemic-classifier-electra-13m`](https://huggingface.co/doth4580/velo-epistemic-classifier-electra-13m)**, `52 MB` FP32 safetensors, executed in pure Rust on host CPU threads via SIMD/NEON in `~9 ms` with **`0 B` GPU VRAM**):

```mermaid
flowchart LR
    A["Stream <think> tokens (T > 0)"] --> B{"Entropy Pre-Gate (<200 ns)\np1 <= 0.85 & H >= 0.45"}
    B -- "~92% Confident" --> A
    B -- "Uncertain" --> C["Pure-Rust CPU ELECTRA-13M\n(0 B GPU VRAM, ~9 ms)"]
    C -- "p_lookup < 0.55\n(Stylistic / Compute)" --> A
    C -- "p_lookup >= 0.55\n(Factual Lookup Spike)" --> D["Release GPU lane + Synthesize\nentity-anchored 4-9 word query"]
    D --> E["Async Brave API or\nCustom HTTP JSON Endpoint"]
    E --> F["Inject [Web evidence ...] into <think>\n& Resume via Prefix-Cache KV"]
    F --> A
```

- **Non-Blocking Multi-Segment Relay:** When `p_lookup >= 0.55` fires inside `<think>`, the orchestrator drops the paused segment's channel immediately so **other concurrent GPU lanes keep running at full speed** during the `~800–950 ms` network lookup, then resumes generation seamlessly via `--prefix-cache on`.
- **Entity-Anchored Query Synthesis & Deduplication:** Carries explicit spec/protocol identifiers (`RFC`, `PEP`, `FIPS`, `CVE`, `HTTP/3`, `TLS 1.3`) from the user prompt into a fast `no_think` query-synthesis turn and deduplicates repeated queries (`Jaccard >= 0.45`, default `--cognitive-lookup-max 2`).
- **Spoof Guard:** Protects the `[Web evidence for "...":` sentinel so the model cannot hallucinate fake citations in-context after seeing an injected block.

#### Measured Benchmark Results (`Qwen4-35B-A3B` at `T=0.7, top_p=0.95` across `18` Factual / Multi-Hop / Post-Cutoff Engineering Prompts, `42` Sub-Facts)

| Condition | Exact Accuracy | Sub-Fact Accuracy | Multi-Hop (`5` items) | Confident Controls (`3`) | Avg Completion Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline `<think>` (no web)** | `72.2%` (`13/18`) | `76.2%` (`32/42`) | `40.0%` (`2/5`) | `100.0%` (`0` web) | `851.3 tok` |
| **Standard Pre-Turn RAG (search before `<think>`)** | `77.8%` (`14/18`) | `90.5%` (`38/42`) | `60.0%` (`3/5`) | `100.0%` (`3` unnecessary web calls) | `547.2 tok` |
| **Mid-Thought Epistemic RAG (`--cognitive-lookup`)** | **`94.4%` (`17/18`)** | **`97.6%` (`41/42`)** | **`100.0%` (`5/5`)** | **`100.0%`** (`0` false-positive live engine searches) | **`554.9 tok` (`-34.8%` vs base)** |

*(In live native HTTP `/v1/chat/completions` streaming SSE + JSON verification on `Qwen4-35B-A3B-VeloQ1-2.26bpw` with `--cognitive-lookup brave --cognitive-max-think %75`, exact accuracy rose `+16.7 pts` (`61.1% → 77.8%`, `+40.0 pts` on multi-hop) with `0` regressions, `-8.7%` fewer tokens, `0` searches on all confident controls, and `0` searches when `reasoning_effort: 0`.)*

---

## 3. How to Test the Cognitive Features Step by Step

### Step 1 — Download a Reasoning Model (and Optional `13.5M` Epistemic Classifier)

```bash
# Example target model + drafter (works with any supported reasoning family!)
hf download doth4580/Qwen4-35B-A3B-VeloQ2-4.00bpw --local-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw
hf download doth4580/Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 --local-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4

# Only needed if testing `--cognitive-lookup` (52 MB CPU classifier — auto-discovered from HF cache!):
hf download doth4580/velo-epistemic-classifier-electra-13m
```

### Step 2 — Launch `velo_inference` with Cognitive Controls Enabled

#### Option A: Closed-World Only (`--cognitive-anti-spin on` + `--cognitive-max-think %75`, Zero External Network)
```bash
velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 \
  --dense-dtype auto --ple-offload auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 32 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on \
  --cognitive-anti-spin on \
  --cognitive-max-think %75
```

#### Option B: Full Stack Including Mid-Thought Web-RAG (Brave Search API or Local SearXNG / Custom JSON Endpoint)
```bash
# With Brave Search API (`BRAVE_API_KEY` env var):
BRAVE_API_KEY="YOUR_BRAVE_API_KEY" velo_inference --server --host 0.0.0.0 --port 9000 \
  --model-dir ./Qwen4-35B-A3B-VeloQ2-4.00bpw \
  --spec-source dwarp --draft-dir ./Qwen4-35B-A3B-DotH-DWarp-v2-VeloQ2-PQD-NVFP4 \
  --dense-dtype auto --ple-offload auto \
  --kv-cache k8v4 --kv-pool lazy --kv-pool-gb 32 \
  --max-batch 32 --max-seq-len 262144 --max-tokens 65536 \
  --prefix-cache on \
  --cognitive-anti-spin on \
  --cognitive-max-think %75 \
  --cognitive-lookup brave

# Or with a self-hosted SearXNG / custom HTTP JSON endpoint (no API key required):
# Replace `--cognitive-lookup brave` with:
#   --cognitive-lookup endpoint --cognitive-lookup-endpoint "http://127.0.0.1:8080/search?q={query}&format=json"
```

At boot, you will see confirmation lines on the head rank:
```text
[anti-spin] ON: dual-mode semantic spin detector active across all 32 lanes & topologies ...
[epistemic-lookup] ON: backend=brave thresh=0.55 max_lookups=2 visible=true classifier=... (loaded in 106ms, warmup 9.0ms CPU)
```

---

### Step 3 — Run Verification Tests (`curl`)

#### Test 1: Spin-Prone Deduction Puzzle (`--cognitive-anti-spin` + `--cognitive-max-think`)
Without anti-spin, reasoning models frequently re-check water-jug / river-crossing / Zebra constraints past `2,048` tokens. Run at `temperature: 0.7` with a `2048`-token cap:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 2048,
    "messages": [{
      "role": "user",
      "content": "You have an 8-liter jug full of water and empty 5-liter and 3-liter jugs. Find the minimum number of pourings to measure exactly 4 liters, and state that minimum integer clearly at the end."
    }]
  }' | jq '{content: .choices[0].message.content, reasoning_tokens: .usage.completion_tokens_details.reasoning_tokens, finish_reason: .choices[0].finish_reason}'
```
Watch the server log for `[anti-spin] macro ... -> action=soft_commit_nudge` if the model enters a compulsive re-verification loop, and confirm `finish_reason` is `"stop"` with the exact answer (`6` pourings).

#### Test 2: Per-Request `thinking_token_budget` Guardrail
```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "temperature": 0.7,
    "max_tokens": 1024,
    "thinking_token_budget": 256,
    "messages": [{"role": "user", "content": "Derive the closed-form sum of k^2 for k=1..n and evaluate it at n=20."}]
  }' | jq '{content: .choices[0].message.content, reasoning_tokens: .usage.completion_tokens_details.reasoning_tokens}'
```

#### Test 3: Multi-Hop Mid-Thought Web-RAG (`--cognitive-lookup`)
Ask a two-part question spanning two unrelated software projects so you can observe two separate surgical mid-thought queries injected directly into `reasoning_content`:

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 1536,
    "messages": [{
      "role": "user",
      "content": "Answer both precisely: (1) Which exact SQLite version introduced STRICT tables? (2) Which exact PostgreSQL major.minor version introduced Serializable Snapshot Isolation (SSI)?"
    }]
  }' | jq '{content: .choices[0].message.content, reasoning_excerpt: (.choices[0].message.reasoning_content[-600:])}'
```
Expected server log: two `[epistemic-lookup]` spikes (one querying SQLite `STRICT` tables → `3.37.0`, one querying PostgreSQL `SSI` → `9.1`) and inline `[Web evidence for "...": ...]` blocks inside `reasoning_content`.

#### Test 4: `reasoning_effort: 0` Bypass Verification (`0` Reasoning Tokens, `0` Lookups)
```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-VeloQ2-4.00bpw",
    "temperature": 0,
    "max_tokens": 32,
    "reasoning_effort": 0,
    "messages": [{"role": "user", "content": "Reply with OK only."}]
  }' | jq '{content: .choices[0].message.content, reasoning_tokens: .usage.completion_tokens_details.reasoning_tokens}'
```

---

## 4. Reference Summary of All `--cognitive-*` CLI Flags

| Flag | Values / Default | Description |
| :--- | :--- | :--- |
| `--cognitive-anti-spin` | `off` *(default)* \| `on` | Enable zero-VRAM dual-mode micro/macro spin-loop detector across all families and 32 lanes. |
| `--cognitive-max-think` | `off` *(default)* \| `%1..%95` \| `<INT>` | Server-wide soft (`85%`) + hard (`100%`) thinking token budget for requests with `max_tokens >= 500`. |
| `--cognitive-lookup` | `off` *(default)* \| `brave` \| `endpoint` \| `on` | Enable mid-thought epistemic Web-RAG (`brave`/`on` uses `BRAVE_API_KEY`; `endpoint` uses custom HTTP JSON URL). |
| `--cognitive-classifier-dir` | `<DIR or HF_REPO>` *(auto HF cache)* | Path or HF repo ID for [`doth4580/velo-epistemic-classifier-electra-13m`](https://huggingface.co/doth4580/velo-epistemic-classifier-electra-13m). |
| `--cognitive-lookup-threshold` | `0.55` *(default, `(0, 1)`)* | Calibrated `p_lookup` probability threshold required to pause `<think>` and trigger retrieval. |
| `--cognitive-lookup-max` | `2` *(default, `1..=8`)* | Maximum mid-thought lookups allowed per request. |
| `--cognitive-lookup-endpoint` | `http(s)://...` | Custom JSON search endpoint (`{query}` placeholder or `?q=...&format=json`, accepts SearXNG `results[]` or generic `snippets[]`). |
| `--cognitive-lookup-visible` | `on` *(default)* \| `off` | Include injected `[Web evidence ...]` blocks inside streamed/returned `reasoning_content`. |

---

## 5. Related Documentation

- **RTX / RTX PRO Blackwell Support (`PREVIEW - BETA`):** [RTX_BLACKWELL_PREVIEW_OVERVIEW.md](RTX_BLACKWELL_PREVIEW_OVERVIEW.md)
- **All Supported Models & Launch Recipes:** [usage-guides/BEST_WAYS_TO_RUN.md](usage-guides/BEST_WAYS_TO_RUN.md)
