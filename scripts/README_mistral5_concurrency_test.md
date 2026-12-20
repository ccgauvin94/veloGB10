# Mistral 5 Nano concurrency test / benchmark harness

`scripts/mistral5_concurrency_test.py` is a read-only, stdlib-only concurrency
acceptance/benchmark harness for the Mistral 5 Nano OpenAI-compatible server.
It does not restart, reconfigure, or write to the server; it only issues HTTP
requests (and optionally scans a local mirror of the server log).

## Quick start

```bash
# Full default run (throughput, parity, mixed, cancel, stress, log)
python3 scripts/mistral5_concurrency_test.py \
  --base-url http://127.0.0.1:9100 --model mistral-5-nano \
  --concurrency 1,2,4,8 --max-tokens 64 --stream \
  --json-out /tmp/mistral5_conc.json

# Pick suites (comma-separated; --mode is an alias for --suites)
python3 scripts/mistral5_concurrency_test.py --suites throughput,parity
python3 scripts/mistral5_concurrency_test.py --mode mixed,cancel,stress

# Include vision (2 concurrent image requests; skipped cleanly if unsupported)
python3 scripts/mistral5_concurrency_test.py --include-vision
```

Useful flags: `--nonstream` (default), `--timeout`, `--requests-per-level`
(default `max(concurrency)`), `--parity-max-tokens`, `--burst`,
`--burst-max-tokens`, `--abort-repeats`, `--abort-max-tokens`, `--seed`,
`--run-id`, `--log-path`, `--log-start-offset`, `--json-out`.

## Suites

1. **throughput** — N fresh prompts (unique early-prefix salt so prefix caching
   cannot confound results) at each `--concurrency` level. Reports per-request
   latency, wall time, aggregate completion tok/s, streaming TTFT, speedup /
   effective parallelism vs a serial request, and latency inflation.
   `effective_parallelism = (N * single_request_latency) / wall`:
   ~1.0 means a global lock serializes work; ~c means genuine parallelism.
2. **parity** — greedy outputs at concurrency N must byte-for-byte match the
   same requests run serially (content, reasoning, tool calls, finish reason,
   prompt/completion token counts). Also checks `temperature=1` + fixed seed
   determinism between a serial reference and two concurrent identical calls.
3. **mixed** — simultaneous short/long prompts, streaming + non-streaming, one
   tool-call request, one JSON-schema request. Verifies all HTTP 200, complete
   SSE (`[DONE]`, no data after `[DONE]`, no parse errors), valid tool/JSON
   structure, and output equality with serial references (no cross-talk).
4. **vision** (`--include-vision`) — two concurrent requests with a tiny
   in-process red|blue PNG data URI; verifies 200 and coherent left=red /
   right=blue answers. Skips cleanly if the server rejects image input as
   unsupported.
5. **cancel** — starts a long streaming generation, closes the client socket
   after the first delta, immediately sends a normal probe request, and
   classifies whether the server stopped the aborted generation or kept
   generating (probe queued). Reports the observed behavior rather than
   assuming cancellation works.
6. **stress** — burst of 12 (default) requests. Verifies every request ends as
   200, a clean 429 with JSON error, or a clean client timeout; no 5xx,
   connection errors, or hangs; `/health` remains OK.
7. **log** (`--log-path`) — scans only bytes appended during the run for
   error/panic/desync/abort/fatal/exception/failed/warning signatures while
   ignoring normal `[pipe]`, `[mistral5-prefix]`, `[spec]`, and `[spec-dbg]`
   lines. Remote logs (e.g. on `eous`) cannot be read directly by the script:
   mirror the log locally or pull a slice. For a static slice use
   `--log-start-offset 0`:

   ```bash
   # Option A: live local mirror while the test runs (script records start offset)
   ssh eous 'tail -n 0 -f /tmp/velo-tp2-head.log' > /tmp/velo-mirror.log &
   python3 scripts/mistral5_concurrency_test.py --log-path /tmp/velo-mirror.log ...
   kill $!

   # Option B: pre-pull a slice around the run, then scan it separately
   ssh eous 'wc -c < /tmp/velo-tp2-head.log'   # start offset before run
   # ... run tests ...
   ssh eous 'tail -c +$((OFFSET + 1)) /tmp/velo-tp2-head.log' > /tmp/velo-slice.log
   python3 scripts/mistral5_concurrency_test.py --suites log \
     --log-path /tmp/velo-slice.log --log-start-offset 0
   ```

## Current status (2026-12-20): slot engine is the only path

The server has a FIFO request scheduler and a continuous-batching slot engine.
Every request — including `max_batch=1` — runs through the slot engine; there
is no separate single-sequence engine or fallback path. `max_batch=1` is simply
one active slot. Enable more concurrent slots with `--max-batch N` or
`MISTRAL5_MAX_BATCH=N` (default 1; maximum 8). `MISTRAL5_BATCH_WINDOW_MS`
(default 2 ms under `max_batch > 1`; no linger at `max_batch=1`) lingers after
the first admitted request to collect near-simultaneous arrivals so a burst
batches instead of running the first request alone.

- Each active request owns an independent per-sequence slot with its own KV
  caches, GDP state, `hidden_hist`, `last_hidden`, MTP KV and lazy GDP verify
  checkpoints, and `cur_pos`. One packed decode round can mix plain single-token
  steps with MTP verify groups (anchor + up to 3 drafts) across slots.
- Text, Pixtral vision, and mixed MTP/plain slots all run in the slot engine.
  Vision requests encode the Pixtral tower on the head/TP1 before
  `Op::SlotForward`, then both TP2 ranks join the lockstep embedding broadcast
  and scatter embeddings per slot prefill chunk; there is no vision fallback
  path.
- Eligible requests use per-slot MTP speculative decoding (prompt `SlotWarm`,
  greedy when `temperature <= 0`, stochastic GPU draft + verify when
  `temperature > 0`); ineligible requests share the same packed round as plain
  decode. Eligibility requires no presence/frequency penalty, default extra
  sampling (no repetition penalty/logit bias), no JSON schema, no logprobs, and
  loaded MTP weights; stochastic MTP additionally requires default `top_k`/
  `top_p` (`min_p` is supported).
- Greedy MTP depth adapts to the number of active MTP slots: one slot uses
  `MISTRAL5_MTP_DEPTH` (default 3); multiple slots use depth 1 by default
  (`MISTRAL5_MTP_GREEDY_CONC_SLOTS` default 2, `MISTRAL5_MTP_GREEDY_CONC_DEPTH`
  default 1, `MISTRAL5_MTP_ADAPTIVE=0` disables). Greedy verification is exact
  argmax so outputs do not change; stochastic MTP keeps a fixed depth to
  preserve seeded RNG-sequence parity.
- Routed MoE experts default to adaptive top-k: keep at least 6 and at most 10
  experts covering 90% of routing weight; MoE layers 0, 1, 27 and the MTP
  layer keep all 10. Dropped slots point at the token's top expert with weight
  0, and the ungrouped kernels early-skip zero-weight pair reads.
  `MISTRAL5_TOPK_ADAPTIVE=0` restores full top-10 on all layers. Set the env
  var identically on both TP2 ranks.
- Prefix caching (memory + optional disk, per rank) works on slots, with the
  TP2 `SlotForward { prefix_len }` / `Op::PrefixAck` lockstep handshake.
  Text-only slots snapshot/restore KV, GDP, `hidden_hist` and `last_hidden`.
- FIFO queue cap: 16 by default (`--max-queue`/`MISTRAL5_MAX_QUEUE`), returning
  HTTP 429 with a JSON error when full. Queue timeout default 120 s
  (`--queue-timeout-ms`/`MISTRAL5_QUEUE_TIMEOUT_MS`); optional per-generation
  deadline `--generation-timeout-ms`/`MISTRAL5_GENERATION_TIMEOUT_MS` (default
  off). Client disconnect cancels queued or active work at the next decode
  boundary, never mid-collective on TP2.
- `/health` reports `scheduler.max_batch`, active/queued counts and the
  submitted/admitted/rejected/dropped counters.
- There is no parity environment switch: stochastic vs greedy MTP is
  determined solely by the request temperature and eligibility rules above.

Known limitations:

- MTP speculative decoding uses the eligibility restrictions listed above;
  ineligible requests fall back to plain sampling *inside the slot engine*,
  not to a separate engine.
- Prefix cache entries are text-only; media prompts never restore or populate
  the text-only cache, and exact-length hits still run `lm_head` on the head
  (KV/GDP/prefill forward is skipped).
- Pixtral vision prefill is serialized per request at admission and is not
  prefix-cached; embeddings are broadcast in lockstep under TP2.
- At most 8 active slots (`MAX_BATCH_SLOTS`), at most 32 packed rows per round
  (8 slots x 4 MTP verify rows); MTP depth is clamped to 1..3.
- Prefix snapshot capture is synchronous after slot prefill (correctness first;
  not deferred off TTFT).
- Cancellation and timeouts are checked at decode-round / prefill / choice
  boundaries, so an in-flight TP2 collective is never split.

Measured on TP2 (official MXFP4 pack, slot engine, `max_tokens=64`, streaming,
fresh prompts, 8 requests/level):

| concurrency | aggregate tok/s | effective parallelism | mean TTFT |
|---|---|---|---|
| 1 | 81.4 | 1.00 | 0.16 s |
| 2 | 116.5 | 1.43 | 0.20 s |
| 4 | 149.5 | 1.84 | 0.40 s |
| 8 | 152.5 | 1.87 | 0.88 s |

(Measured with per-slot MTP, adaptive greedy depth and adaptive top-k enabled.)

### Cross-config parity (`max_batch=1` single slot vs `max_batch=8`)

Parity was checked across server configs (`max_batch=1` vs
`max_batch=8` slot engine) with identical requests on the official MXFP4
pack, and the 116-check verification matrix was re-run with `max_batch=1`:
116 PASS / 0 FAIL. Results are exact (content, reasoning, tool calls, finish
reason, token counts):

- greedy short prompts, streaming and non-streaming;
- long prompt over 2K tokens (sparse DSA path), including a repeated prompt
  (prefix-cache hit in the slot engine);
- tools, JSON schema, `n=2`, and exact logprob floats;
- temp=1 with logprobs, `top_k`, or penalties (MTP-ineligible paths that use
  plain slot sampling on all configs);
- seeded temp=1 default (stochastic MTP) is deterministic and matches across
  configs because all configs run the same per-slot MTP/sampling code.

Concurrency harness `parity,mixed,cancel,stress,vision`: all PASS.
Cancellation classifies as
`server_stopped_aborted_generation_or_freed_quickly` (probe latency ~0.15 s).
TP1 (`max_batch=4`): 38.3 -> 60.1 -> 80.5 tok/s at c=1/2/4, parity PASS.

### Cross-config parity checker (`scripts/mistral5_parity_check.py`)

`scripts/mistral5_parity_check.py` is a reusable, read-only, stdlib-only
deterministic cross-config parity checker. It captures a fixed suite of
requests against one running server and compares canonical outputs exactly
against a saved reference from another configuration (for example a
`max_batch=1` single-slot reference vs `max_batch=8`). Cases cover greedy short
non-stream/stream, long >2K-token sparse-DSA prompt non-stream/stream,
repeated long prompt (prefix-cache hit in the slot engine), tools auto
non-stream/stream, JSON schema, content logprobs (+ `top_logprobs`)
non-stream/stream, `n=2`, temp=1 with `top_k` (plain slot sampling), and seeded
temp=1 default repeated twice (stochastic MTP determinism).

```bash
# Capture reference on config A (e.g. max_batch=1)
python3 scripts/mistral5_parity_check.py --base-url http://127.0.0.1:9100 \
  --suite full --save /tmp/mistral5_ref.json

# Compare config B (e.g. max_batch=8) against the reference
python3 scripts/mistral5_parity_check.py --base-url http://127.0.0.1:9100 \
  --suite full --compare /tmp/mistral5_ref.json

# Quick smoke (use --suite quick on both save and compare)
python3 scripts/mistral5_parity_check.py --suite quick --save /tmp/mistral5_q.json
python3 scripts/mistral5_parity_check.py --suite quick --compare /tmp/mistral5_q.json
```

Canonical comparison ignores volatile `id`, `created`, and tool-call ids,
while comparing status, finish reason, content, `reasoning_content`,
`tool_calls`, prompt/completion token counts, and requested logprob entries
(token/logprob/top_logprobs). Streaming cases also verify SSE integrity
(`[DONE]` exactly once, no data after `[DONE]`, no parse errors, usage
present). Outputs are checked exactly, with per-case `PASS`/`DIFF` and a
summary; exit status is 0 only when all compared cases match. Because
`max_batch=1` and larger batches share the same slot engine, no environment
switch or ignored-case exception is needed for temp=1.

### Baseline before batching (for comparison)

Previously the server guarded model execution with a single global
`Arc<Mutex<Mistral5Model>>`. All concurrency tests passed correctness-wise
(parity, mixed, vision, stress), but throughput showed pure queueing:

- wall time is ~constant at `N * single_request_latency` for every
  concurrency level;
- speedup / `effective_parallelism` stays ~1.0 even at c=8, and aggregate
  completion tok/s is flat (~single-stream decode rate);
- per-request mean latency and TTFT inflate with queue position (~4x at c=8
  for an 8-request burst);
- cancellation: closing the client socket typically does **not** free the
  server quickly — the probe waits for the aborted generation to finish unless
  the server implements disconnect-aware cancellation.

After true batching/scheduling lands, keep the same harness as the acceptance
gate: parity and mixed must remain deterministic and isolated, SSE clean, and
stress must stay free of 5xx/hangs, while `effective_parallelism` should rise
toward `c`, aggregate completion tok/s should scale up, and queueing latency /
TTFT under load should drop. Cancellation classification should move to
"stopped/freed quickly" if abort handling is added.
