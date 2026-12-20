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

## Current status (2026-12-19): scheduler + continuous batching

The server now has a FIFO request scheduler and a continuous-batching slot
engine. Enable it with `--max-batch N` or `MISTRAL5_MAX_BATCH=N` (default 1;
maximum 8). `MISTRAL5_BATCH_WINDOW_MS` (default 2 ms under `max_batch > 1`)
lingers after the first admitted request to collect near-simultaneous arrivals
so a burst batches instead of running the first request alone.

- `max_batch=1`: existing single-sequence path, including MTP speculative
  decode, prefix cache and Pixtral vision.
- `max_batch>1`: text requests use independent per-sequence slots and one
  packed decode forward per round. Eligible requests (same rules as
  `can_spec_greedy`) use per-slot MTP speculative decode (prompt warm, greedy
  or stochastic draft, batched verify across slots, per-slot GDP rollback);
  other requests share the same packed round as plain decode. No prefix cache
  on slots; Pixtral vision requests fall back to the single-sequence path
  after the batch drains. FIFO queue cap: 16 by default
  (`--max-queue`/`MISTRAL5_MAX_QUEUE`), returning HTTP 429 with a JSON error
  when full. Queue timeout default 120 s
  (`--queue-timeout-ms`/`MISTRAL5_QUEUE_TIMEOUT_MS`); optional per-generation
  deadline `--generation-timeout-ms`/`MISTRAL5_GENERATION_TIMEOUT_MS`
  (default off). Client disconnect cancels queued or active work at the next
  decode boundary, never mid-collective on TP2.
- `/health` reports `scheduler.max_batch`, active/queued counts and the
  submitted/admitted/rejected/dropped counters.

Measured on TP2 (official MXFP4 pack, `max_tokens=64`, streaming, fresh
prompts, 8 requests/level):

| concurrency | aggregate tok/s | effective parallelism | mean TTFT |
|---|---|---|---|
| 1 | 56.3 | 1.00 | 0.14 s |
| 2 | 86.9 | 1.55 | 0.21 s |
| 4 | 127.1 | 2.26 | 0.37 s |
| 8 | 158.6 | 2.82 | 0.76 s |

### Cross-engine parity (slot engine vs single-sequence path)

Parity was checked across server configs (`max_batch=1` reference vs
`max_batch=8` slot engine) with identical requests on the official MXFP4
pack. Results are exact (content, reasoning, tool calls, finish reason, token
counts):

- greedy short prompts, streaming and non-streaming;
- long prompt over 2K tokens (sparse DSA path), including a repeated prompt
  (prefix-cache hit on the single path, slot prefill on the batch path);
- tools, JSON schema, `n=2`, and exact logprob floats;
- temp=1 with logprobs, `top_k`, or penalties (paths where the single-sequence
  side uses plain sampling).

Slot MTP runs the same greedy and stochastic speculative algorithm (and RNG
order) as the single-sequence path; `MISTRAL5_STOCHASTIC_MTP=0` still forces
both paths to the plain sampler for exact cross-config temp>0 parity.

The 116-check verification matrix was also re-run with `max_batch=1`: 116
PASS / 0 FAIL. Concurrency harness `parity,mixed,cancel,stress,vision`: all
PASS. Cancellation now classifies as
`server_stopped_aborted_generation_or_freed_quickly` (probe latency ~0.15 s).
TP1 (`max_batch=4`): 38.3 -> 60.1 -> 80.5 tok/s at c=1/2/4, parity PASS.

### Cross-config parity checker (`scripts/mistral5_parity_check.py`)

`scripts/mistral5_parity_check.py` is a reusable, read-only, stdlib-only
deterministic cross-config parity checker. It captures a fixed suite of
requests against one running server and compares canonical outputs exactly
against a saved reference from another configuration (for example a
`max_batch=1` reference vs `max_batch=8`). Cases cover greedy short
non-stream/stream, long >2K-token sparse-DSA prompt non-stream/stream,
repeated long prompt (prefix-cache hit on the single path), tools auto
non-stream/stream, JSON schema, content logprobs (+ `top_logprobs`)
non-stream/stream, `n=2`, temp=1 with `top_k` (plain sampling), and seeded
temp=1 repeated twice.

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
summary; exit status is 0 only when all compared cases match.

The stochastic-MTP caveat applies: by default the single-sequence path uses
stochastic MTP sampling while the slot engine uses plain sampling, so a
seeded temp=1 request can differ across configs. Set
`MISTRAL5_STOCHASTIC_MTP=0` on a `max_batch=1` reference to force plain
sampling for exact temp>0 comparison, or pass
`--ignore-temp1-mtp-difference` to report only the `temp1_seeded_twice` case
as `IGNORED` instead of failing (repeat determinism and all other cases are
still checked strictly).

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
