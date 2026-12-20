#!/usr/bin/env python3
"""Concurrency test / benchmark harness for the Mistral-5 Nano OpenAI server.

This script is a *read-only* load/acceptance harness.  It never restarts,
reconfigures, or writes to the server; it only sends HTTP requests and
optionally scans a local log mirror.

Usage
-----
    python3 scripts/mistral5_concurrency_test.py \
        --base-url http://127.0.0.1:9100 --model mistral-5-nano \
        --concurrency 1,2,4,8 --max-tokens 64 --stream \
        --json-out /tmp/mistral5_conc.json --log-path /tmp/velo-tp2-head.log

    # Pick suites (comma separated; --mode is an alias for --suites)
    python3 scripts/mistral5_concurrency_test.py --suites throughput,parity
    python3 scripts/mistral5_concurrency_test.py --mode mixed,cancel,stress
    python3 scripts/mistral5_concurrency_test.py --include-vision

Suites
------
1. throughput : N fresh prompts (unique early-prefix salt so prefix caching
   cannot confound the measurement) at each concurrency level.  Reports
   per-request latency, total wall time, aggregate completion tok/s, TTFT for
   streaming, speedup / effective parallelism vs a single serial request
   (serialized_wall = N * serial_service_latency; effective_parallelism =
   serialized_wall / wall, ~1.0 means a global lock serializes execution, ~c
   means true scheduler/batching parallelism), and latency inflation vs serial
   (which exposes queue wait).
2. parity     : deterministic greedy outputs from N concurrent requests must
   equal the same requests run serially (content, reasoning, tool calls,
   finish reason, prompt/completion token counts).  Also checks temp=1 seeded
   determinism (serial reference vs 2 concurrent identical requests).
3. mixed      : simultaneous short + long prompts, streaming + non-streaming,
   a tool-call request and a JSON-schema request.  Checks HTTP 200, complete
   and parseable SSE, expected structure, and output equality with serial
   references (no cross-talk).
4. vision     : with --include-vision, two concurrent image requests with a
   tiny in-process red|blue PNG data URI; asserts 200 + coherent answers.
   Skips cleanly if the server reports vision is unsupported.
5. cancel     : starts a long streaming generation, closes the client
   connection early, immediately probes the server with a normal request, and
   reports whether the server actually stopped the aborted generation or kept
   running it (mutex/queue behavior is reported, not assumed).
6. stress     : burst of >active-limit requests (default 12).  All must either
   succeed or fail cleanly (429 with JSON error, or clean client timeout); no
   5xx / hangs / connection errors, and the server must remain healthy.
7. log        : optional (--log-path LOCAL_FILE).  Scans only the bytes
   appended during the run for error/panic/desync/abort signatures, ignoring
   known-normal [pipe], [mistral5-prefix], [spec], and [spec-dbg] lines.
   If the server log lives on another host (e.g. ``eous``), mirror the log
   slice locally and pass the local file path; offsets are measured locally
   and a remote file cannot be scanned directly.

What to expect once batching/scheduling lands
---------------------------------------------
With the current single global ``Arc<Mutex<Mistral5Model>>`` server, every
request's model execution is serialized: wall time at concurrency c is
approximately the serialized service time (N * single-request latency),
effective parallelism / speedup vs serial is ~1.0 regardless of c, per-request
latency is inflated by queue wait ((N+1)/2 * service time for an all-at-once
burst), TTFT under load includes queue wait, and aggregate completion tok/s is
flat.  A real scheduler / continuous-batching implementation should keep
per-request output parity intact while effective parallelism rises toward c
and aggregate completion tok/s scales up (speedup > 1, ideally approaching c
for independent decodes), with lower queueing latency.  Parity / mixed /
cancel / stress are the correctness gates: outputs must remain deterministic
and isolated, SSE must stay well-formed, cancellation must not wedge the
server, and burst load must not produce 5xx or hangs.

Dependencies: Python standard library only (http.client, threading,
concurrent.futures, argparse, json, zlib, struct, base64, re, etc.).
"""

import argparse
import base64
import concurrent.futures
import http.client
import json
import os
import re
import secrets
import socket
import statistics
import struct
import sys
import time
import urllib.parse
import zlib

DEFAULT_BASE_URL = "http://127.0.0.1:9100"
DEFAULT_MODEL = "mistral-5-nano"

TOPICS = [
    "photosynthesis in temperate forests",
    "the invention of the printing press",
    "how ocean tides work",
    "why bridges use triangular trusses",
    "the water cycle in deserts",
    "how compasses find magnetic north",
    "the history of the bicycle",
    "why ice floats on water",
    "how seeds travel by wind",
    "the role of bees in orchards",
]

WEATHER_TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}]

WEATHER_PROMPT = [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}]

JSON_SCHEMA_RF = {
    "type": "json_schema",
    "json_schema": {
        "name": "answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
}

NORMAL_LOG_PREFIXES = ("[pipe]", "[mistral5-prefix]", "[spec]", "[spec-dbg]")
LOG_ERROR_RE = re.compile(
    r"(?i)(\berror\b|\bpanic(?:ked)?\b|\bdesync\w*|\babort(?:ed|ing)?\b|"
    r"\bfatal\b|\bexception\b|\bsegfault\b|\bdeadlock\w*|\btraceback\b|"
    r"\bfailed\b|\bwarn(?:ing)?\b)"
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def parse_int_list(text):
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val <= 0:
            raise argparse.ArgumentTypeError("concurrency values must be > 0")
        out.append(val)
    if not out:
        raise argparse.ArgumentTypeError("empty concurrency list")
    return out


def pct(values, q):
    """Nearest-rank percentile; returns None for empty input."""
    if not values:
        return None
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    idx = int((q / 100.0) * (len(vals) - 1) + 0.999999) - 1
    idx = max(0, min(len(vals) - 1, idx))
    return vals[idx]


def round_or_none(v, nd=4):
    return None if v is None else round(float(v), nd)


def _conn_parts(base_url):
    u = urllib.parse.urlsplit(base_url.rstrip("/"))
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    prefix = u.path.rstrip("/") if u.path else ""
    return u.scheme, host, port, prefix


def get_json(base_url, path, timeout=15.0):
    scheme, host, port, prefix = _conn_parts(base_url)
    t0 = time.monotonic()
    res = {"status": None, "json": None, "error": None, "elapsed": None, "text": ""}
    conn = None
    try:
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout)
        conn.request("GET", prefix + path, headers={"Accept": "application/json", "Connection": "close"})
        resp = conn.getresponse()
        raw = resp.read()
        res["status"] = resp.status
        res["text"] = raw.decode("utf-8", "replace")
        try:
            res["json"] = json.loads(res["text"])
        except Exception:
            pass
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            if conn:
                conn.close()
        except Exception:
            pass
    res["elapsed"] = time.monotonic() - t0
    return res


def chat_body(model, messages, stream=False, **kw):
    b = {"model": model, "messages": messages}
    b.update(kw)
    if stream:
        b["stream"] = True
        so = dict(b.get("stream_options") or {})
        so.setdefault("include_usage", True)
        b["stream_options"] = so
    return b


# ---------------------------------------------------------------------------
# HTTP request helper (supports streaming, early abort, non-streaming)
# ---------------------------------------------------------------------------
def chat_request(base_url, body, stream=False, timeout=120.0, t_origin=None,
                 abort_after_first_delta=False):
    scheme, host, port, prefix = _conn_parts(base_url)
    path = prefix + "/v1/chat/completions"
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Connection": "close",
    }
    t0 = time.monotonic()
    res = {
        "status": None,
        "headers": {},
        "json": None,
        "body": "",
        "events": [],
        "parse_errors": [],
        "saw_done": False,
        "done_count": 0,
        "data_after_done": 0,
        "t_first_byte": None,
        "t_first_token": None,
        "delta_events": 0,
        "error": None,
        "aborted": False,
        "t_start": t0,
        "t_end": None,
        "elapsed": None,
        "rel_start": None,
        "rel_end": None,
    }
    conn = None
    try:
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout)
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        res["status"] = resp.status
        res["headers"] = {k.lower(): v for k, v in resp.getheaders()}
        if stream and resp.status == 200:
            saw_done = False
            while True:
                line = resp.readline()
                if not line:
                    break
                now = time.monotonic()
                if res["t_first_byte"] is None:
                    res["t_first_byte"] = now
                s = line.decode("utf-8", "replace")
                if not s.startswith("data:"):
                    continue
                p = s[5:].strip()
                if p == "[DONE]":
                    saw_done = True
                    res["saw_done"] = True
                    res["done_count"] += 1
                    continue
                if saw_done:
                    res["data_after_done"] += 1
                try:
                    ev = json.loads(p)
                except Exception as e:
                    res["parse_errors"].append({"error": "json: %s" % e, "raw": p[:200]})
                    continue
                res["events"].append(ev)
                is_delta = False
                if isinstance(ev, dict):
                    if ev.get("error"):
                        res["parse_errors"].append({"error": "event error", "event": ev})
                    for ch in ev.get("choices") or []:
                        if not isinstance(ch, dict):
                            continue
                        d = ch.get("delta") or {}
                        if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                            is_delta = True
                if is_delta:
                    res["delta_events"] += 1
                    if res["t_first_token"] is None:
                        res["t_first_token"] = now
                    if abort_after_first_delta:
                        res["aborted"] = True
                        # Force connection teardown so the server sees EOF/RST.
                        try:
                            if conn and conn.sock:
                                conn.sock.shutdown(socket.SHUT_RDWR)
                        except Exception:
                            pass
                        try:
                            conn.close()
                        except Exception:
                            pass
                        break
        else:
            raw = resp.read()
            res["body"] = raw.decode("utf-8", "replace")
            if resp.status == 200:
                try:
                    res["json"] = json.loads(res["body"])
                except Exception as e:
                    res["parse_errors"].append({"error": "json body: %s" % e, "raw": res["body"][:200]})
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            if conn:
                conn.close()
        except Exception:
            pass
    t1 = time.monotonic()
    res["t_end"] = t1
    res["elapsed"] = t1 - t0
    if t_origin is not None:
        res["rel_start"] = t0 - t_origin
        res["rel_end"] = t1 - t_origin
    return res


# ---------------------------------------------------------------------------
# Output extraction / SSE integrity / signatures
# ---------------------------------------------------------------------------
def extract_output(res, stream):
    out = {
        "content": "",
        "reasoning_content": "",
        "tool_calls": [],
        "finish_reason": None,
        "finish_reasons": {},
        "usage": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "tokens_source": None,
        "choices_count": None,
        "raw_message": None,
    }
    if res.get("status") != 200:
        return out
    if not stream:
        j = res.get("json")
        if not isinstance(j, dict):
            return out
        chs = j.get("choices") or []
        out["choices_count"] = len(chs)
        if chs and isinstance(chs[0], dict):
            ch = chs[0]
            m = ch.get("message") or {}
            out["content"] = m.get("content") or ""
            out["reasoning_content"] = m.get("reasoning_content") or ""
            tcs = []
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tcs.append({
                    "id": tc.get("id"),
                    "type": tc.get("type"),
                    "name": fn.get("name"),
                    "arguments": fn.get("arguments"),
                })
            out["tool_calls"] = tcs
            out["finish_reason"] = ch.get("finish_reason")
            out["raw_message"] = m
        u = j.get("usage")
        if isinstance(u, dict):
            out["usage"] = u
            out["prompt_tokens"] = u.get("prompt_tokens")
            out["completion_tokens"] = u.get("completion_tokens")
            out["tokens_source"] = "usage"
        return out

    # Streaming reconstruction from SSE deltas.
    parts, rparts = [], []
    tc_map = {}
    finishes = {}
    usage = None
    for ev in res.get("events") or []:
        if not isinstance(ev, dict):
            continue
        if isinstance(ev.get("usage"), dict):
            usage = ev.get("usage")
        for ch in ev.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            idx = ch.get("index", 0)
            d = ch.get("delta") or {}
            if isinstance(d.get("content"), str):
                parts.append(d["content"])
            if isinstance(d.get("reasoning_content"), str):
                rparts.append(d["reasoning_content"])
            for tc in d.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                ti = tc.get("index", 0)
                rec = tc_map.setdefault(ti, {"id": None, "type": "function", "name": "", "arguments": ""})
                if tc.get("id"):
                    rec["id"] = tc.get("id")
                fn = tc.get("function") or {}
                if fn.get("name"):
                    rec["name"] += fn["name"]
                if isinstance(fn.get("arguments"), str):
                    rec["arguments"] += fn["arguments"]
                elif fn.get("arguments") is not None:
                    rec["arguments"] += json.dumps(fn["arguments"])
            if ch.get("finish_reason") is not None:
                finishes[idx] = ch["finish_reason"]
    out["content"] = "".join(parts)
    out["reasoning_content"] = "".join(rparts)
    out["tool_calls"] = [tc_map[k] for k in sorted(tc_map)]
    out["finish_reasons"] = finishes
    out["finish_reason"] = finishes.get(0) if 0 in finishes else (next(iter(finishes.values())) if finishes else None)
    if isinstance(usage, dict):
        out["usage"] = usage
        out["prompt_tokens"] = usage.get("prompt_tokens")
        out["completion_tokens"] = usage.get("completion_tokens")
        out["tokens_source"] = "usage"
    elif res.get("delta_events"):
        # Fallback only: SSE delta chunks are roughly token-sized.
        out["completion_tokens"] = res["delta_events"]
        out["tokens_source"] = "delta_chunk_estimate"
    return out


def sse_integrity(res, out):
    problems = []
    if res.get("error"):
        problems.append("transport error: %s" % res["error"])
    if res.get("status") != 200:
        problems.append("status=%s" % res.get("status"))
    if res.get("parse_errors"):
        problems.append("parse_errors=%d" % len(res["parse_errors"]))
    if not res.get("saw_done"):
        problems.append("missing [DONE]")
    if res.get("data_after_done"):
        problems.append("data_after_done=%d" % res["data_after_done"])
    if out.get("finish_reason") is None:
        problems.append("missing finish_reason")
    if res.get("t_first_token") is None:
        problems.append("no content/reasoning delta seen")
    return problems


def output_signature(out):
    """Canonical deterministic output identity (tool call ids excluded)."""
    tcs = []
    for tc in out.get("tool_calls") or []:
        tcs.append({"name": tc.get("name"), "arguments": tc.get("arguments")})
    return {
        "content": out.get("content") or "",
        "reasoning_content": out.get("reasoning_content") or "",
        "tool_calls": tcs,
        "finish_reason": out.get("finish_reason"),
        "prompt_tokens": out.get("prompt_tokens"),
        "completion_tokens": out.get("completion_tokens"),
    }


def sig_str(out):
    return json.dumps(output_signature(out), sort_keys=True, ensure_ascii=False)


def output_snippet(out, n=120):
    text = out.get("content") or out.get("reasoning_content") or ""
    if out.get("tool_calls"):
        text = json.dumps(output_signature(out)["tool_calls"], ensure_ascii=False)
    text = text.replace("\n", " ")
    return text if len(text) <= n else text[:n] + "..."


def request_summary(res, stream):
    out = extract_output(res, stream)
    d = {
        "status": res.get("status"),
        "error": res.get("error"),
        "latency_s": round_or_none(res.get("elapsed")),
        "ttft_s": round_or_none((res["t_first_token"] - res["t_start"]) if res.get("t_first_token") else None),
        "prompt_tokens": out.get("prompt_tokens"),
        "completion_tokens": out.get("completion_tokens"),
        "tokens_source": out.get("tokens_source"),
        "finish_reason": out.get("finish_reason"),
        "snippet": output_snippet(out),
        "sse_problems": sse_integrity(res, out) if stream else [],
    }
    if stream:
        d["saw_done"] = bool(res.get("saw_done"))
        d["delta_events"] = res.get("delta_events")
    return d


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def fresh_prompt(run_id, tag, idx, max_words=40):
    salt = "%s-%s-%d" % (run_id, tag, idx)
    topic = TOPICS[idx % len(TOPICS)]
    # Salt is intentionally near the very start so prefix-cache hits cannot
    # confound latency/throughput measurements.
    return "Ref %s: explain in about %d words why %s matters." % (salt, max_words, topic)


def build_long_filler(run_id, repeats=10):
    base = (
        "The observatory recorded weather readings every hour: wind speed rose, "
        "the barometer fell, and the crew secured the instruments before dusk. "
        "Each station sent a short report describing visibility, temperature, "
        "and the condition of the road along the ridge. "
    )
    return "Long reference %s. %s" % (run_id, base * repeats)


# ---------------------------------------------------------------------------
# Suite 1: throughput / latency scaling
# ---------------------------------------------------------------------------
def suite_throughput(ctx):
    concs = sorted(set(ctx.concurrency_list))
    n_requests = ctx.requests_per_level or max(concs)
    streams = ctx.stream
    suites_out = {
        "name": "throughput",
        "pass": True,
        "mode": "stream" if streams else "nonstream",
        "requests_per_level": n_requests,
        "max_tokens": ctx.max_tokens,
        "levels": [],
    }
    print("\n=== Suite 1: Throughput / latency scaling (mode=%s, N=%d prompts/level, max_tokens=%d) ==="
          % (suites_out["mode"], n_requests, ctx.max_tokens), flush=True)

    # Calibrate single-request serial service latency for the parallelism metric.
    # If concurrency level 1 is measured below we will use that mean; otherwise
    # take two fresh single-request measurements now.
    service_latency = None
    if 1 not in concs:
        cal_lats = []
        for j in range(2):
            cal_body = chat_body(
                ctx.model,
                [{"role": "user", "content": fresh_prompt(ctx.run_id, "tp-cal", j)}],
                stream=streams,
                max_tokens=ctx.max_tokens,
                temperature=0,
                seed=ctx.seed,
            )
            rr = chat_request(ctx.base_url, cal_body, streams, ctx.timeout)
            if rr.get("status") == 200 and rr.get("elapsed"):
                cal_lats.append(rr["elapsed"])
        if cal_lats:
            service_latency = statistics.mean(cal_lats)
            suites_out["serial_service_calibration_s"] = round_or_none(service_latency)
            print("  serial service calibration (2 fresh requests): %.3fs" % service_latency, flush=True)

    serial_wall = None
    for c in concs:
        bodies = []
        for i in range(n_requests):
            body = chat_body(
                ctx.model,
                [{"role": "user", "content": fresh_prompt(ctx.run_id, "tp-c%d" % c, i)}],
                stream=streams,
                max_tokens=ctx.max_tokens,
                temperature=0,
                seed=ctx.seed,
            )
            bodies.append(body)
        t_origin = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            futs = [
                ex.submit(chat_request, ctx.base_url, b, streams, ctx.timeout, t_origin)
                for b in bodies
            ]
            results = [f.result() for f in futs]
        wall = max((r["rel_end"] if r["rel_end"] is not None else r["elapsed"]) for r in results)

        reqs = []
        ok_count = 0
        latencies = []
        ttfts = []
        tokens = []
        for idx, r in enumerate(results):
            out = extract_output(r, streams)
            sse_problems = sse_integrity(r, out) if streams else []
            nonstream_problems = []
            if not streams:
                if r.get("error"):
                    nonstream_problems.append("transport error: %s" % r["error"])
                if r.get("status") != 200:
                    nonstream_problems.append("status=%s" % r.get("status"))
                if not isinstance(r.get("json"), dict):
                    nonstream_problems.append("body not JSON object")
                elif not (r["json"].get("choices") or []):
                    nonstream_problems.append("missing choices")
                if out.get("finish_reason") is None:
                    nonstream_problems.append("missing finish_reason")
            problems = sse_problems if streams else nonstream_problems
            ok = not problems
            if ok:
                ok_count += 1
            lat = r.get("elapsed")
            if lat is not None:
                latencies.append(lat)
            ttft = (r["t_first_token"] - r["t_start"]) if r.get("t_first_token") else None
            if ttft is not None:
                ttfts.append(ttft)
            ct = out.get("completion_tokens")
            if ct is None:
                ct = 0
            tokens.append(ct)
            reqs.append({
                "index": idx,
                "ok": ok,
                "problems": problems,
                "status": r.get("status"),
                "latency_s": round_or_none(lat),
                "ttft_s": round_or_none(ttft),
                "completion_tokens": out.get("completion_tokens"),
                "prompt_tokens": out.get("prompt_tokens"),
                "tokens_source": out.get("tokens_source"),
                "finish_reason": out.get("finish_reason"),
                "error": r.get("error"),
            })

        total_tok = sum(tokens)
        agg_tok_s = total_tok / wall if wall > 0 else None
        sum_lat = sum(latencies)
        mean_lat = statistics.mean(latencies) if latencies else None
        if c == 1 and mean_lat:
            service_latency = mean_lat
        # Serialized baseline wall for the same N requests = N * service latency.
        serialized_wall = (n_requests * service_latency) if service_latency else None
        eff_parallelism = (serialized_wall / wall) if (serialized_wall and wall > 0) else None
        speedup = eff_parallelism
        max_parallel = min(c, n_requests)
        efficiency = (eff_parallelism / max_parallel) if eff_parallelism is not None else None
        lat_inflation = (mean_lat / service_latency) if (mean_lat and service_latency) else None
        ideal_parallel_wall = (serialized_wall / max_parallel) if serialized_wall else None

        lvl = {
            "concurrency": c,
            "n_requests": n_requests,
            "ok_requests": ok_count,
            "all_ok": ok_count == n_requests,
            "wall_s": round_or_none(wall),
            "serialized_wall_estimate_s": round_or_none(serialized_wall),
            "ideal_parallel_wall_s": round_or_none(ideal_parallel_wall),
            "sum_latency_s": round_or_none(sum_lat),
            "mean_latency_s": round_or_none(mean_lat),
            "p50_latency_s": round_or_none(pct(latencies, 50)),
            "p95_latency_s": round_or_none(pct(latencies, 95)),
            "max_latency_s": round_or_none(max(latencies) if latencies else None),
            "ttft_mean_s": round_or_none(statistics.mean(ttfts) if ttfts else None),
            "ttft_p50_s": round_or_none(pct(ttfts, 50)),
            "ttft_p95_s": round_or_none(pct(ttfts, 95)),
            "ttft_max_s": round_or_none(max(ttfts) if ttfts else None),
            "total_completion_tokens": total_tok,
            "aggregate_completion_tok_s": round_or_none(agg_tok_s, 2),
            "speedup_vs_serial": round_or_none(speedup, 3),
            "effective_parallelism": round_or_none(eff_parallelism, 3),
            "parallel_efficiency": round_or_none(efficiency, 3),
            "latency_inflation_vs_serial": round_or_none(lat_inflation, 3),
            "serialized_like": bool(eff_parallelism is not None and eff_parallelism < 1.25),
            "per_request": reqs,
        }
        suites_out["levels"].append(lvl)
        if not lvl["all_ok"]:
            suites_out["pass"] = False
        print(
            "  c=%d: ok=%d/%d wall=%.3fs mean_lat=%.3fs p50=%.3fs max=%.3fs tok=%d agg=%.1f tok/s "
            "speedup=%.2fx eff_par=%.2f/%d lat_infl=%.2fx%s"
            % (
                c, ok_count, n_requests, wall,
                mean_lat if mean_lat is not None else float("nan"),
                pct(latencies, 50) or 0.0,
                max(latencies) if latencies else 0.0,
                total_tok,
                agg_tok_s if agg_tok_s is not None else 0.0,
                speedup if speedup is not None else float("nan"),
                eff_parallelism if eff_parallelism is not None else float("nan"),
                max_parallel,
                lat_inflation if lat_inflation is not None else float("nan"),
                (" ttft_mean=%.3fs ttft_p50=%.3fs ttft_max=%.3fs" % (
                    statistics.mean(ttfts) if ttfts else float("nan"),
                    pct(ttfts, 50) or 0.0,
                    max(ttfts) if ttfts else 0.0)) if streams else "",
            ),
            flush=True,
        )
        if streams and (not ttfts) and ok_count:
            print("    WARNING: no TTFT samples collected", flush=True)

    # Save decode-rate hint for cancellation estimate.
    try:
        c1 = next(l for l in suites_out["levels"] if l["concurrency"] == 1)
        if c1["mean_latency_s"] and c1["total_completion_tokens"]:
            ctx.decode_rate_hint = c1["total_completion_tokens"] / (
                c1["sum_latency_s"] if c1.get("sum_latency_s") else max(c1["wall_s"], 1e-6)
            )
    except Exception:
        pass
    print("  Note: eff_par~1.0 => global lock serializes/queues work (wall ~= serialized wall, "
          "latency inflated by queue wait); eff_par~c => true parallel scheduler/batching.",
          flush=True)
    return suites_out


# ---------------------------------------------------------------------------
# Suite 2: output parity
# ---------------------------------------------------------------------------
def suite_parity(ctx):
    prompts = [
        "Explain in two sentences why the sky is blue.",
        "List three prime numbers less than 20.",
        "Write a haiku about rain.",
        "What is 17 multiplied by 23?",
    ]
    max_tok = ctx.parity_max_tokens
    streams = ctx.stream
    conc = max(ctx.concurrency_list)

    def make_bodies(temp, seed, base_tag):
        return [
            chat_body(
                ctx.model,
                [{"role": "user", "content": p}],
                stream=streams,
                max_tokens=max_tok,
                temperature=temp,
                seed=seed + i,
            )
            for i, p in enumerate(prompts)
        ]

    suites_out = {
        "name": "parity",
        "mode": "stream" if streams else "nonstream",
        "concurrency": conc,
        "max_tokens": max_tok,
        "greedy": {},
        "temp1_seed": {},
        "pass": True,
    }
    print("\n=== Suite 2: Output parity (mode=%s, concurrency=%d, max_tokens=%d) ==="
          % (suites_out["mode"], conc, max_tok), flush=True)

    # Greedy parity: serial references vs concurrent.
    greedy_bodies = make_bodies(0, ctx.seed, "parity-greedy")
    serial_refs = []
    for b in greedy_bodies:
        r = chat_request(ctx.base_url, b, streams, ctx.timeout)
        out = extract_output(r, streams)
        serial_refs.append((r, out))
    t_origin = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        futs = [ex.submit(chat_request, ctx.base_url, b, streams, ctx.timeout, t_origin)
                for b in greedy_bodies]
        conc_results = [f.result() for f in futs]

    greedy_cases = []
    for i, (sr, sres) in enumerate(zip([x[0] for x in serial_refs], conc_results)):
        sout = extract_output(sr, streams)
        cout = extract_output(sres, streams)
        problems = []
        if sr.get("status") != 200:
            problems.append("serial status=%s" % sr.get("status"))
        if sres.get("status") != 200:
            problems.append("concurrent status=%s" % sres.get("status"))
        if streams:
            problems.extend("serial sse: " + p for p in sse_integrity(sr, sout))
            problems.extend("concurrent sse: " + p for p in sse_integrity(sres, cout))
        else:
            if not isinstance(sr.get("json"), dict):
                problems.append("serial body not JSON")
            if not isinstance(sres.get("json"), dict):
                problems.append("concurrent body not JSON")
        if sig_str(sout) != sig_str(cout):
            problems.append("output mismatch serial vs concurrent")
        if sout.get("prompt_tokens") != cout.get("prompt_tokens"):
            problems.append("prompt_tokens mismatch: %s vs %s" % (sout.get("prompt_tokens"), cout.get("prompt_tokens")))
        if sout.get("completion_tokens") != cout.get("completion_tokens"):
            problems.append("completion_tokens mismatch: %s vs %s" % (sout.get("completion_tokens"), cout.get("completion_tokens")))
        if sout.get("prompt_tokens") is None or sout.get("completion_tokens") is None:
            problems.append("missing prompt/completion token counts")
        ok = not problems
        if not ok:
            suites_out["pass"] = False
        case = {
            "index": i,
            "prompt": prompts[i],
            "ok": ok,
            "problems": problems,
            "serial_latency_s": round_or_none(sr.get("elapsed")),
            "concurrent_latency_s": round_or_none(sres.get("elapsed")),
            "prompt_tokens": sout.get("prompt_tokens"),
            "completion_tokens": sout.get("completion_tokens"),
            "concurrent_prompt_tokens": cout.get("prompt_tokens"),
            "concurrent_completion_tokens": cout.get("completion_tokens"),
            "serial_snippet": output_snippet(sout),
            "concurrent_snippet": output_snippet(cout),
        }
        greedy_cases.append(case)
        print("  greedy[%d]: %s prompt_tok=%s comp_tok=%s/lat=%.3fs snippet=%r"
              % (i, "PASS" if ok else "FAIL", sout.get("prompt_tokens"),
                 sout.get("completion_tokens"), sr.get("elapsed") or 0.0,
                 output_snippet(sout, 60)), flush=True)
        if problems:
            print("    problems: %s" % "; ".join(problems), flush=True)
    suites_out["greedy"] = {"pass": all(c["ok"] for c in greedy_cases), "cases": greedy_cases}

    # temp=1 seed determinism: serial reference vs 2 concurrent identical reqs.
    t1_body = chat_body(
        ctx.model,
        [{"role": "user", "content": "Write a short greeting."}],
        stream=streams,
        max_tokens=min(64, max_tok),
        temperature=1,
        seed=ctx.seed + 777,
    )
    t1_serial = chat_request(ctx.base_url, t1_body, streams, ctx.timeout)
    t1_ser_out = extract_output(t1_serial, streams)
    t_origin = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(chat_request, ctx.base_url, dict(t1_body), streams, ctx.timeout, t_origin)
                for _ in range(2)]
        t1_conc = [f.result() for f in futs]
    t1_cases = []
    for j, r in enumerate(t1_conc):
        out = extract_output(r, streams)
        problems = []
        if t1_serial.get("status") != 200:
            problems.append("serial status=%s" % t1_serial.get("status"))
        if r.get("status") != 200:
            problems.append("concurrent status=%s" % r.get("status"))
        if streams:
            problems.extend("serial sse: " + p for p in sse_integrity(t1_serial, t1_ser_out))
            problems.extend("concurrent sse: " + p for p in sse_integrity(r, out))
        if sig_str(t1_ser_out) != sig_str(out):
            problems.append("temp=1 seed output mismatch vs serial")
        if t1_ser_out.get("prompt_tokens") != out.get("prompt_tokens"):
            problems.append("prompt_tokens mismatch")
        if t1_ser_out.get("completion_tokens") != out.get("completion_tokens"):
            problems.append("completion_tokens mismatch")
        ok = not problems
        if not ok:
            suites_out["pass"] = False
        t1_cases.append({
            "index": j,
            "ok": ok,
            "problems": problems,
            "serial_latency_s": round_or_none(t1_serial.get("elapsed")),
            "concurrent_latency_s": round_or_none(r.get("elapsed")),
            "prompt_tokens": out.get("prompt_tokens"),
            "completion_tokens": out.get("completion_tokens"),
            "serial_snippet": output_snippet(t1_ser_out),
            "concurrent_snippet": output_snippet(out),
        })
        print("  temp1_seed[%d]: %s prompt_tok=%s comp_tok=%s snippet=%r"
              % (j, "PASS" if ok else "FAIL", out.get("prompt_tokens"),
                 out.get("completion_tokens"), output_snippet(out, 60)), flush=True)
        if problems:
            print("    problems: %s" % "; ".join(problems), flush=True)
    suites_out["temp1_seed"] = {"pass": all(c["ok"] for c in t1_cases), "cases": t1_cases}
    return suites_out


# ---------------------------------------------------------------------------
# Suite 3: mixed workloads
# ---------------------------------------------------------------------------
def suite_mixed(ctx):
    salt = ctx.run_id
    long_text = build_long_filler(salt, repeats=10)
    specs = [
        {
            "name": "short_nonstream",
            "stream": False,
            "body": chat_body(ctx.model, [{"role": "user", "content": "In one sentence, name a primary color."}],
                              stream=False, max_tokens=64, temperature=0, seed=ctx.seed + 1),
            "kind": "chat",
        },
        {
            "name": "short_stream",
            "stream": True,
            "body": chat_body(ctx.model, [{"role": "user", "content": "In one sentence, name a musical instrument."}],
                              stream=True, max_tokens=64, temperature=0, seed=ctx.seed + 2),
            "kind": "chat",
        },
        {
            "name": "long_prompt_nonstream",
            "stream": False,
            "body": chat_body(ctx.model, [{"role": "user", "content": long_text + " Summarize the reference text in one sentence."}],
                              stream=False, max_tokens=64, temperature=0, seed=ctx.seed + 3),
            "kind": "chat",
        },
        {
            "name": "tool_call_nonstream",
            "stream": False,
            "body": chat_body(ctx.model, WEATHER_PROMPT, stream=False, max_tokens=180, temperature=0,
                              seed=ctx.seed + 4, tools=WEATHER_TOOLS, tool_choice="auto"),
            "kind": "tool",
        },
        {
            "name": "json_schema_nonstream",
            "stream": False,
            "body": chat_body(ctx.model, [{"role": "user", "content": "Return the answer 42 as JSON."}],
                              stream=False, max_tokens=200, temperature=0, seed=ctx.seed + 5,
                              response_format=JSON_SCHEMA_RF),
            "kind": "json_schema",
        },
    ]
    suites_out = {
        "name": "mixed",
        "pass": True,
        "concurrency": len(specs),
        "requests": [],
    }
    print("\n=== Suite 3: Mixed workloads (concurrent=%d) ===" % len(specs), flush=True)

    # Serial references.
    serial_refs = []
    for spec in specs:
        r = chat_request(ctx.base_url, spec["body"], spec["stream"], ctx.timeout)
        out = extract_output(r, spec["stream"])
        serial_refs.append((r, out))

    # Concurrent run.
    t_origin = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(specs)) as ex:
        futs = [
            ex.submit(chat_request, ctx.base_url, spec["body"], spec["stream"], ctx.timeout, t_origin)
            for spec in specs
        ]
        conc_results = [f.result() for f in futs]

    for i, spec in enumerate(specs):
        sr, sout = serial_refs[i]
        sres = conc_results[i]
        cout = extract_output(sres, spec["stream"])
        problems = []

        if sr.get("status") != 200:
            problems.append("serial ref status=%s" % sr.get("status"))
        if sres.get("status") != 200:
            problems.append("concurrent status=%s error=%s" % (sres.get("status"), sres.get("error")))
        if spec["stream"]:
            problems.extend("sse: " + p for p in sse_integrity(sres, cout))
            problems.extend("serial sse: " + p for p in sse_integrity(sr, sout))
        else:
            if not isinstance(sres.get("json"), dict):
                problems.append("concurrent body not JSON")
            if not isinstance(sr.get("json"), dict):
                problems.append("serial body not JSON")
            if sres.get("json") and not (sres["json"].get("choices") or []):
                problems.append("concurrent missing choices")

        if sig_str(sout) != sig_str(cout):
            problems.append("cross-talk/output mismatch vs serial reference")
        if sout.get("prompt_tokens") is not None and cout.get("prompt_tokens") is not None:
            if sout["prompt_tokens"] != cout["prompt_tokens"]:
                problems.append("prompt_tokens mismatch serial=%s concurrent=%s"
                                % (sout["prompt_tokens"], cout["prompt_tokens"]))
        if sout.get("completion_tokens") is not None and cout.get("completion_tokens") is not None:
            if sout["completion_tokens"] != cout["completion_tokens"]:
                problems.append("completion_tokens mismatch serial=%s concurrent=%s"
                                % (sout["completion_tokens"], cout["completion_tokens"]))

        if spec["kind"] == "chat":
            if not (cout.get("content", "").strip() or cout.get("reasoning_content", "").strip()):
                problems.append("empty content/reasoning")
        elif spec["kind"] == "tool":
            tcs = cout.get("tool_calls") or []
            if not tcs:
                problems.append("no tool_calls returned")
            else:
                tc = tcs[0]
                if tc.get("type") != "function":
                    problems.append("tool_call type=%r" % tc.get("type"))
                if not tc.get("id"):
                    problems.append("tool_call missing id")
                if tc.get("name") != "get_weather":
                    problems.append("tool_call name=%r" % tc.get("name"))
                try:
                    args = json.loads(tc.get("arguments") or "")
                    if not isinstance(args, dict) or not args.get("city"):
                        problems.append("tool_call arguments missing city: %r" % (tc.get("arguments"),))
                except Exception as e:
                    problems.append("tool_call arguments not JSON: %s (%r)" % (e, tc.get("arguments")))
                if cout.get("finish_reason") != "tool_calls":
                    problems.append("tool finish_reason=%r" % cout.get("finish_reason"))
        elif spec["kind"] == "json_schema":
            try:
                parsed = json.loads((cout.get("content") or "").strip())
                if not isinstance(parsed, dict) or parsed.get("answer") != 42:
                    problems.append("json_schema content not {answer:42}: %r" % (cout.get("content"),))
            except Exception as e:
                problems.append("json_schema content not JSON: %s (%r)" % (e, cout.get("content")))

        ok = not problems
        if not ok:
            suites_out["pass"] = False
        entry = {
            "name": spec["name"],
            "kind": spec["kind"],
            "stream": spec["stream"],
            "ok": ok,
            "problems": problems,
            "status": sres.get("status"),
            "latency_s": round_or_none(sres.get("elapsed")),
            "ttft_s": round_or_none((sres["t_first_token"] - sres["t_start"]) if sres.get("t_first_token") else None),
            "prompt_tokens": cout.get("prompt_tokens"),
            "completion_tokens": cout.get("completion_tokens"),
            "finish_reason": cout.get("finish_reason"),
            "tool_calls": [{"id": tc.get("id"), "name": tc.get("name"), "arguments": tc.get("arguments")}
                           for tc in cout.get("tool_calls") or []],
            "serial_latency_s": round_or_none(sr.get("elapsed")),
            "serial_snippet": output_snippet(sout),
            "concurrent_snippet": output_snippet(cout),
        }
        suites_out["requests"].append(entry)
        print("  %-24s %s status=%s lat=%.3fs finish=%s prompt_tok=%s comp_tok=%s"
              % (spec["name"], "PASS" if ok else "FAIL", sres.get("status"),
                 sres.get("elapsed") or 0.0, cout.get("finish_reason"),
                 cout.get("prompt_tokens"), cout.get("completion_tokens")), flush=True)
        if problems:
            print("    problems: %s" % "; ".join(problems), flush=True)
    return suites_out


# ---------------------------------------------------------------------------
# Suite 4: vision concurrency
# ---------------------------------------------------------------------------
def make_red_blue_png(w=224, h=224):
    rows = []
    for _ in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend([235, 30, 30] if x < w // 2 else [30, 60, 235])
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag, data):
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def suite_vision(ctx):
    suites_out = {"name": "vision", "pass": True, "skipped": False, "requests": []}
    print("\n=== Suite 4: Vision concurrency (2 concurrent image requests) ===", flush=True)
    png = make_red_blue_png()
    data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    questions = [
        ("left", "What color is the left half of the image? Answer with one word."),
        ("right", "What color is the right half of the image? Answer with one word."),
    ]
    bodies = []
    for side, q in questions:
        bodies.append(chat_body(
            ctx.model,
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": q},
            ]}],
            stream=False,
            max_tokens=128,
            temperature=0,
            reasoning_effort="low",
        ))
    t_origin = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(chat_request, ctx.base_url, b, False, ctx.timeout, t_origin) for b in bodies]
        results = [f.result() for f in futs]

    unsupported = False
    unsupported_detail = []
    for (side, _q), r in zip(questions, results):
        if r.get("status") in (400, 404, 415, 422, 501):
            j = r.get("json") if isinstance(r.get("json"), dict) else None
            msg = ""
            if j and isinstance(j.get("error"), dict):
                msg = str(j["error"].get("message") or "")
            elif r.get("body"):
                msg = r["body"]
            low = msg.lower()
            if any(w in low for w in ("image", "vision", "multimodal", "unsupported", "not support")):
                unsupported = True
                unsupported_detail.append({"side": side, "status": r.get("status"), "message": msg[:200]})
                continue
        if r.get("status") != 200 or r.get("error") or not isinstance(r.get("json"), dict):
            # fall through to failure reporting below
            pass

    if unsupported and all(r.get("status") in (400, 404, 415, 422, 501) for r in results):
        suites_out["skipped"] = True
        suites_out["skip_reason"] = unsupported_detail
        print("  SKIPPED: server reported vision unsupported (%s)" % unsupported_detail, flush=True)
        return suites_out

    expected = {"left": "red", "right": "blue"}
    for (side, _q), r in zip(questions, results):
        out = extract_output(r, False)
        problems = []
        if r.get("status") != 200:
            problems.append("status=%s error=%s body=%s"
                            % (r.get("status"), r.get("error"), (r.get("body") or "")[:160]))
        else:
            if not isinstance(r.get("json"), dict) or not (r["json"].get("choices") or []):
                problems.append("missing choices")
            reply = (out.get("content") or "").strip() or (out.get("reasoning_content") or "").strip()
            if expected[side] not in reply.lower():
                problems.append("answer %r does not mention expected color %r" % (reply[:160], expected[side]))
        ok = not problems
        if not ok:
            suites_out["pass"] = False
        entry = {
            "side": side,
            "expected_color": expected[side],
            "ok": ok,
            "problems": problems,
            "status": r.get("status"),
            "latency_s": round_or_none(r.get("elapsed")),
            "prompt_tokens": out.get("prompt_tokens"),
            "completion_tokens": out.get("completion_tokens"),
            "snippet": output_snippet(out),
        }
        suites_out["requests"].append(entry)
        print("  vision[%s]: %s status=%s lat=%.3fs expected=%s snippet=%r"
              % (side, "PASS" if ok else "FAIL", r.get("status"), r.get("elapsed") or 0.0,
                 expected[side], output_snippet(out, 100)), flush=True)
        if problems:
            print("    problems: %s" % "; ".join(problems), flush=True)
    return suites_out


# ---------------------------------------------------------------------------
# Suite 5: cancellation / abort
# ---------------------------------------------------------------------------
def suite_cancel(ctx):
    repeats = ctx.abort_repeats
    max_tok = ctx.abort_max_tokens
    decode_rate = ctx.decode_rate_hint or ctx.decode_rate_fallback
    suites_out = {
        "name": "cancel",
        "pass": True,
        "repeats": repeats,
        "abort_max_tokens": max_tok,
        "decode_rate_estimate_tok_s": round_or_none(decode_rate, 2),
        "cases": [],
    }
    print("\n=== Suite 5: Cancellation / abort (%d repeats, abort_max_tokens=%d, decode_est=%.1f tok/s) ==="
          % (repeats, max_tok, decode_rate), flush=True)

    for i in range(repeats):
        salt = "%s-cancel-%d" % (ctx.run_id, i)
        long_body = chat_body(
            ctx.model,
            [{"role": "user", "content": "Ref %s: Write a very long, detailed essay about the history of computing." % salt}],
            stream=True,
            max_tokens=max_tok,
            temperature=0,
            seed=ctx.seed + 100 + i,
        )
        r = chat_request(ctx.base_url, long_body, stream=True, timeout=ctx.timeout,
                         abort_after_first_delta=True)
        t_abort = time.monotonic()
        abort_after_s = r.get("elapsed")
        deltas_seen = r.get("delta_events", 0)
        t_first = (r["t_first_token"] - r["t_start"]) if r.get("t_first_token") else None
        est_remaining = max(0.05, (max_tok - min(max_tok, deltas_seen)) / decode_rate)

        # Immediate probe after closing the aborted stream.
        probe_body = chat_body(
            ctx.model,
            [{"role": "user", "content": "Ref %s-probe-%d: Reply with the single word OK." % (ctx.run_id, i)}],
            stream=False,
            max_tokens=4,
            temperature=0,
            seed=ctx.seed + 200 + i,
        )
        probe = chat_request(ctx.base_url, probe_body, stream=False, timeout=ctx.timeout)
        probe_latency = probe.get("elapsed")
        probe_out = extract_output(probe, False)
        health = get_json(ctx.base_url, "/health", timeout=15.0)

        problems = []
        if r.get("status") != 200:
            problems.append("aborted stream status=%s error=%s" % (r.get("status"), r.get("error")))
        if not r.get("aborted") or deltas_seen < 1:
            problems.append("did not observe a delta before abort (aborted=%s deltas=%s)"
                            % (r.get("aborted"), deltas_seen))
        if probe.get("status") != 200 or probe.get("error"):
            problems.append("probe request failed status=%s error=%s" % (probe.get("status"), probe.get("error")))
        if probe.get("status") == 200 and not (probe_out.get("content") or probe_out.get("reasoning_content")):
            problems.append("probe response had no content/reasoning")
        if health.get("status") != 200 or not isinstance(health.get("json"), dict) or health["json"].get("status") != "ok":
            problems.append("health check failed status=%s error=%s" % (health.get("status"), health.get("error")))

        if probe_latency is not None:
            if probe_latency < max(0.35 * est_remaining, 0.75):
                classification = "server_stopped_aborted_generation_or_freed_quickly"
            elif probe_latency >= 0.6 * est_remaining:
                classification = "server_continued_generation_probe_queued"
            else:
                classification = "inconclusive"
        else:
            classification = "unknown"

        ok = not problems
        if not ok:
            suites_out["pass"] = False
        entry = {
            "index": i,
            "ok": ok,
            "problems": problems,
            "aborted_status": r.get("status"),
            "abort_after_s": round_or_none(abort_after_s),
            "time_to_first_delta_s": round_or_none(t_first),
            "deltas_seen_before_abort": deltas_seen,
            "estimated_remaining_generation_s": round_or_none(est_remaining, 3),
            "probe_status": probe.get("status"),
            "probe_latency_s": round_or_none(probe_latency),
            "probe_completion_tokens": probe_out.get("completion_tokens"),
            "health_status": health.get("status"),
            "health_elapsed_s": round_or_none(health.get("elapsed")),
            "behavior_classification": classification,
        }
        suites_out["cases"].append(entry)
        print("  repeat[%d]: %s abort_after=%.3fs deltas=%d est_remaining=%.2fs "
              "probe_status=%s probe_lat=%.3fs health=%s => %s"
              % (i, "PASS" if ok else "FAIL", abort_after_s or 0.0, deltas_seen,
                 est_remaining, probe.get("status"), probe_latency or 0.0,
                 health.get("status"), classification), flush=True)
        if problems:
            print("    problems: %s" % "; ".join(problems), flush=True)
    return suites_out


# ---------------------------------------------------------------------------
# Suite 6: admission / queue stress
# ---------------------------------------------------------------------------
def suite_stress(ctx):
    burst = ctx.burst
    max_tok = ctx.burst_max_tokens
    streams = ctx.stream
    bodies = []
    for i in range(burst):
        bodies.append(chat_body(
            ctx.model,
            [{"role": "user", "content": fresh_prompt(ctx.run_id, "burst", i, max_words=12)}],
            stream=streams,
            max_tokens=max_tok,
            temperature=0,
            seed=ctx.seed + 300 + i,
        ))
    suites_out = {
        "name": "stress",
        "mode": "stream" if streams else "nonstream",
        "burst": burst,
        "max_tokens": max_tok,
        "counts": {},
        "events": [],
        "pass": True,
    }
    print("\n=== Suite 6: Admission / queue stress (burst=%d, mode=%s, max_tokens=%d) ==="
          % (burst, suites_out["mode"], max_tok), flush=True)
    t_origin = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=burst) as ex:
        futs = [ex.submit(chat_request, ctx.base_url, b, streams, ctx.timeout, t_origin) for b in bodies]
        results = [f.result() for f in futs]
    wall = max((r["rel_end"] if r["rel_end"] is not None else r["elapsed"]) for r in results)
    health = get_json(ctx.base_url, "/health", timeout=15.0)

    counts = {"ok_200": 0, "clean_429": 0, "clean_timeout": 0, "server_5xx": 0, "bad_other": 0}
    status_counts = {}
    for i, r in enumerate(results):
        st = r.get("status")
        status_counts[str(st)] = status_counts.get(str(st), 0) + 1
        err = r.get("error") or ""
        is_timeout = ("timed out" in err.lower() or "timeout" in err.lower()
                      or "TimeoutError" in err)
        category = "bad_other"
        detail = []
        if st == 200 and not r.get("error"):
            if streams:
                out = extract_output(r, streams)
                probs = sse_integrity(r, out)
                if probs:
                    detail.extend(probs)
                else:
                    category = "ok_200"
            else:
                j = r.get("json")
                if isinstance(j, dict) and (j.get("choices") or []):
                    category = "ok_200"
                else:
                    detail.append("200 but invalid/missing choices JSON")
        elif st == 429:
            j = r.get("json")
            if isinstance(j, dict) and isinstance(j.get("error"), dict):
                category = "clean_429"
            else:
                detail.append("429 without JSON error body: %s" % (r.get("body") or "")[:120])
        elif st is not None and 500 <= int(st) <= 599:
            category = "server_5xx"
            detail.append("status=%s body=%s" % (st, (r.get("body") or "")[:160]))
        elif is_timeout and st is None:
            category = "clean_timeout"
        else:
            detail.append("status=%s error=%s body=%s" % (st, err, (r.get("body") or "")[:120]))
        counts[category] += 1
        ev = {
            "index": i,
            "category": category,
            "status": st,
            "latency_s": round_or_none(r.get("elapsed")),
            "error": r.get("error"),
            "detail": detail,
            "completion_tokens": extract_output(r, streams).get("completion_tokens") if st == 200 else None,
        }
        suites_out["events"].append(ev)
        if detail:
            print("    req[%d] %s status=%s: %s" % (i, category, st, "; ".join(detail)), flush=True)

    health_ok = (health.get("status") == 200 and isinstance(health.get("json"), dict)
                 and health["json"].get("status") == "ok")
    if not health_ok:
        suites_out["pass"] = False
    bad = counts["server_5xx"] + counts["bad_other"]
    total_handled = counts["ok_200"] + counts["clean_429"] + counts["clean_timeout"]
    if bad > 0 or total_handled != burst or (counts["ok_200"] + counts["clean_429"]) == 0:
        suites_out["pass"] = False
    suites_out["counts"] = counts
    suites_out["status_counts"] = status_counts
    suites_out["wall_s"] = round_or_none(wall)
    suites_out["max_latency_s"] = round_or_none(max((r.get("elapsed") or 0.0) for r in results))
    suites_out["health_ok"] = health_ok
    suites_out["health_status"] = health.get("status")
    suites_out["timeouts_present"] = counts["clean_timeout"] > 0
    print("  burst result: %s counts=%s status_counts=%s wall=%.3fs max_lat=%.3fs health=%s"
          % ("PASS" if suites_out["pass"] else "FAIL", counts, status_counts, wall,
             max((r.get("elapsed") or 0.0) for r in results), health.get("status")), flush=True)
    if counts["clean_timeout"]:
        print("  NOTE: %d request(s) hit clean client timeouts (no hang/5xx observed)"
              % counts["clean_timeout"], flush=True)
    return suites_out


# ---------------------------------------------------------------------------
# Suite 7: log cleanliness (optional local log slice)
# ---------------------------------------------------------------------------
def suite_log(ctx):
    suites_out = {"name": "log", "pass": True, "log_path": ctx.log_path, "matches": [], "scanned": False}
    if not ctx.log_path:
        suites_out["skipped"] = True
        suites_out["skip_reason"] = "no --log-path supplied"
        print("\n=== Suite 7: Log cleanliness: SKIPPED (no --log-path) ===", flush=True)
        return suites_out
    print("\n=== Suite 7: Log cleanliness (%s) ===" % ctx.log_path, flush=True)
    path = ctx.log_path
    if not os.path.exists(path):
        suites_out["pass"] = False
        suites_out["error"] = "log file does not exist: %s" % path
        print("  FAIL: %s" % suites_out["error"], flush=True)
        return suites_out
    try:
        size = os.path.getsize(path)
        start = ctx.log_start_offset if ctx.log_start_offset is not None else 0
        rotated = size < start
        read_start = 0 if rotated else start
        with open(path, "rb") as f:
            f.seek(read_start)
            chunk = f.read().decode("utf-8", "replace")
    except Exception as e:
        suites_out["pass"] = False
        suites_out["error"] = "log read error: %s" % e
        print("  FAIL: %s" % suites_out["error"], flush=True)
        return suites_out

    lines = chunk.splitlines()
    matches = []
    normal_lines = 0
    for offset, line in enumerate(lines):
        s = line.lstrip()
        if s.startswith(NORMAL_LOG_PREFIXES) or "PIPE_LOG" in line or "PREFIX_LOG" in line:
            normal_lines += 1
            continue
        if LOG_ERROR_RE.search(line):
            matches.append({"index": offset, "line": line[:400]})
    suites_out.update({
        "scanned": True,
        "new_bytes": len(chunk.encode("utf-8", "replace")),
        "new_lines": len(lines),
        "normal_lines_skipped": normal_lines,
        "offset_start": start,
        "offset_rotated_or_truncated": rotated,
        "matches": matches[:100],
        "match_count": len(matches),
        "tail": lines[-10:],
        "pass": len(matches) == 0,
    })
    if matches:
        print("  FAIL: %d error signature matches in %d new lines" % (len(matches), len(lines)), flush=True)
        for m in matches[:20]:
            print("    %s" % m["line"][:220], flush=True)
    else:
        print("  PASS: 0 error signatures in %d new lines (new_bytes=%d, normal_lines_skipped=%d)%s"
              % (len(lines), suites_out["new_bytes"], normal_lines,
                 " [log rotated/truncated; scanned from 0]" if rotated else ""), flush=True)
    if ctx.log_path_remote_hint:
        suites_out["remote_note"] = ctx.log_path_remote_hint
    return suites_out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
class Context(object):
    def __init__(self, args, run_id):
        self.base_url = args.base_url.rstrip("/")
        self.model = args.model
        self.concurrency_list = args.concurrency
        self.requests_per_level = args.requests_per_level
        self.max_tokens = args.max_tokens
        self.stream = args.stream
        self.timeout = args.timeout
        self.seed = args.seed
        self.run_id = run_id
        self.parity_max_tokens = args.parity_max_tokens
        self.burst = args.burst
        self.burst_max_tokens = args.burst_max_tokens
        self.abort_repeats = args.abort_repeats
        self.abort_max_tokens = args.abort_max_tokens
        self.decode_rate_fallback = args.decode_tok_s
        self.decode_rate_hint = None
        self.log_path = args.log_path
        self.log_start_offset = args.log_start_offset
        self.log_path_remote_hint = args.log_path_remote_hint


SUITE_ALIASES = {
    "all": None,
    "throughput": "throughput",
    "scaling": "throughput",
    "perf": "throughput",
    "parity": "parity",
    "determinism": "parity",
    "mixed": "mixed",
    "mixed_workloads": "mixed",
    "vision": "vision",
    "cancel": "cancel",
    "cancellation": "cancel",
    "abort": "cancel",
    "stress": "stress",
    "admission": "stress",
    "queue": "stress",
    "log": "log",
    "logs": "log",
    "none": "none",
}
DEFAULT_ALL_SUITES = ["throughput", "parity", "mixed", "cancel", "stress", "log"]


def resolve_suites(spec, include_vision):
    tokens = [t.strip().lower().replace("-", "_") for t in spec.split(",") if t.strip()]
    if not tokens:
        tokens = ["all"]
    chosen = []
    for t in tokens:
        if t not in SUITE_ALIASES:
            raise SystemExit("unknown suite/mode %r; valid: %s" % (t, ", ".join(sorted(SUITE_ALIASES))))
        mapped = SUITE_ALIASES[t]
        if t == "all":
            for s in DEFAULT_ALL_SUITES:
                if s not in chosen:
                    chosen.append(s)
            if include_vision and "vision" not in chosen:
                chosen.append("vision")
        elif mapped == "none":
            continue
        else:
            if mapped not in chosen:
                chosen.append(mapped)
    if include_vision and "vision" not in chosen:
        # Explicit suite list + --include-vision adds vision.
        chosen.append("vision")
    return chosen


def parse_args(argv):
    ap = argparse.ArgumentParser(
        description="Concurrency test/benchmark harness for the Mistral-5 Nano OpenAI-compatible server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=parse_int_list, default=parse_int_list("1,2,4,8"),
                    help="CSV list of concurrency levels (default 1,2,4,8)")
    ap.add_argument("--requests-per-level", type=int, default=None,
                    help="N fresh prompts per throughput level (default max(concurrency))")
    ap.add_argument("--max-tokens", type=int, default=64,
                    help="max_tokens per request for throughput suite (default 64)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--stream", action="store_true", default=False,
                   help="Use streaming SSE for throughput/parity/stress (default nonstream)")
    g.add_argument("--nonstream", dest="stream", action="store_false",
                   help="Use non-streaming requests (default)")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-request timeout seconds (default 120)")
    ap.add_argument("--suites", "--mode", dest="suites", default="all",
                    help="Comma-separated suites: throughput,parity,mixed,vision,cancel,stress,log (alias --mode; default all without vision)")
    ap.add_argument("--include-vision", action="store_true", default=False,
                    help="Include the vision concurrency suite (skipped cleanly if unsupported)")
    ap.add_argument("--parity-max-tokens", type=int, default=96)
    ap.add_argument("--burst", type=int, default=12, help="Burst size for stress suite (default 12)")
    ap.add_argument("--burst-max-tokens", type=int, default=8)
    ap.add_argument("--abort-repeats", type=int, default=3)
    ap.add_argument("--abort-max-tokens", type=int, default=256)
    ap.add_argument("--decode-tok-s", type=float, default=85.0,
                    help="Fallback decode rate estimate for cancellation classification if throughput not run")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--run-id", default=None,
                    help="Optional run id/salt prefix (default random 8 hex chars)")
    ap.add_argument("--log-path", default=None,
                    help="Local mirror of server log file to scan for error signatures; for a static "
                         "slice pass --log-start-offset 0")
    ap.add_argument("--log-start-offset", type=int, default=None,
                    help="Byte offset in --log-path to scan from (default: current file size at start, "
                         "i.e. scan only bytes appended during the run; use 0 for a pre-pulled slice)")
    ap.add_argument("--log-path-remote-hint", default=None,
                    help="Optional note documenting that the server log lives on another host")
    ap.add_argument("--json-out", default=None, help="Write full machine-readable JSON results to this path")
    args = ap.parse_args(argv)
    if args.log_start_offset is None:
        args.log_start_offset = None
        if args.log_path and os.path.exists(args.log_path):
            try:
                args.log_start_offset = os.path.getsize(args.log_path)
            except Exception:
                args.log_start_offset = None
    return args


def main(argv=None):
    args = parse_args(argv if argv is not None else sys.argv[1:])
    run_id = args.run_id or secrets.token_hex(4)
    ctx = Context(args, run_id)
    suites = resolve_suites(args.suites, args.include_vision)
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t_start = time.monotonic()

    print("Mistral-5 concurrency harness")
    print("  base_url=%s model=%s run_id=%s" % (ctx.base_url, ctx.model, run_id))
    print("  concurrency=%s max_tokens=%d mode=%s timeout=%.1fs suites=%s"
          % (ctx.concurrency_list, ctx.max_tokens, "stream" if ctx.stream else "nonstream",
             ctx.timeout, ",".join(suites) if suites else "none"))

    # Health precheck.
    pre = get_json(ctx.base_url, "/health", timeout=15.0)
    pre_ok = (pre.get("status") == 200 and isinstance(pre.get("json"), dict)
              and pre["json"].get("status") == "ok")
    print("  preflight /health: status=%s body=%s" % (pre.get("status"), pre.get("json")), flush=True)
    if not pre_ok:
        print("ERROR: server health precheck failed (%s). Aborting." % (pre.get("error") or pre.get("text")[:200]),
              flush=True)
        result = {
            "metadata": {
                "started_at": started_at,
                "base_url": ctx.base_url,
                "model": ctx.model,
                "run_id": run_id,
                "preflight_health": pre,
                "error": "health precheck failed",
            },
            "suites": {},
            "summary": {"pass": False, "failed_suites": ["preflight"]},
        }
        if args.json_out:
            with open(args.json_out, "w") as f:
                json.dump(result, f, indent=2, sort_keys=True)
        return 2

    suite_runners = {
        "throughput": suite_throughput,
        "parity": suite_parity,
        "mixed": suite_mixed,
        "vision": suite_vision,
        "cancel": suite_cancel,
        "stress": suite_stress,
        "log": suite_log,
    }
    suite_results = {}
    for name in suites:
        try:
            suite_results[name] = suite_runners[name](ctx)
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            suite_results[name] = {"name": name, "pass": False, "error": "%s: %s" % (type(e).__name__, e),
                                   "traceback": tb}
            print("\n=== Suite %s: ERROR %s ===" % (name, e), flush=True)
            print(tb, flush=True)

    # Capture log end offset after all load suites (log suite reads from ctx.log_start_offset).
    # (If log suite ran before another suite user asked for explicit ordering, log was scanned early;
    #  default ordering puts log last.)

    total_elapsed = time.monotonic() - t_start
    failed = [n for n, r in suite_results.items() if not r.get("pass", False)]
    overall_pass = len(failed) == 0
    print("\n=== SUMMARY ===")
    for name in suites:
        r = suite_results.get(name, {})
        status = "PASS" if r.get("pass") else "FAIL"
        extra = ""
        if r.get("skipped"):
            status = "SKIP"
            extra = " (%s)" % (r.get("skip_reason") or "skipped")
        print("  %-12s %s%s" % (name, status, extra))
    print("  overall: %s (elapsed=%.2fs)" % ("PASS" if overall_pass else "FAIL", total_elapsed))

    result = {
        "metadata": {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_s": round_or_none(total_elapsed, 3),
            "base_url": ctx.base_url,
            "model": ctx.model,
            "run_id": run_id,
            "hostname": socket.gethostname(),
            "config": {
                "concurrency": ctx.concurrency_list,
                "requests_per_level": ctx.requests_per_level or max(ctx.concurrency_list),
                "max_tokens": ctx.max_tokens,
                "mode": "stream" if ctx.stream else "nonstream",
                "timeout": ctx.timeout,
                "seed": ctx.seed,
                "suites": suites,
                "include_vision": args.include_vision,
                "burst": ctx.burst,
                "burst_max_tokens": ctx.burst_max_tokens,
                "abort_repeats": ctx.abort_repeats,
                "abort_max_tokens": ctx.abort_max_tokens,
                "log_path": ctx.log_path,
                "log_start_offset": ctx.log_start_offset,
                "notes": (
                    "Read-only load test; server not restarted. For throughput, serialized_wall_estimate_s "
                    "= N * single-request service latency; effective_parallelism = serialized_wall_estimate_s "
                    "/ wall (~1.0 serialized/queueing by a global lock, ~concurrency true parallelism). "
                    "latency_inflation_vs_serial = mean_latency / single-request service latency. "
                    "Token counts come from server usage fields (streaming uses stream_options.include_usage)."
                ),
            },
            "preflight_health": pre,
        },
        "suites": suite_results,
        "summary": {
            "pass": overall_pass,
            "failed_suites": failed,
            "suite_status": {n: ("skip" if suite_results.get(n, {}).get("skipped")
                                 else ("pass" if suite_results.get(n, {}).get("pass") else "fail"))
                             for n in suites},
        },
    }

    if args.json_out:
        try:
            with open(args.json_out, "w") as f:
                json.dump(result, f, indent=2, sort_keys=True)
            print("  JSON results written to %s" % args.json_out)
        except Exception as e:
            print("ERROR writing --json-out %s: %s" % (args.json_out, e), flush=True)
            return 3
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
