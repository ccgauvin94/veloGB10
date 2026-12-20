#!/usr/bin/env python3
"""Deterministic cross-configuration parity checker for the Mistral-5 Nano server.

Captures a fixed, deterministic suite of OpenAI-compatible chat requests from
one running server configuration (for example ``max_batch=1``) and compares
the canonical outputs exactly against another configuration (for example
``max_batch=8``).  It is read-only: it never restarts, reconfigures, or writes
to the server.  Only HTTP requests are sent.

Usage
-----
    # Capture a reference from the server at --base-url
    python3 scripts/mistral5_parity_check.py \
        --base-url http://127.0.0.1:9100 --suite full \
        --save /tmp/mistral5_ref.json

    # Compare another running configuration against the saved reference
    python3 scripts/mistral5_parity_check.py \
        --base-url http://127.0.0.1:9100 --suite full \
        --compare /tmp/mistral5_ref.json

    # Quick self-check (reference and comparison against the same server)
    python3 scripts/mistral5_parity_check.py --suite quick \
        --save /tmp/mistral5_quick.json
    python3 scripts/mistral5_parity_check.py --suite quick \
        --compare /tmp/mistral5_quick.json

    # Report the known default temp=1 stochastic-MTP difference as ignored
    # instead of failing (strict by default).
    python3 scripts/mistral5_parity_check.py \
        --compare /tmp/mistral5_ref.json --ignore-temp1-mtp-difference

Exit status is 0 only when every compared case matches exactly (or, with
``--ignore-temp1-mtp-difference``, only the known stochastic-MTP-sensitive
temp=1 case differs).  In ``--save`` mode exit status is 0 only when every
case was captured cleanly (HTTP 200, valid JSON/SSE, complete [DONE], usage
present, seeded repeat self-consistent).

Canonical comparison ignores volatile identifiers and timestamps (response
``id``, ``created``, tool-call ids) and compares: HTTP status, finish_reason,
content, reasoning_content, tool_calls (type/name/arguments), prompt and
completion token counts, requested logprob entries (token/logprob/
top_logprobs), and for streaming the SSE integrity result.

Note on temp=1: the single-sequence path (``max_batch=1``) normally uses
stochastic MTP sampling, while the slot engine uses plain sampling.  Seeded
``temperature=1`` requests can therefore differ across those two configs.
Set ``MISTRAL5_STOCHASTIC_MTP=0`` on a ``max_batch=1`` reference to force
plain sampling for exact temp>0 parity; otherwise the case
``temp1_seeded_twice`` is marked ``stochastic_mtp_sensitive`` and can be
excused with ``--ignore-temp1-mtp-difference`` (the script still reports the
difference and still checks seeded repeat determinism within a config).
"""

import argparse
import http.client
import json
import os
import sys
import time
import urllib.parse

DEFAULT_BASE_URL = "http://127.0.0.1:9100"
DEFAULT_MODEL = "mistral-5-nano"
DEFAULT_SEED = 1337
SCHEMA = "mistral5-parity-v1"
MAX_DIFF_ITEMS = 10

# ---------------------------------------------------------------------------
# Fixed deterministic prompts / request fixtures (independent of wall clock,
# run_id, or any random salt).
# ---------------------------------------------------------------------------
SHORT_MESSAGES = [{
    "role": "user",
    "content": "Reply with exactly: hello world",
}]

LONG_FILLER = (
    "The observatory recorded weather readings every hour: wind speed rose, "
    "the barometer fell, and the crew secured the instruments before dusk. "
    "Each station sent a short report describing visibility, temperature, "
    "and the condition of the road along the ridge. "
)
LONG_FILLER_REPEATS = 50  # ~2.4k prompt tokens on the Mistral tokenizer (>2k DSA)


def long_prompt(prefix="Long reference fixed."):
    return "%s %s Summarize the report in one sentence." % (
        prefix, LONG_FILLER * LONG_FILLER_REPEATS)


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

WEATHER_MESSAGES = [{
    "role": "user",
    "content": "What is the weather in Paris? Use the get_weather tool.",
}]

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

JSON_SCHEMA_MESSAGES = [{
    "role": "user",
    "content": "Fill the schema with the result of 5 + 7. Do not explain.",
}]

LOGPROBS_MESSAGES = [{
    "role": "user",
    "content": "Reply with exactly: alpha beta gamma delta.",
}]

N2_MESSAGES = [{
    "role": "user",
    "content": "Reply with exactly one word: sunrise.",
}]

TEMP1_PLAIN_MESSAGES = [{
    "role": "user",
    "content": "Write one short sentence about winter weather.",
}]

TEMP1_SEEDED_MESSAGES = [{
    "role": "user",
    "content": "Write one short sentence about summer weather.",
}]


# ---------------------------------------------------------------------------
# HTTP / SSE request helper
# ---------------------------------------------------------------------------
def parse_base_url(base_url):
    p = urllib.parse.urlparse(base_url)
    scheme = p.scheme or "http"
    host = p.hostname or "127.0.0.1"
    port = p.port or (443 if scheme == "https" else 80)
    prefix = (p.path or "").rstrip("/")
    return scheme, host, port, prefix


def request_chat(base_url, body, stream, timeout):
    """Send one /v1/chat/completions request and collect raw response data."""
    scheme, host, port, prefix = parse_base_url(base_url)
    path = prefix + "/v1/chat/completions"
    payload = json.dumps(body).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "Connection": "close",
    }
    res = {
        "status": None,
        "body": "",
        "json": None,
        "body_parse_error": None,
        "events": [],
        "parse_errors": [],
        "event_errors": [],
        "unexpected_lines": [],
        "saw_done": False,
        "done_count": 0,
        "data_after_done": 0,
        "delta_events": 0,
        "error": None,
    }
    conn = None
    try:
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        conn = cls(host, port, timeout=timeout)
        conn.request("POST", path, body=payload, headers=headers)
        resp = conn.getresponse()
        res["status"] = resp.status
        if stream and resp.status == 200:
            while True:
                line = resp.readline()
                if not line:
                    break
                s = line.decode("utf-8", "replace").rstrip("\r\n")
                if not s:
                    continue
                if s.startswith("data:"):
                    payload_s = s[5:].strip()
                    if payload_s == "[DONE]":
                        res["saw_done"] = True
                        res["done_count"] += 1
                        continue
                    if res["saw_done"]:
                        res["data_after_done"] += 1
                        continue
                    try:
                        ev = json.loads(payload_s)
                    except Exception as e:
                        res["parse_errors"].append({
                            "error": "json: %s" % e,
                            "raw": payload_s[:200],
                        })
                        continue
                    res["events"].append(ev)
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("error"):
                        res["event_errors"].append(ev.get("error"))
                    saw_delta = False
                    for ch in ev.get("choices") or []:
                        if not isinstance(ch, dict):
                            continue
                        d = ch.get("delta") or {}
                        if not isinstance(d, dict):
                            continue
                        if d.get("content") or d.get("reasoning_content"):
                            saw_delta = True
                        tcs = d.get("tool_calls")
                        if isinstance(tcs, list) and tcs:
                            saw_delta = True
                    if saw_delta:
                        res["delta_events"] += 1
                elif (s.startswith("event:") or s.startswith("id:")
                      or s.startswith("retry:") or s.startswith(":")):
                    continue
                else:
                    res["unexpected_lines"].append(s[:200])
        else:
            raw = resp.read()
            res["body"] = raw.decode("utf-8", "replace")
            if resp.status == 200 and not stream:
                try:
                    res["json"] = json.loads(res["body"])
                except Exception as e:
                    res["body_parse_error"] = "json body: %s" % e
    except Exception as e:
        res["error"] = "%s: %s" % (type(e).__name__, e)
    finally:
        try:
            if conn is not None:
                conn.close()
        except Exception:
            pass
    return res


# ---------------------------------------------------------------------------
# Canonical output extraction
# ---------------------------------------------------------------------------
def canonical_tool_calls(tool_calls):
    """Canonical tool calls; volatile ids are deliberately excluded."""
    out = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if not isinstance(fn, dict):
            fn = {}
        out.append({
            "type": tc.get("type"),
            "name": fn.get("name"),
            "arguments": fn.get("arguments"),
        })
    return out


def canonical_logprob_entry(entry):
    if not isinstance(entry, dict):
        return {"token": None, "logprob": None, "top_logprobs": []}
    tops = []
    for t in entry.get("top_logprobs") or []:
        if not isinstance(t, dict):
            continue
        tops.append({"token": t.get("token"), "logprob": t.get("logprob")})
    return {
        "token": entry.get("token"),
        "logprob": entry.get("logprob"),
        "top_logprobs": tops,
    }


def canonical_logprobs_nonstream(lp):
    if not isinstance(lp, dict):
        return None
    return [canonical_logprob_entry(e) for e in (lp.get("content") or [])]


def extract_nonstream(res):
    problems = []
    if res.get("error"):
        problems.append("transport error: %s" % res["error"])
    status = res.get("status")
    out = {
        "status": status,
        "stream": False,
        "choices": [],
        "prompt_tokens": None,
        "completion_tokens": None,
    }
    if status != 200:
        problems.append("status=%s" % status)
        snippet = (res.get("body") or "").strip()[:300]
        if snippet:
            out["error"] = snippet
        return out, problems
    if res.get("body_parse_error"):
        problems.append(res["body_parse_error"])
    j = res.get("json")
    if not isinstance(j, dict):
        problems.append("response body is not a JSON object")
        return out, problems
    if j.get("error"):
        problems.append("response error field: %s" % str(j.get("error"))[:200])
    usage = j.get("usage")
    if isinstance(usage, dict):
        out["prompt_tokens"] = usage.get("prompt_tokens")
        out["completion_tokens"] = usage.get("completion_tokens")
    else:
        problems.append("missing usage object")
    if out["prompt_tokens"] is None:
        problems.append("missing usage.prompt_tokens")
    if out["completion_tokens"] is None:
        problems.append("missing usage.completion_tokens")
    chs = j.get("choices")
    if not isinstance(chs, list) or not chs:
        problems.append("missing choices")
        return out, problems
    entries = []
    for pos, ch in enumerate(chs):
        if not isinstance(ch, dict):
            problems.append("choice[%d] is not an object" % pos)
            continue
        idx = ch.get("index", pos)
        msg = ch.get("message") or {}
        if not isinstance(msg, dict):
            msg = {}
        fr = ch.get("finish_reason")
        if fr is None:
            problems.append("choice[%s] missing finish_reason" % idx)
        entries.append({
            "index": idx,
            "finish_reason": fr,
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or "",
            "tool_calls": canonical_tool_calls(msg.get("tool_calls")),
            "logprobs": canonical_logprobs_nonstream(ch.get("logprobs")),
        })
    entries.sort(key=lambda c: c["index"])
    out["choices"] = entries
    return out, problems


def extract_stream(res):
    problems = []
    status = res.get("status")
    out = {
        "status": status,
        "stream": True,
        "choices": [],
        "prompt_tokens": None,
        "completion_tokens": None,
    }
    stream_problems = []
    if res.get("error"):
        stream_problems.append("transport error: %s" % res["error"])
    if status != 200:
        stream_problems.append("status=%s" % status)
        snippet = (res.get("body") or "").strip()[:300]
        if snippet:
            out["error"] = snippet
    if res.get("parse_errors"):
        stream_problems.append("parse_errors=%d" % len(res["parse_errors"]))
    if res.get("event_errors"):
        stream_problems.append("event_errors=%d" % len(res["event_errors"]))
    if res.get("unexpected_lines"):
        stream_problems.append("unexpected_sse_lines=%d" % len(res["unexpected_lines"]))
    if not res.get("saw_done"):
        stream_problems.append("missing [DONE]")
    elif res.get("done_count") != 1:
        stream_problems.append("done_count=%s" % res.get("done_count"))
    if res.get("data_after_done"):
        stream_problems.append("data_after_done=%d" % res["data_after_done"])
    if res.get("delta_events", 0) == 0:
        stream_problems.append("no content/reasoning/tool delta seen")

    acc = {}
    usage = None
    for ev in res.get("events") or []:
        if not isinstance(ev, dict):
            continue
        if isinstance(ev.get("usage"), dict):
            usage = ev["usage"]
        for ch in ev.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            idx = ch.get("index", 0)
            rec = acc.setdefault(idx, {
                "content": [],
                "reasoning": [],
                "tool_calls": {},
                "logprobs": [],
                "logprobs_seen": False,
                "finish_reason": None,
            })
            delta = ch.get("delta") or {}
            if isinstance(delta, dict):
                if isinstance(delta.get("content"), str):
                    rec["content"].append(delta["content"])
                if isinstance(delta.get("reasoning_content"), str):
                    rec["reasoning"].append(delta["reasoning_content"])
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    ti = tc.get("index", 0)
                    tcrec = rec["tool_calls"].setdefault(ti, {
                        "type": None,
                        "name": "",
                        "arguments": "",
                    })
                    if tc.get("type"):
                        tcrec["type"] = tc["type"]
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            tcrec["name"] += fn["name"]
                        if isinstance(fn.get("arguments"), str):
                            tcrec["arguments"] += fn["arguments"]
                        elif fn.get("arguments") is not None:
                            tcrec["arguments"] += json.dumps(fn["arguments"])
            lp = ch.get("logprobs")
            if isinstance(lp, dict):
                rec["logprobs_seen"] = True
                for e in lp.get("content") or []:
                    rec["logprobs"].append(canonical_logprob_entry(e))
            if ch.get("finish_reason") is not None:
                rec["finish_reason"] = ch.get("finish_reason")

    if isinstance(usage, dict):
        out["prompt_tokens"] = usage.get("prompt_tokens")
        out["completion_tokens"] = usage.get("completion_tokens")
    else:
        stream_problems.append("missing usage object")
    if out["prompt_tokens"] is None:
        stream_problems.append("missing usage.prompt_tokens")
    if out["completion_tokens"] is None:
        stream_problems.append("missing usage.completion_tokens")

    if not acc:
        stream_problems.append("no choices seen in SSE events")
    entries = []
    for idx in sorted(acc):
        rec = acc[idx]
        if rec["finish_reason"] is None:
            stream_problems.append("choice[%s] missing finish_reason" % idx)
        tcs = []
        for ti in sorted(rec["tool_calls"]):
            t = rec["tool_calls"][ti]
            tcs.append({
                "type": t["type"],
                "name": t["name"],
                "arguments": t["arguments"],
            })
        entries.append({
            "index": idx,
            "finish_reason": rec["finish_reason"],
            "content": "".join(rec["content"]),
            "reasoning_content": "".join(rec["reasoning"]),
            "tool_calls": tcs,
            "logprobs": rec["logprobs"] if rec["logprobs_seen"] else None,
        })
    out["choices"] = entries
    out["sse"] = {"ok": not stream_problems, "problems": stream_problems}
    problems.extend(stream_problems)
    return out, problems


# ---------------------------------------------------------------------------
# Structural diff / formatting
# ---------------------------------------------------------------------------
def _join_path(path, key):
    return "%s.%s" % (path, key) if path else str(key)


def diff_values(expected, actual, path="", out=None, max_items=MAX_DIFF_ITEMS):
    if out is None:
        out = []
    if len(out) >= max_items:
        return out
    if type(expected) is not type(actual):
        out.append((path or "<root>", expected, actual, "type"))
        return out
    if isinstance(expected, dict):
        ekeys = set(expected)
        akeys = set(actual)
        for k in sorted(ekeys - akeys):
            if len(out) >= max_items:
                break
            out.append((_join_path(path, k), expected[k], None, "missing_key"))
        for k in sorted(akeys - ekeys):
            if len(out) >= max_items:
                break
            out.append((_join_path(path, k), None, actual[k], "unexpected_key"))
        for k in sorted(ekeys & akeys):
            if len(out) >= max_items:
                break
            diff_values(expected[k], actual[k], _join_path(path, k), out, max_items)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            out.append((path or "<root>",
                        "length=%d" % len(expected),
                        "length=%d" % len(actual),
                        "length"))
        for i in range(min(len(expected), len(actual))):
            if len(out) >= max_items:
                break
            diff_values(expected[i], actual[i], "%s[%d]" % (path, i), out, max_items)
    else:
        if expected != actual:
            out.append((path or "<root>", expected, actual, "value"))
    return out


def _clip_repr(value, limit=100):
    r = repr(value)
    if len(r) <= limit:
        return r
    return r[:limit - 3] + "..."


def _context_repr(text, idx, before=20, after=60):
    if len(text) <= before + after:
        return repr(text)
    start = max(0, idx - before)
    end = min(len(text), idx + after)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return prefix + repr(text[start:end]) + suffix


def format_diffs(diffs, indent="    "):
    lines = []
    for path, exp, act, reason in diffs:
        if reason == "missing_key":
            lines.append("%s%s: missing in current (reference=%s)"
                         % (indent, path, _clip_repr(exp)))
        elif reason == "unexpected_key":
            lines.append("%s%s: not in reference (current=%s)"
                         % (indent, path, _clip_repr(act)))
        elif reason == "length":
            lines.append("%s%s: %s in reference, %s in current"
                         % (indent, path, exp, act))
        elif reason == "type":
            lines.append("%s%s: type mismatch ref=%s (%s) cur=%s (%s)"
                         % (indent, path, type(exp).__name__, _clip_repr(exp),
                            type(act).__name__, _clip_repr(act)))
        elif isinstance(exp, str) and isinstance(act, str):
            idx = 0
            for i, (a, b) in enumerate(zip(exp, act)):
                if a != b:
                    idx = i
                    break
            else:
                idx = min(len(exp), len(act))
            lines.append(
                "%s%s: ref=%s cur=%s (len ref=%d cur=%d, first diff at char %d)"
                % (indent, path, _context_repr(exp, idx), _context_repr(act, idx),
                   len(exp), len(act), idx))
        else:
            lines.append("%s%s: ref=%s cur=%s"
                         % (indent, path, _clip_repr(exp), _clip_repr(act)))
    return lines


# ---------------------------------------------------------------------------
# Fixed case suite
# ---------------------------------------------------------------------------
def build_cases(model, seed, suite):
    """Build the deterministic request cases for the selected suite."""
    def body(messages, max_tokens, seed_val=None, stream=False, **kw):
        b = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if seed_val is not None:
            b["seed"] = seed_val
        b.update(kw)
        if stream:
            b["stream"] = True
            so = dict(b.get("stream_options") or {})
            so.setdefault("include_usage", True)
            b["stream_options"] = so
        return b

    short_body = body(SHORT_MESSAGES, 64, seed)
    long_body = body([{"role": "user", "content": long_prompt()}], 40, seed + 1)
    long_repeat_body = body(
        [{"role": "user", "content": long_prompt("Long repeat reference fixed.")}],
        32, seed + 2)
    long_stream_body = body(
        [{"role": "user", "content": long_prompt("Long stream reference fixed.")}],
        32, seed + 8, stream=True)
    tools_body = body(WEATHER_MESSAGES, 120, seed + 3,
                      tools=WEATHER_TOOLS, tool_choice="auto")
    tools_stream_body = body(WEATHER_MESSAGES, 120, seed + 3, stream=True,
                             tools=WEATHER_TOOLS, tool_choice="auto")
    json_body = body(JSON_SCHEMA_MESSAGES, 80, seed + 4,
                     response_format=JSON_SCHEMA_RF)
    logprobs_body = body(LOGPROBS_MESSAGES, 80, seed + 5,
                         logprobs=True, top_logprobs=2)
    logprobs_stream_body = body(LOGPROBS_MESSAGES, 80, seed + 5, stream=True,
                                logprobs=True, top_logprobs=2)
    n2_body = body(N2_MESSAGES, 64, seed + 6, n=2)
    temp1_plain_body = body(TEMP1_PLAIN_MESSAGES, 32, seed + 11,
                            temperature=1.0, top_k=40)
    temp1_seeded_body = body(TEMP1_SEEDED_MESSAGES, 32, seed + 17,
                             temperature=1.0)

    cases = [
        {
            "name": "short_greedy_nonstream",
            "kind": "short_greedy",
            "description": "short greedy prompt, non-streaming",
            "stream": False,
            "body": short_body,
        },
        {
            "name": "short_greedy_stream",
            "kind": "short_greedy",
            "description": "short greedy prompt, streaming SSE",
            "stream": True,
            "body": dict(short_body, stream=True,
                         stream_options={"include_usage": True}),
        },
        {
            "name": "long_prompt_nonstream",
            "kind": "long_sparse_dsa",
            "description": "long >2k-token prompt (sparse DSA), non-streaming",
            "stream": False,
            "body": long_body,
        },
        {
            "name": "long_prefix_repeat",
            "kind": "long_prefix_cache",
            "description": "same long prompt twice (cold then prefix-cache hit on single path)",
            "stream": False,
            "body": long_repeat_body,
            "repeat": 2,
            "self_equal": True,
        },
        {
            "name": "tools_auto_nonstream",
            "kind": "tools_auto",
            "description": "tools=auto, non-streaming",
            "stream": False,
            "body": tools_body,
        },
        {
            "name": "json_schema_nonstream",
            "kind": "json_schema",
            "description": "json_schema response_format, non-streaming",
            "stream": False,
            "body": json_body,
        },
        {
            "name": "logprobs_greedy",
            "kind": "logprobs",
            "description": "greedy content logprobs + top_logprobs, non-streaming",
            "stream": False,
            "body": logprobs_body,
        },
        {
            "name": "n2_greedy_nonstream",
            "kind": "n2",
            "description": "n=2 greedy, non-streaming",
            "stream": False,
            "body": n2_body,
        },
        {
            "name": "temp1_plain_topk",
            "kind": "temp1_plain",
            "description": "seeded temperature=1 with top_k (plain sampling on both paths)",
            "stream": False,
            "body": temp1_plain_body,
        },
        {
            "name": "temp1_seeded_twice",
            "kind": "temp1_seeded",
            "description": "seeded temperature=1 default repeated twice (determinism; stochastic-MTP-sensitive on single path)",
            "stream": False,
            "body": temp1_seeded_body,
            "repeat": 2,
            "self_equal": True,
            "stochastic_mtp_sensitive": True,
        },
    ]
    if suite == "full":
        cases.extend([
            {
                "name": "long_prompt_stream",
                "kind": "long_sparse_dsa",
                "description": "long >2k-token prompt (sparse DSA), streaming SSE",
                "stream": True,
                "body": long_stream_body,
            },
            {
                "name": "tools_auto_stream",
                "kind": "tools_auto",
                "description": "tools=auto, streaming SSE",
                "stream": True,
                "body": tools_stream_body,
            },
            {
                "name": "logprobs_greedy_stream",
                "kind": "logprobs",
                "description": "greedy content logprobs + top_logprobs, streaming SSE",
                "stream": True,
                "body": logprobs_stream_body,
            },
        ])
    return cases


def run_case(base_url, case, timeout):
    """Run one case (possibly repeated) and return canonical capture + problems."""
    repeat = int(case.get("repeat", 1))
    runs = []
    problems = []
    for i in range(repeat):
        res = request_chat(base_url, case["body"], case["stream"], timeout)
        if case["stream"]:
            canonical, probs = extract_stream(res)
        else:
            canonical, probs = extract_nonstream(res)
        runs.append(canonical)
        for p in probs:
            problems.append(p if repeat == 1 else "run %d: %s" % (i, p))
    if case.get("self_equal") and len(runs) > 1:
        for i in range(1, len(runs)):
            diffs = diff_values(runs[0], runs[i], max_items=3)
            if diffs:
                problems.append("run %d differs from run 0 (self-equality)" % i)
                problems.extend("  " + line.strip() for line in format_diffs(diffs))
    capture = {
        "name": case["name"],
        "kind": case.get("kind"),
        "description": case.get("description"),
        "stream": case["stream"],
        "stochastic_mtp_sensitive": bool(case.get("stochastic_mtp_sensitive")),
        "runs": runs,
    }
    return capture, problems


def capture_summary(capture, problems):
    if problems:
        return "FAIL"
    run0 = capture["runs"][0] if capture["runs"] else {}
    chs = run0.get("choices") or []
    finish = ",".join(str(c.get("finish_reason")) for c in chs) or "-"
    return "OK   (%s) prompt=%s completion=%s finish=%s%s" % (
        "stream" if capture["stream"] else "nonstream",
        run0.get("prompt_tokens"), run0.get("completion_tokens"), finish,
        ", runs=%d" % len(capture["runs"]) if len(capture["runs"]) > 1 else "")


# ---------------------------------------------------------------------------
# Save / compare modes
# ---------------------------------------------------------------------------
def run_cases(base_url, cases, timeout):
    captures = []
    all_problems = {}
    for case in cases:
        capture, problems = run_case(base_url, case, timeout)
        captures.append(capture)
        all_problems[capture["name"]] = problems
    return captures, all_problems


def do_save(args, cases):
    print("Capturing %d case(s) from %s (model=%s, suite=%s)"
          % (len(cases), args.base_url, args.model, args.suite))
    t0 = time.monotonic()
    captures, all_problems = run_cases(args.base_url, cases, args.timeout)
    failed = 0
    for capture in captures:
        probs = all_problems.get(capture["name"], [])
        print("  %-8s %-26s %s" % (
            "FAIL" if probs else "OK", capture["name"],
            capture_summary(capture, probs)))
        for p in probs:
            print("           %s" % p)
        if probs:
            failed += 1
    elapsed = time.monotonic() - t0
    if failed:
        print("Capture FAILED: %d case(s) invalid in %.1fs; reference not written."
              % (failed, elapsed))
        return 1
    doc = {
        "schema": SCHEMA,
        "model": args.model,
        "seed": args.seed,
        "suite": args.suite,
        "metadata": {
            "saved_at_unix": int(time.time()),
            "base_url": args.base_url,
        },
        "cases": captures,
    }
    out_path = args.save
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    tmp_path = out_path + ".tmp.%d" % os.getpid()
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass
        raise
    print("Saved reference: %s (%d case(s), %d run(s), %.1fs)"
          % (out_path, len(captures),
             sum(len(c["runs"]) for c in captures), elapsed))
    return 0


def load_reference(path):
    with open(path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    if not isinstance(doc, dict):
        raise ValueError("reference file is not a JSON object")
    if doc.get("schema") != SCHEMA:
        raise ValueError("unexpected reference schema %r (expected %r)"
                         % (doc.get("schema"), SCHEMA))
    cases = doc.get("cases")
    if not isinstance(cases, list):
        raise ValueError("reference has no cases list")
    for c in cases:
        if not isinstance(c, dict) or not c.get("name") or not isinstance(c.get("runs"), list):
            raise ValueError("malformed reference case entry")
    return doc


def do_compare(args, cases):
    try:
        ref = load_reference(args.compare)
    except Exception as e:
        print("ERROR: cannot load reference %s: %s" % (args.compare, e))
        return 2

    if ref.get("model") and ref.get("model") != args.model:
        print("WARNING: reference model=%r, current model=%r"
              % (ref.get("model"), args.model))
    if ref.get("seed") is not None and ref.get("seed") != args.seed:
        print("WARNING: reference seed=%r, current seed=%r"
              % (ref.get("seed"), args.seed))
    if ref.get("suite") and ref.get("suite") != args.suite:
        print("NOTE: reference suite=%r, current suite=%r"
              % (ref.get("suite"), args.suite))

    print("Comparing %d case(s) from %s against %s (model=%s, suite=%s)"
          % (len(cases), args.base_url, args.compare, args.model, args.suite))
    t0 = time.monotonic()
    captures, all_problems = run_cases(args.base_url, cases, args.timeout)
    cur_by_name = {c["name"]: c for c in captures}
    ref_by_name = {c["name"]: c for c in ref["cases"]}

    pass_count = 0
    diff_count = 0
    ignored_count = 0
    extra_count = 0

    for ref_case in ref["cases"]:
        name = ref_case["name"]
        cur = cur_by_name.get(name)
        if cur is None:
            print("  DIFF     %-26s case missing from current capture" % name)
            diff_count += 1
            continue
        probs = all_problems.get(name, [])
        diffs = diff_values(ref_case.get("runs"), cur.get("runs"),
                            max_items=MAX_DIFF_ITEMS)
        sensitive = bool(ref_case.get("stochastic_mtp_sensitive")
                         or cur.get("stochastic_mtp_sensitive"))
        if not diffs and not probs:
            print("  PASS     %s" % name)
            pass_count += 1
            continue
        if diffs and not probs and sensitive and args.ignore_temp1_mtp_difference:
            print("  IGNORED  %-26s known stochastic-MTP temp=1 sampling difference"
                  % name)
            for line in format_diffs(diffs[:3], indent="           "):
                print(line)
            if len(diffs) > 3:
                print("           ... (%d more difference(s) not shown)" % (len(diffs) - 3))
            ignored_count += 1
            continue
        print("  DIFF     %s" % name)
        for p in probs:
            print("           capture problem: %s" % p)
        for line in format_diffs(diffs, indent="           "):
            print(line)
        if len(diffs) >= MAX_DIFF_ITEMS:
            print("           ... (diff list capped at %d entries)" % MAX_DIFF_ITEMS)
        diff_count += 1

    for cur in captures:
        if cur["name"] not in ref_by_name:
            print("  INFO     %-26s not present in reference (not compared)"
                  % cur["name"])
            extra_count += 1

    elapsed = time.monotonic() - t0
    print("Summary: %d PASS, %d DIFF, %d IGNORED, %d extra (%d reference case(s)) in %.1fs"
          % (pass_count, diff_count, ignored_count, extra_count,
             len(ref["cases"]), elapsed))
    if diff_count:
        print("RESULT: DIFF")
        return 1
    print("RESULT: PASS")
    return 0


def parse_args(argv):
    p = argparse.ArgumentParser(
        description="Deterministic cross-config parity checker for Mistral-5 Nano OpenAI server")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help="server base URL (default %(default)s)")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="model name (default %(default)s)")
    p.add_argument("--timeout", type=float, default=120.0,
                   help="per-request timeout seconds (default %(default)s)")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", metavar="FILE",
                      help="capture fixed suite against --base-url and write canonical JSON")
    mode.add_argument("--compare", metavar="FILE",
                      help="capture fixed suite and compare exactly to saved reference JSON")
    p.add_argument("--suite", choices=("quick", "full"), default="full",
                   help="case suite to run (default %(default)s)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="base seed for deterministic seeded cases (default %(default)s)")
    p.add_argument("--ignore-temp1-mtp-difference", action="store_true",
                   help="report temp=1 default seeded stochastic-MTP difference as "
                        "IGNORED instead of failing (still checks repeat determinism)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cases = build_cases(args.model, args.seed, args.suite)
    if args.save:
        return do_save(args, cases)
    return do_compare(args, cases)


if __name__ == "__main__":
    sys.exit(main())
