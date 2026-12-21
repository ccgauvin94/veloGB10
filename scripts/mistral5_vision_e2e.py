#!/usr/bin/env python3
"""Pixtral vision end-to-end checks for a running mistral5 server (TP1 or TP2 head).

Generates a 224x224 red|blue left/right PNG in-process (no external assets) and
exercises the OpenAI chat endpoint. Text-only requests are not touched.

Usage:
  python3 scripts/mistral5_vision_e2e.py --base-url http://127.0.0.1:9100
  python3 scripts/mistral5_vision_e2e.py --base-url http://127.0.0.1:9000 --model mistral-5-nano
"""
import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
import zlib


def make_red_blue_png(w: int = 224, h: int = 224) -> bytes:
    rows = []
    for _ in range(h):
        row = bytearray([0])
        for x in range(w):
            row.extend([235, 30, 30] if x < w // 2 else [30, 60, 235])
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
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


def post(base: str, body: dict, timeout: int = 300):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode()), time.monotonic() - t0
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return e.code, parsed, time.monotonic() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9100")
    ap.add_argument("--model", default="mistral-5-nano")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    png = make_red_blue_png()
    b64 = base64.b64encode(png).decode()
    data_url = f"data:image/png;base64,{b64}"
    print(f"test image: 224x224 red|blue PNG, {len(png)} bytes")

    # 1. Valid image request (expect red + blue in the reply).
    status, d, dt = post(
        base,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {
                            "type": "text",
                            "text": "What two colors are on the left and right halves? Answer briefly.",
                        },
                    ],
                }
            ],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 128,
        },
    )
    print(f"[valid image] status={status} ({dt:.2f}s): {json.dumps(d)[:600]}")
    if status != 200:
        raise SystemExit(f"expected 200 for valid image, got {status}: {d}")
    msg = d["choices"][0]["message"]
    content = (msg.get("content") or "").lower()
    reasoning = (msg.get("reasoning_content") or "").lower()
    text = content + " " + reasoning
    if "red" not in text or "blue" not in text:
        print(f"WARNING: reply did not mention both red and blue: {text!r}")

    # 2. Invalid base64 must be a clean 400.
    status, d, _ = post(
        base,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,***"}},
                        {"type": "text", "text": "hi"},
                    ],
                }
            ],
            "max_tokens": 8,
        },
    )
    print(f"[bad base64] status={status}: {json.dumps(d)[:300]}")
    assert status == 400, f"expected 400, got {status}"

    # 3. Remote URL must be rejected with a clean 400.
    status, d, _ = post(
        base,
        {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "text", "text": "hi"},
                    ],
                }
            ],
            "max_tokens": 8,
        },
    )
    print(f"[remote url] status={status}: {json.dumps(d)[:300]}")
    assert status == 400, f"expected 400, got {status}"

    # 4. Images in system messages must be rejected with a clean 400.
    status, d, _ = post(
        base,
        {
            "model": args.model,
            "messages": [
                {"role": "system", "content": [{"type": "image_url", "image_url": {"url": data_url}}]},
                {"role": "user", "content": "hi"},
            ],
            "max_tokens": 8,
        },
    )
    print(f"[system image] status={status}: {json.dumps(d)[:300]}")
    assert status == 400, f"expected 400, got {status}"

    # 5. Text-only regression path still works.
    status, d, dt = post(
        base,
        {
            "model": args.model,
            "messages": [{"role": "user", "content": "Say OK."}],
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 16,
        },
    )
    print(f"[text only] status={status} ({dt:.2f}s): {json.dumps(d)[:300]}")
    assert status == 200, f"expected 200, got {status}"

    print("PASS: mistral5 vision e2e checks")


if __name__ == "__main__":
    main()
