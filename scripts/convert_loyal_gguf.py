#!/usr/bin/env python3
"""Convert LoyalAI/loyal-6gb GGUF into sharded Safetensors for rust_infer (`q2-ternary-h1024`).

Key transformations applied with zero heuristic approximation:
  1. Unpack TQ1_0 (54 B / 256 weights) -> 2-bit unsigned ternary codes (`0=-1, 1=0, 2=+1`)
     packed 4 per byte LSB-first (`.weight_q2c` uint8 `[M, K/4]`) + `bfloat16` block scales
     (`.weight_q2s` bf16 `[M, K/256]`).
  2. Fold `prism.hadamard` (`explicit-post`) sign vectors D in {-1, +1}^K directly into the
     ternary codes (`trit' = trit * D[k]`), preserving exact 0-ULP semantics so runtime only
     computes `H1024(x)`.
  3. Un-permute GDN value heads (`[ratio=3, nk=16, ...]` -> `[nk=16, ratio=3, ...]`) along the
     output dimension on the 7 permuted GDN params while keeping `linear_attn.out_proj` in
     its native grouped `[16, 3, 128]` column order.
  4. Convert GGUF `ssm_a = -exp(A_log)` -> `A_log = log(-ssm_a)` and zero-centered RMSNorm
     weights (`w - 1.0`) to match `rust_infer` kernel conventions (`rmsnorm_gated` kept direct).
  5. Dequantize `Q3_K` output head and `Q2_K` token embeddings to `bfloat16`, and generate
     `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`, and
     `chat_template.jinja` from the GGUF header metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Any

import gguf.quants as gq
import numpy as np
import torch
from safetensors.torch import save_file


POW3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)

# GPT-2 byte-level BPE pre-tokenizer regex matching Qwen3.5 / Qwen3.8 tokenizers.
QWEN_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| "
    r"?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _read_val(f, t: int) -> Any:
    if t == 0:
        return struct.unpack("<B", f.read(1))[0]
    if t == 1:
        return struct.unpack("<b", f.read(1))[0]
    if t == 2:
        return struct.unpack("<H", f.read(2))[0]
    if t == 3:
        return struct.unpack("<h", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if t == 8:
        return _read_str(f)
    if t == 9:
        et, ln = struct.unpack("<IQ", f.read(12))
        return [_read_val(f, et) for _ in range(ln)]
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF value type: {t}")


def parse_gguf_header(path: Path) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], int]:
    with path.open("rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or ver < 2:
            raise ValueError(f"Unexpected GGUF header: {magic!r} v{ver}")
        kv: dict[str, Any] = {}
        for _ in range(nkv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kv[k] = _read_val(f, vt)
        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(nt):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, tt, off)
        data_offset = ((f.tell() + 31) // 32) * 32
    return kv, tensors, data_offset


def unpack_tq1_0(raw: np.ndarray, m: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack TQ1_0 blocks -> (trits int8 [M, K] in {-1, 0, 1}, scales float16 [M, K//256])."""
    if k % 256 != 0:
        raise ValueError(f"K={k} must be a multiple of 256 for TQ1_0")
    nb_k = k // 256
    blocks = raw.reshape(m * nb_k, 54)
    qs = blocks[:, :48]
    qh = blocks[:, 48:52]
    d_f16 = blocks[:, 52:54].view(np.float16).reshape(m, nb_k).copy()
    if np.any(~np.isfinite(d_f16)):
        raise ValueError("Non-finite TQ1_0 block scale detected")

    # Vectorized modulo-3 base decoding matching ggml dequantize_row_tq1_0.
    p0 = ((qs[:, :32, None] * POW3_5[None, None, :]) & 0xFF).astype(np.uint16)
    t0 = (((p0 * 3) >> 8).astype(np.int8) - 1).transpose(0, 2, 1).reshape(-1, 160)

    p1 = ((qs[:, 32:48, None] * POW3_5[None, None, :]) & 0xFF).astype(np.uint16)
    t1 = (((p1 * 3) >> 8).astype(np.int8) - 1).transpose(0, 2, 1).reshape(-1, 80)

    p2 = ((qh[:, :, None] * POW3_5[:4][None, None, :]) & 0xFF).astype(np.uint16)
    t2 = (((p2 * 3) >> 8).astype(np.int8) - 1).transpose(0, 2, 1).reshape(-1, 16)

    trits = np.concatenate([t0, t1, t2], axis=1).reshape(m, k)
    if trits.min() < -1 or trits.max() > 1:
        raise ValueError(f"Invalid TQ1_0 trit range [{trits.min()}, {trits.max()}]")
    return trits, d_f16


def pack_q2_codes(trits: np.ndarray) -> np.ndarray:
    """Pack trits in {-1, 0, +1} `[M, K]` -> uint8 `[M, K//4]` (4 x 2-bit codes LSB-first, 0=-1,1=0,2=+1)."""
    m, k = trits.shape
    if k % 4 != 0:
        raise ValueError(f"K={k} not divisible by 4")
    u = (trits + 1).astype(np.uint8).reshape(m, k // 4, 4)
    packed = u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6)
    return np.ascontiguousarray(packed)


def unpermute_v_rows(arr: np.ndarray, nk: int, ratio: int, head_dim: int | None = None) -> np.ndarray:
    """Invert GGUF tiled V-head order [ratio, nk, ...] -> grouped [nk, ratio, ...] along axis 0."""
    tail = arr.shape[1:]
    if head_dim is None:
        return np.ascontiguousarray(arr.reshape(ratio, nk, *tail).transpose(1, 0, *range(2, 2 + len(tail))).reshape(-1, *tail))
    return np.ascontiguousarray(
        arr.reshape(ratio, nk, head_dim, *tail).transpose(1, 0, 2, *range(3, 3 + len(tail))).reshape(-1, *tail)
    )


def f16_to_bf16_torch(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr)).to(torch.bfloat16)


def bf16_to_torch_bytes_via_f32(arr_f32: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr_f32)).to(torch.bfloat16)


def build_tokenizer_files(out_dir: Path, kv: dict[str, Any]) -> None:
    tokens: list[str] = kv["tokenizer.ggml.tokens"]
    ttypes: list[int] = kv["tokenizer.ggml.token_type"]
    merges: list[str] = kv["tokenizer.ggml.merges"]

    # Base BPE vocabulary: non-special / non-added tokens before the added block at 248044.
    base_limit = next((i for i, t in enumerate(ttypes) if t != 1), len(tokens))
    vocab = {tokens[i]: i for i in range(base_limit)}
    added_tokens = []
    # Keep `<think>`, `<tool_call>`, etc. non-special so structural parsers match HF Qwen3.5/3.8.
    keep_non_special = {"<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<think>", "</think>"}
    for i in range(base_limit, len(tokens)):
        tok = tokens[i]
        ttype = ttypes[i]
        if tok.startswith("[PAD") and tok.endswith("]"):
            # Pad slots occupy embedding rows 248077..248319 without adding text tokens.
            continue
        is_special = (ttype == 3) and (tok not in keep_non_special) and not tok.startswith("<|fim_") and tok not in ("<|repo_name|>", "<|file_sep|>")
        added_tokens.append({
            "id": i,
            "content": tok,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": is_special,
        })

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": {"type": "NFC"} if kv.get("tokenizer.ggml.normalizer.nfc", True) else None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": QWEN_SPLIT_REGEX},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": False,
            "use_regex": False,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json, ensure_ascii=False))

    chat_tpl = kv["tokenizer.chat_template"]
    (out_dir / "chat_template.jinja").write_text(chat_tpl)

    tok_cfg = {
        "add_bos_token": bool(kv.get("tokenizer.ggml.add_bos_token", False)),
        "bos_token": tokens[kv.get("tokenizer.ggml.bos_token_id", 248044)],
        "eos_token": tokens[kv.get("tokenizer.ggml.eos_token_id", 248046)],
        "pad_token": tokens[kv.get("tokenizer.ggml.padding_token_id", 248044)],
        "clean_up_tokenization_spaces": bool(kv.get("tokenizer.ggml.clean_spaces", False)),
        "model_max_length": int(kv["qwen35.context_length"]),
        "tokenizer_class": "Qwen2Tokenizer",
        "chat_template": chat_tpl,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n")

    gen_cfg = {
        "bos_token_id": int(kv.get("tokenizer.ggml.bos_token_id", 248044)),
        "eos_token_id": [248046, 248044],
        "pad_token_id": int(kv.get("tokenizer.ggml.padding_token_id", 248044)),
        "do_sample": True,
        "temperature": float(kv.get("general.sampling.temp", 1.0)),
        "top_p": round(float(kv.get("general.sampling.top_p", 0.95)), 6),
        "top_k": int(kv.get("general.sampling.top_k", 20)),
        "presence_penalty": 1.5,
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2) + "\n")


def build_config_json(out_dir: Path, kv: dict[str, Any], num_layers: int) -> None:
    interval = int(kv.get("qwen35.full_attention_interval", 4))
    layer_types = [
        "full_attention" if (i % interval == interval - 1) else "linear_attention"
        for i in range(num_layers)
    ]
    hd = int(kv["qwen35.attention.key_length"])
    rdim = int(kv["qwen35.rope.dimension_count"])
    mrope = list(kv["qwen35.rope.dimension_sections"][:3])
    cfg = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "quantization_config": {
            "format": "q2-ternary-h1024",
            "hadamard_block_size": int(kv["prism.hadamard.block_size"]),
            "scale_group_size": 256,
            "zero_point": 1,
        },
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "attn_output_gate": True,
            "bos_token_id": int(kv.get("tokenizer.ggml.bos_token_id", 248044)),
            "dtype": "bfloat16",
            "eos_token_id": 248044,
            "full_attention_interval": interval,
            "head_dim": hd,
            "hidden_act": "silu",
            "hidden_size": int(kv["qwen35.embedding_length"]),
            "intermediate_size": int(kv["qwen35.feed_forward_length"]),
            "layer_types": layer_types,
            "linear_conv_kernel_dim": int(kv["qwen35.ssm.conv_kernel"]),
            "linear_key_head_dim": int(kv["qwen35.ssm.state_size"]),
            "linear_num_key_heads": int(kv["qwen35.ssm.group_count"]),
            "linear_num_value_heads": int(kv["qwen35.ssm.time_step_rank"]),
            "linear_value_head_dim": int(kv["qwen35.ssm.inner_size"]) // int(kv["qwen35.ssm.time_step_rank"]),
            "mamba_ssm_dtype": "float32",
            "max_position_embeddings": int(kv["qwen35.context_length"]),
            "model_type": "qwen3_5_text",
            "num_attention_heads": int(kv["qwen35.attention.head_count"]),
            "num_hidden_layers": num_layers,
            "num_key_value_heads": int(kv["qwen35.attention.head_count_kv"]),
            "output_gate_type": "swish",
            "pad_token_id": None,
            "partial_rotary_factor": rdim / hd,
            "rms_norm_eps": float(kv["qwen35.attention.layer_norm_rms_epsilon"]),
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": mrope,
                "partial_rotary_factor": rdim / hd,
                "rope_theta": int(round(float(kv["qwen35.rope.freq_base"]))),
                "rope_type": "default",
            },
            "tie_word_embeddings": False,
            "use_cache": True,
            "vocab_size": len(kv["tokenizer.ggml.tokens"]),
        },
        "tie_word_embeddings": False,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def fwht_1024_matrix() -> np.ndarray:
    """Normalized 1024x1024 Sylvester-Walsh-Hadamard matrix (float64) for golden verification."""
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(10):
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(1024.0)


def verify_golden_layer0(
    gguf_file,
    data_offset: int,
    tensors: dict[str, tuple[tuple[int, ...], int, int]],
    sign_by_k: dict[int, np.ndarray],
    nk: int,
    ratio: int,
    vd: int,
    conv_q2c: torch.Tensor,
    conv_q2s: torch.Tensor,
    gguf_name: str,
    unperm_v: tuple[int, int] | None = None,
) -> None:
    """Verify TQ1_0 + explicit-post sign folding + optional V-unpermute against reference gguf math."""
    dims, tt, off = tensors[gguf_name]
    k, m = dims[0], dims[1]
    assert tt == 34
    gguf_file.seek(data_offset + off)
    raw = np.frombuffer(gguf_file.read(m * (k // 256) * 54), dtype=np.uint8)
    ref_w = gq.TQ1_0.dequantize_blocks(raw.reshape(-1, 54)).reshape(m, k).astype(np.float64)
    d_sign = sign_by_k[k].astype(np.float64)

    # Decode converted Q2 back to dense matrix (rows in grouped order).
    c_u8 = conv_q2c.numpy()
    s_f32 = conv_q2s.to(torch.float32).numpy()
    unpacked = np.stack(
        [(c_u8 >> 0) & 3, (c_u8 >> 2) & 3, (c_u8 >> 4) & 3, (c_u8 >> 6) & 3], axis=-1
    ).reshape(m, k).astype(np.int8) - 1
    assert np.array_equal(unpacked * 1, unpacked) and unpacked.min() >= -1 and unpacked.max() <= 1
    w_q2 = unpacked.astype(np.float64) * np.repeat(s_f32, 256, axis=1)

    rng = np.random.default_rng(42)
    x = rng.standard_normal((k,)).astype(np.float64)
    h1024 = fwht_1024_matrix()
    hx = (h1024 @ x.reshape(k // 1024, 1024).T).T.reshape(k)
    ref_y = ref_w @ (d_sign * hx)
    if unperm_v is not None:
        v_off, v_len = unperm_v
        ref_y = ref_y.copy()
        ref_y[v_off : v_off + v_len] = unpermute_v_rows(ref_y[v_off : v_off + v_len], nk, ratio, vd)
    q2_y = w_q2 @ hx
    rel = np.linalg.norm(q2_y - ref_y) / (np.linalg.norm(ref_y) + 1e-12)
    if rel > 3e-3:
        raise AssertionError(f"Golden check failed for {gguf_name}: rel_err={rel}")
    print(f"  [golden] {gguf_name}: W_q2 @ H(x) vs ref W_tq1 @ (D*H(x)) rel_l2={rel:.3e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, required=True, help="Path to input loyal-6gb.gguf")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for H1024 Q2 pack")
    ap.add_argument("--max-shard-bytes", type=int, default=3_600_000_000)
    args = ap.parse_args()

    t0 = time.time()
    kv, tensors, data_offset = parse_gguf_header(args.gguf)

    # Validate Hadamard contract strictly.
    assert kv.get("prism.hadamard.version") == 1
    assert kv.get("prism.hadamard.block_size") == 1024
    assert kv.get("prism.hadamard.transform") == "normalized-sylvester-walsh-hadamard"
    assert kv.get("prism.hadamard.axis") == "input-last-dimension"
    assert kv.get("prism.hadamard.sign_mode") == "explicit-post"
    assert bool(kv.get("prism.hadamard.gdn_v_grouped")) is True

    hadamard_names = set(kv["prism.hadamard.weight_names"])
    tq1_names = {n for n, (_, tt, _) in tensors.items() if tt == 34}
    assert hadamard_names == tq1_names, "TQ1_0 tensor set does not match prism.hadamard.weight_names"

    sign_widths: list[int] = kv["prism.hadamard.sign_widths"]
    sign_vals = np.array(kv["prism.hadamard.sign_values"], dtype=np.int8)
    assert set(sign_vals.tolist()).issubset({-1, 1})
    sign_by_k: dict[int, np.ndarray] = {}
    pos = 0
    for w in sign_widths:
        sign_by_k[int(w)] = sign_vals[pos : pos + int(w)]
        pos += int(w)
    assert pos == len(sign_vals)

    # Detect actual transformer layers (block_count=65 in GGUF may include an absent MTP layer).
    num_layers = max(int(n.split(".")[1]) for n in tensors if n.startswith("blk.")) + 1
    nk = int(kv["qwen35.ssm.group_count"])
    nv = int(kv["qwen35.ssm.time_step_rank"])
    kd = int(kv["qwen35.ssm.state_size"])
    vd = int(kv["qwen35.ssm.inner_size"]) // nv
    ratio = nv // nk
    kdim = nk * kd
    vdim = nv * vd
    assert nk * ratio == nv

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    build_config_json(out_dir, kv, num_layers)
    build_tokenizer_files(out_dir, kv)

    # Define deterministic tensor emission order grouped cleanly across shards.
    ordered_tasks: list[tuple[str, str]] = [
        ("token_embd.weight", "global"),
        ("output_norm.weight", "global"),
        ("output.weight", "global"),
    ]
    for i in range(num_layers):
        pref = f"blk.{i}."
        layer_keys = sorted(k for k in tensors if k.startswith(pref))
        for kname in layer_keys:
            ordered_tasks.append((kname, f"layer.{i}"))
    assert len(ordered_tasks) == len(tensors)

    # Plan shards using conservative output byte estimates so each shard stays <= max_shard_bytes.
    # Actually track accumulated byte buffer cleanly and flush whenever crossing limit.
    shards_meta: list[tuple[str, list[str]]] = []
    weight_map: dict[str, str] = {}
    total_bytes = 0
    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    pending_groups: list[dict[str, torch.Tensor]] = []

    def tensor_nbytes(d: dict[str, torch.Tensor]) -> int:
        return sum(t.numel() * t.element_size() for t in d.values())

    def flush_shard(idx: int, total_shards_placeholder: int = 0) -> None:
        nonlocal pending, pending_bytes
        if not pending:
            return
        fname = f"model-{idx:05d}.safetensors"
        save_file(pending, str(out_dir / fname))
        for tname in pending:
            weight_map[tname] = fname
        shards_meta.append((fname, list(pending.keys())))
        pending = {}
        pending_bytes = 0

    with args.gguf.open("rb") as f:
        shard_idx = 1
        golden_checked = set()
        for idx_t, (gname, _) in enumerate(ordered_tasks):
            dims, tt, off = tensors[gname]
            f.seek(data_offset + off)
            out_dict: dict[str, torch.Tensor] = {}

            if gname == "token_embd.weight":
                k, m = dims  # (5120, 248320) -> [248320, 5120]
                raw = np.frombuffer(f.read((m * k // 256) * 84), dtype=np.uint8).reshape(-1, 84)
                arr = gq.Q2_K.dequantize_blocks(raw).reshape(m, k)
                assert np.all(np.isfinite(arr))
                out_dict["model.language_model.embed_tokens.weight"] = bf16_to_torch_bytes_via_f32(arr)
            elif gname == "output.weight":
                k, m = dims
                raw = np.frombuffer(f.read((m * k // 256) * 110), dtype=np.uint8).reshape(-1, 110)
                arr = gq.Q3_K.dequantize_blocks(raw).reshape(m, k)
                assert np.all(np.isfinite(arr))
                out_dict["lm_head.weight"] = bf16_to_torch_bytes_via_f32(arr)
            elif gname == "output_norm.weight":
                arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy() - 1.0
                out_dict["model.language_model.norm.weight"] = torch.from_numpy(arr)
            else:
                # blk.<layer>.<suffix>
                parts = gname.split(".", 2)
                layer = int(parts[1])
                suf = parts[2]
                hp = f"model.language_model.layers.{layer}"

                if tt == 34:  # TQ1_0
                    k, m = dims
                    raw = np.frombuffer(f.read((m * k // 256) * 54), dtype=np.uint8)
                    trits, d_f16 = unpack_tq1_0(raw, m, k)
                    trits = trits * sign_by_k[k][None, :]

                    unperm_info: tuple[int, int] | None = None
                    if suf == "attn_qkv.weight":
                        hf_stem = f"{hp}.linear_attn.in_proj_qkv"
                        trits[2 * kdim :] = unpermute_v_rows(trits[2 * kdim :], nk, ratio, vd)
                        d_f16[2 * kdim :] = unpermute_v_rows(d_f16[2 * kdim :], nk, ratio, vd)
                        unperm_info = (2 * kdim, vdim)
                    elif suf == "attn_gate.weight":
                        hf_stem = f"{hp}.linear_attn.in_proj_z"
                        trits = unpermute_v_rows(trits, nk, ratio, vd)
                        d_f16 = unpermute_v_rows(d_f16, nk, ratio, vd)
                        unperm_info = (0, vdim)
                    elif suf == "ssm_out.weight":
                        hf_stem = f"{hp}.linear_attn.out_proj"  # Already grouped [nk, ratio, vd] along K.
                    elif suf == "attn_q.weight":
                        hf_stem = f"{hp}.self_attn.q_proj"
                    elif suf == "attn_k.weight":
                        hf_stem = f"{hp}.self_attn.k_proj"
                    elif suf == "attn_v.weight":
                        hf_stem = f"{hp}.self_attn.v_proj"
                    elif suf == "attn_output.weight":
                        hf_stem = f"{hp}.self_attn.o_proj"
                    elif suf == "ffn_gate.weight":
                        hf_stem = f"{hp}.mlp.gate_proj"
                    elif suf == "ffn_up.weight":
                        hf_stem = f"{hp}.mlp.up_proj"
                    elif suf == "ffn_down.weight":
                        hf_stem = f"{hp}.mlp.down_proj"
                    else:
                        raise ValueError(f"Unknown TQ1_0 tensor: {gname}")

                    q2c = torch.from_numpy(pack_q2_codes(trits))
                    q2s = f16_to_bf16_torch(d_f16)
                    out_dict[f"{hf_stem}.weight_q2c"] = q2c
                    out_dict[f"{hf_stem}.weight_q2s"] = q2s
                    if layer in (0, 3) and suf not in golden_checked:
                        golden_checked.add(suf)
                        verify_golden_layer0(
                            f, data_offset, tensors, sign_by_k, nk, ratio, vd,
                            q2c, q2s, gname, unperm_info
                        )
                elif suf in ("ssm_alpha.weight", "ssm_beta.weight"):
                    assert tt == 1
                    k, m = dims
                    arr = np.frombuffer(f.read(m * k * 2), dtype=np.float16).reshape(m, k).copy()
                    arr = unpermute_v_rows(arr, nk, ratio)
                    target = "in_proj_a.weight" if suf == "ssm_alpha.weight" else "in_proj_b.weight"
                    out_dict[f"{hp}.linear_attn.{target}"] = f16_to_bf16_torch(arr)
                elif suf == "ssm_a":
                    assert tt == 0
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy()
                    if np.any(arr >= 0.0):
                        raise ValueError(f"{gname} expected negative -exp(A_log), got min={arr.min()} max={arr.max()}")
                    arr = unpermute_v_rows(np.log(-arr).astype(np.float32), nk, ratio)
                    out_dict[f"{hp}.linear_attn.A_log"] = torch.from_numpy(arr)
                elif suf == "ssm_dt.bias":
                    assert tt == 0
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy()
                    arr = unpermute_v_rows(arr, nk, ratio)
                    out_dict[f"{hp}.linear_attn.dt_bias"] = torch.from_numpy(arr)
                elif suf == "ssm_conv1d.weight":
                    assert tt == 0
                    k_w, ch = dims  # (4, 10240)
                    arr = np.frombuffer(f.read(ch * k_w * 4), dtype=np.float32).reshape(ch, k_w).copy()
                    arr[2 * kdim :] = unpermute_v_rows(arr[2 * kdim :], nk, ratio, vd)
                    out_dict[f"{hp}.linear_attn.conv1d.weight"] = torch.from_numpy(
                        np.ascontiguousarray(arr[:, None, :])
                    )
                elif suf == "ssm_norm.weight":
                    assert tt == 0
                    # GDN output norm in rust_infer uses direct `w` (no 1 + w).
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy()
                    out_dict[f"{hp}.linear_attn.norm.weight"] = torch.from_numpy(arr)
                elif suf == "attn_norm.weight":
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy() - 1.0
                    out_dict[f"{hp}.input_layernorm.weight"] = torch.from_numpy(arr)
                elif suf == "post_attention_norm.weight":
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy() - 1.0
                    out_dict[f"{hp}.post_attention_layernorm.weight"] = torch.from_numpy(arr)
                elif suf == "attn_q_norm.weight":
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy() - 1.0
                    out_dict[f"{hp}.self_attn.q_norm.weight"] = torch.from_numpy(arr)
                elif suf == "attn_k_norm.weight":
                    arr = np.frombuffer(f.read(dims[0] * 4), dtype=np.float32).copy() - 1.0
                    out_dict[f"{hp}.self_attn.k_norm.weight"] = torch.from_numpy(arr)
                else:
                    raise ValueError(f"Unhandled tensor: {gname} dims={dims} tt={tt}")

            nb = tensor_nbytes(out_dict)
            if pending and pending_bytes + nb > args.max_shard_bytes:
                flush_shard(shard_idx)
                shard_idx += 1
            pending.update(out_dict)
            pending_bytes += nb
            total_bytes += nb
            if (idx_t + 1) % 200 == 0 or idx_t + 1 == len(ordered_tasks):
                print(f"  converted {idx_t + 1}/{len(ordered_tasks)} tensors ({total_bytes / 1e9:.2f} GB)...")

        flush_shard(shard_idx)

    # Rename shards to standard HF `model-0000i-of-NNNNN.safetensors` and write index.
    n_shards = len(shards_meta)
    final_map: dict[str, str] = {}
    for i, (old_name, keys) in enumerate(shards_meta, 1):
        new_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
        (out_dir / old_name).rename(out_dir / new_name)
        for kname in keys:
            final_map[kname] = new_name

    index_json = {
        "metadata": {"total_size": total_bytes},
        "weight_map": final_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_json, indent=2) + "\n")
    print(f"Done in {time.time() - t0:.1f}s: {n_shards} shards, {len(final_map)} tensors, {total_bytes / 1e9:.2f} GB -> {out_dir}")


if __name__ == "__main__":
    main()
