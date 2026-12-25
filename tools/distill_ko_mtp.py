#!/usr/bin/env python3
"""
g4x — Gemma 4 26B-A4B Korean RP/Chat MTP Drafter Distillation (Standalone GPU CLI)

Designed for Vast.ai / RunPod / local Linux H100 / A100 80GB (or 24-40GB 4-bit fallback).
Warm-starts from an existing `gemma4-assistant` MTP-v1 GGUF (`fresh-astra.gguf`),
runs K=4 unrolled Top-K KL + Hard CE distillation on a verified 80% Korean RP/chat +
20% English replay mix, tracks held-out Korean RP Depth 1-4 Top-1/Top-5 accuracy &
expected accepted draft length E[accept], and exports g4x-compatible Q4_0 & F16 GGUF v3.

Exact runtime alignment with `src/runtime/mtp_drafter.cpp` & `polystrata/gemma4.cpp`:
  - 4 layers, dim=1024, ffn=8192, n_q=16, kBackbone=2816, vocab=262144
  - L0-L2 SWA (window=1024, n_kv=8, hd=256, rot_pairs=128, theta=10000) -> Teacher L28 KV
  - L3 Global (n_kv=2, hd=512, rot_pairs=64, theta=1000000, k_eq_v) -> Teacher L29 KV
  - Unscaled attention (scale=1.0), GeGLU (gelu_tanh), unified FIXED_DRAFT_ROPE=True
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import struct
import sys
import time
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 Reader/Dequantizer & Q4_0/F16 Writer for g4x
# ---------------------------------------------------------------------------

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q4_K = 12
GGML_TYPE_BF16 = 30

GGUF_VAL_TYPE = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}


def _read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _write_str(f, s: str) -> None:
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def _read_val(f, t: int):
    if t == 8:
        return (t, _read_str(f))
    if t == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        if et in GGUF_VAL_TYPE:
            fmt, sz = GGUF_VAL_TYPE[et]
            raw = f.read(sz * cnt)
            return (t, (et, cnt, raw))
        vals = [_read_val(f, et)[1] for _ in range(cnt)]
        return (t, (et, cnt, vals))
    fmt, sz = GGUF_VAL_TYPE[t]
    return (t, struct.unpack(fmt, f.read(sz))[0])


def _write_val(f, t: int, v) -> None:
    if t == 8:
        _write_str(f, v)
    elif t == 9:
        et, cnt, data = v
        f.write(struct.pack("<IQ", et, cnt))
        if et in GGUF_VAL_TYPE:
            f.write(data)
        else:
            for item in data:
                _write_val(f, et, item)
    else:
        fmt, _ = GGUF_VAL_TYPE[t]
        f.write(struct.pack(fmt, v))


def _ggml_nbytes(t: int, n_elems: int) -> int:
    if t == GGML_TYPE_F32:
        return n_elems * 4
    if t in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n_elems * 2
    if t == GGML_TYPE_Q4_0:
        return (n_elems // 32) * 18
    if t == GGML_TYPE_Q8_0:
        return (n_elems // 32) * 34
    if t == GGML_TYPE_Q2_K:
        return (n_elems // 256) * 84
    if t == GGML_TYPE_Q4_K:
        return (n_elems // 256) * 144
    raise ValueError(f"Unsupported GGML type: {t}")


def _get_scale_min_k4(scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    q = scales
    sc = np.empty((q.shape[0], 8), dtype=np.float32)
    mn = np.empty((q.shape[0], 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = (q[:, j] & 63).astype(np.float32)
        mn[:, j] = (q[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        sc[:, j] = ((q[:, j + 4] & 0x0F) | ((q[:, j - 4] >> 6) << 4)).astype(np.float32)
        mn[:, j] = ((q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)).astype(np.float32)
    return sc, mn


def dequant_ggml_to_f32(raw_bytes: bytes, t: int, shape_row_major: tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape_row_major))
    if t == GGML_TYPE_F32:
        return np.frombuffer(raw_bytes, dtype=np.float32).copy().reshape(shape_row_major)
    if t == GGML_TYPE_F16:
        return np.frombuffer(raw_bytes, dtype=np.float16).astype(np.float32).reshape(shape_row_major)
    if t == GGML_TYPE_BF16:
        u = np.frombuffer(raw_bytes, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape_row_major)
    if t == GGML_TYPE_Q8_0:
        b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n // 32, 34)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        q = b[:, 2:].view(np.int8).astype(np.float32)
        return (q * d).reshape(shape_row_major)
    if t == GGML_TYPE_Q4_0:
        b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n // 32, 18)
        d = b[:, :2].copy().view(np.float16).astype(np.float32)
        qs = b[:, 2:]
        lo = (qs & 0x0F).astype(np.float32) - 8.0
        hi = (qs >> 4).astype(np.float32) - 8.0
        return (np.concatenate([lo, hi], axis=1) * d).reshape(shape_row_major)
    if t == GGML_TYPE_Q4_K:
        nb = n // 256
        b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 144)
        d = b[:, 0:2].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 2:4].copy().view(np.float16).astype(np.float32)
        sc, mn = _get_scale_min_k4(b[:, 4:16])
        qs = b[:, 16:144].reshape(nb, 4, 32)
        out = np.empty((nb, 4, 64), dtype=np.float32)
        for g in range(4):
            s1 = d * sc[:, 2 * g : 2 * g + 1]
            m1 = dmin * mn[:, 2 * g : 2 * g + 1]
            s2 = d * sc[:, 2 * g + 1 : 2 * g + 2]
            m2 = dmin * mn[:, 2 * g + 1 : 2 * g + 2]
            out[:, g, :32] = s1 * (qs[:, g, :] & 0x0F).astype(np.float32) - m1
            out[:, g, 32:] = s2 * (qs[:, g, :] >> 4).astype(np.float32) - m2
        return out.reshape(shape_row_major)
    if t == GGML_TYPE_Q2_K:
        nb = n // 256
        b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nb, 84)
        scales = b[:, 0:16]
        qs = b[:, 16:80].reshape(nb, 2, 32)
        d = b[:, 80:82].copy().view(np.float16).astype(np.float32)
        dmin = b[:, 82:84].copy().view(np.float16).astype(np.float32)
        out = np.empty((nb, 2, 128), dtype=np.float32)
        for nblk in range(2):
            q = qs[:, nblk, :]
            for l in range(4):
                sc_b = scales[:, nblk * 8 + l * 2 : nblk * 8 + l * 2 + 2]
                shift = l * 2
                dl0 = d * (sc_b[:, 0:1] & 0x0F).astype(np.float32)
                ml0 = dmin * (sc_b[:, 0:1] >> 4).astype(np.float32)
                dl1 = d * (sc_b[:, 1:2] & 0x0F).astype(np.float32)
                ml1 = dmin * (sc_b[:, 1:2] >> 4).astype(np.float32)
                out[:, nblk, l * 32 : l * 32 + 16] = dl0 * ((q[:, :16] >> shift) & 3).astype(np.float32) - ml0
                out[:, nblk, l * 32 + 16 : l * 32 + 32] = dl1 * ((q[:, 16:] >> shift) & 3).astype(np.float32) - ml1
        return out.reshape(shape_row_major)
    raise ValueError(f"Unsupported dequant GGML type: {t}")


def quant_f32_to_q4_0_bytes(arr: np.ndarray) -> bytes:
    # Match g4x pack_f32_row_to_q4_0 (symmetric positive FP16 scale amax/7.0 rounded BEFORE quantization)
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1)
    if np.any((amax / 7.0) > np.finfo(np.float16).max):
        raise ValueError("Q4_0 scale exceeds finite F16 range")
    dh = (amax / 7.0).astype(np.float16)
    d_f32 = dh.astype(np.float32)
    inv_d = np.divide(1.0, d_f32, out=np.zeros_like(d_f32), where=d_f32 > 0.0)[:, None]
    q = np.clip(np.rint(x * inv_d) + 8.0, 0, 15).astype(np.uint8)
    zero_mask = d_f32 <= 0.0
    if np.any(zero_mask):
        q[zero_mask] = 8
    qs = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    d_bytes = dh.view(np.uint8).reshape(-1, 2)
    return np.concatenate([d_bytes, qs], axis=1).tobytes()


def read_gguf_v3(path: str):
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"Expected GGUF v3, got v{ver}")
        kvs = []
        for _ in range(n_kv):
            k = _read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kvs.append((k, _read_val(f, vt)))
        infos = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, dims, ttype, off))
        align = 32
        for k, (_, v) in kvs:
            if k == "general.alignment":
                align = int(v)
        data_start = ((f.tell() + align - 1) // align) * align
        tensors = {}
        for name, dims, ttype, off in infos:
            n_elems = int(np.prod(dims))
            nb = _ggml_nbytes(ttype, n_elems)
            f.seek(data_start + off)
            raw = f.read(nb)
            rm_shape = tuple(reversed(dims))
            tensors[name] = (dims, ttype, dequant_ggml_to_f32(raw, ttype, rm_shape))
    return kvs, tensors, align


def write_gguf_v3(path: str, kvs, tensors_dict: dict[str, Any], quant_mode: str = "q4_0", align: int = 32) -> None:
    if quant_mode not in ("q4_0", "f16"):
        raise ValueError(f"Unknown quantization mode {quant_mode!r}")
    blobs = []
    header_infos = []
    cur_off = 0
    for name, (gguf_dims, _, arr) in tensors_dict.items():
        arr = np.asarray(arr, dtype=np.float32)
        expected_shape = tuple(reversed(gguf_dims))
        if not gguf_dims or arr.shape != expected_shape or arr.size == 0:
            raise ValueError(f"{name}: shape {arr.shape}, expected {expected_shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: non-finite tensor")
        matrix = arr.ndim == 2 and name != "rope_freqs.weight"
        if matrix and quant_mode == "q4_0":
            if arr.shape[-1] % 32:
                raise ValueError(f"{name}: Q4_0 row width {arr.shape[-1]} must be divisible by 32")
            out_t = GGML_TYPE_Q4_0
            raw = quant_f32_to_q4_0_bytes(arr)
        elif matrix:
            if np.max(np.abs(arr)) > np.finfo(np.float16).max:
                raise ValueError(f"{name}: exceeds finite F16 range")
            out_t = GGML_TYPE_F16
            raw = arr.astype("<f2").tobytes()
        else:
            out_t = GGML_TYPE_F32
            raw = arr.astype("<f4", copy=False).tobytes()
        expected_bytes = _ggml_nbytes(out_t, math.prod(gguf_dims))
        if len(raw) != expected_bytes:
            raise ValueError(f"{name}: payload {len(raw)} bytes, expected {expected_bytes}")
        pad = (align - (cur_off % align)) % align
        cur_off += pad
        header_infos.append((name, gguf_dims, out_t, cur_off))
        blobs.append((pad, raw))
        cur_off += len(raw)

    out_kvs = []
    for k, (vt, v) in kvs:
        if k == "general.file_type":
            v = 2 if quant_mode == "q4_0" else 1
        out_kvs.append((k, (vt, v)))

    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(header_infos), len(out_kvs)))
        for k, (vt, v) in out_kvs:
            _write_str(f, k)
            f.write(struct.pack("<I", vt))
            _write_val(f, vt, v)
        for name, gguf_dims, out_t, off in header_infos:
            _write_str(f, name)
            f.write(struct.pack("<I", len(gguf_dims)))
            f.write(struct.pack(f"<{len(gguf_dims)}Q", *gguf_dims))
            f.write(struct.pack("<IQ", out_t, off))
        pos = f.tell()
        pad0 = (align - (pos % align)) % align
        if pad0:
            f.write(b"\x00" * pad0)
        for pad, raw in blobs:
            if pad:
                f.write(b"\x00" * pad)
            f.write(raw)
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Dataset Normalization & Verified Korean RP/Chat + Replay Mixture
# ---------------------------------------------------------------------------

SCENE_START = "(대화 시작)"

KO_RP_SOURCES = [
    ("huggingface-KREW/korean-role-playing", "general-roleplay-data", "train", 2500, "text"),
    ("huggingface-KREW/korean-role-playing", "gf-persona-data", "train", 1200, "text"),
    ("huggingface-KREW/korean-role-playing", "exa-data", "train", 800, "text"),
    ("huggingface-KREW/korean-role-playing", "youtube-couple-data", "train", 125, "text"),
    ("developer-lunark/korean-character-roleplay-sft", "default", "train", 900, "messages"),
]

KO_GENERAL_SOURCES = [
    ("maywell/ko_Ultrafeedback_binarized", "default", "train", 1200, "prompt_chosen"),
    ("FreedomIntelligence/evol-instruct-korean", "default", "train", 1000, "conversations"),
    ("davidkim205/kollm-converations", "default", "train", 1000, "conversations"),
    ("huggingface-KREW/KoCulture-Dialogues", "default", "train", 500, "qa"),
]


def normalize_messages(raw_msgs: Any) -> list[dict[str, str]]:
    """Normalize multi-turn conversations for Gemma 4 chat_template (strict alternating user/assistant)."""
    if not isinstance(raw_msgs, list):
        return []
    sys_parts: list[str] = []
    turns: list[dict[str, str]] = []
    role_map = {
        "system": "system",
        "developer": "system",
        "user": "user",
        "human": "user",
        "assistant": "assistant",
        "gpt": "assistant",
        "model": "assistant",
        "bot": "assistant",
    }
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        raw_role = str(m.get("role") or m.get("from") or "").strip().lower()
        role = role_map.get(raw_role)
        content = m.get("content") if "content" in m else m.get("value")
        if isinstance(content, list):
            content = "\n".join(
                str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text"
            )
        if not role or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        if role == "system":
            sys_parts.append(content)
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"] += "\n\n" + content
        else:
            turns.append({"role": role, "content": content})

    if not turns:
        return []
    if turns[0]["role"] == "assistant":
        turns.insert(0, {"role": "user", "content": SCENE_START})
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()
    if len(turns) < 2:
        return []
    out: list[dict[str, str]] = []
    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})
    out.extend(turns)
    return out


def extract_msgs_from_row(row: dict[str, Any], fmt: str) -> list[Any]:
    if fmt in ("text", "messages", "conversations"):
        return row.get(fmt) or []
    if fmt == "prompt_chosen":
        p, c = row.get("prompt"), row.get("chosen")
        if isinstance(c, list):
            return c
        if isinstance(p, str) and isinstance(c, str):
            return [{"role": "user", "content": p}, {"role": "assistant", "content": c}]
        return []
    if fmt == "qa":
        q, a = row.get("question"), row.get("answer")
        if isinstance(q, str) and isinstance(a, str):
            return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        return []
    return []


# ---------------------------------------------------------------------------
# Torch Model, Distillation Loss, Evaluator & Trainer (lazy torch import for CLI --help/CPU checks)
# ---------------------------------------------------------------------------

def run_training(args: argparse.Namespace) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for distillation.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[GPU] {gpu_name} ({vram_gb:.1f} GiB VRAM)")

    # Auto-scale defaults when user did not explicitly override
    seq_len = args.seq_len if args.seq_len is not None else (1024 if vram_gb >= 65 else 512)
    max_steps = args.max_steps if args.max_steps is not None else (4000 if vram_gb >= 75 else (1600 if vram_gb >= 65 else 1200))
    save_every = args.save_every if args.save_every is not None else (400 if vram_gb >= 75 else 200)
    fixed_rope = not args.incremental_rope

    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"[Plan] seq_len={seq_len}, max_steps={max_steps} "
        f"({math.ceil(max_steps / args.grad_accum)} opt updates), "
        f"grad_accum={args.grad_accum}, save_every={save_every}, "
        f"unroll_k={args.unroll_k}, fixed_rope={fixed_rope}, lr={args.lr:.2e}"
    )

    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            orig = x.dtype
            xf = x.float()
            y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (y * self.weight.float()).to(orig)

    def apply_rope_neox(x, pos, rot_pairs: int, theta: float):
        hd = x.shape[-1]
        half = hd // 2
        idx = torch.arange(rot_pairs, device=x.device, dtype=torch.float32)
        inv_freq = 1.0 / (theta ** (idx / float(half)))
        ang = pos.float().unsqueeze(-1) * inv_freq
        cos = torch.cos(ang).view(1, -1, 1, rot_pairs)
        sin = torch.sin(ang).view(1, -1, 1, rot_pairs)
        xf = x.float()
        x0 = xf[..., :rot_pairs]
        x1 = xf[..., half : half + rot_pairs]
        out = xf.clone()
        out[..., :rot_pairs] = x0 * cos - x1 * sin
        out[..., half : half + rot_pairs] = x1 * cos + x0 * sin
        return out.to(x.dtype)

    class MtpBlock(nn.Module):
        def __init__(self, is_global: bool):
            super().__init__()
            self.is_global = is_global
            self.n_q = 16
            self.n_kv = 2 if is_global else 8
            self.hd = 512 if is_global else 256
            self.rot_pairs = 64 if is_global else 128
            self.rope_theta = 1_000_000.0 if is_global else 10_000.0
            self.window = 0 if is_global else 1024
            self.attn_norm = RMSNorm(1024)
            self.q_norm = RMSNorm(self.hd)
            self.wq = nn.Linear(1024, 16 * self.hd, bias=False)
            self.wo = nn.Linear(16 * self.hd, 1024, bias=False)
            self.post_attention_norm = RMSNorm(1024)
            self.ffn_norm = RMSNorm(1024)
            self.ffn_gate = nn.Linear(1024, 8192, bias=False)
            self.ffn_up = nn.Linear(1024, 8192, bias=False)
            self.ffn_down = nn.Linear(8192, 1024, bias=False)
            self.post_ffw_norm = RMSNorm(1024)
            self.layer_output_scale = nn.Parameter(torch.ones(1))

        def forward(self, h, k_cache, v_cache, attn_mask, pos_offset: int):
            B, T, _ = h.shape
            u = self.attn_norm(h)
            q = self.wq(u).view(B, T, self.n_q, self.hd)
            q = self.q_norm(q)
            pos = torch.arange(T, device=h.device) + pos_offset
            q = apply_rope_neox(q, pos, self.rot_pairs, self.rope_theta)
            rep = self.n_q // self.n_kv
            qt = q.transpose(1, 2)
            k = k_cache.to(qt.dtype).repeat_interleave(rep, dim=2).transpose(1, 2)
            v = v_cache.to(qt.dtype).repeat_interleave(rep, dim=2).transpose(1, 2)
            att = F.scaled_dot_product_attention(qt, k, v, attn_mask=attn_mask, scale=1.0)
            att = att.transpose(1, 2).contiguous().view(B, T, -1)
            h = h + self.post_attention_norm(self.wo(att))
            u = self.ffn_norm(h)
            f = self.ffn_down(F.gelu(self.ffn_gate(u), approximate="tanh") * self.ffn_up(u))
            return (h + self.post_ffw_norm(f)) * self.layer_output_scale

    class Gemma4MtpStudent(nn.Module):
        def __init__(self, vocab: int = 262144):
            super().__init__()
            self.pre_proj = nn.Linear(5632, 1024, bias=False)
            self.post_proj = nn.Linear(1024, 2816, bias=False)
            self.output_norm = RMSNorm(1024)
            self.token_embd = nn.Linear(1024, vocab, bias=False)
            self.blocks = nn.ModuleList([MtpBlock(is_global=(l == 3)) for l in range(4)])

        def forward_step(self, tok_emb_2816, tap_2816, kv_l28, kv_l29, attn_mask_swa, attn_mask_glob, pos_offset: int = 1):
            x = torch.cat([tok_emb_2816, tap_2816], dim=-1)
            h = self.pre_proj(x)
            for blk in self.blocks:
                k, v = kv_l29 if blk.is_global else kv_l28
                m = attn_mask_glob if blk.is_global else attn_mask_swa
                h = blk(h, k, v, m, pos_offset=pos_offset)
            h_out = self.output_norm(h)
            logits = self.token_embd(h_out)
            next_tap = self.post_proj(h_out)
            return logits, next_tap

        @torch.no_grad()
        def load_from_gguf_tensors(self, tensors):
            def cp(param, key):
                _, _, arr = tensors[key]
                param.copy_(torch.from_numpy(arr))

            cp(self.pre_proj.weight, "nextn.pre_projection.weight")
            cp(self.post_proj.weight, "nextn.post_projection.weight")
            cp(self.output_norm.weight, "output_norm.weight")
            cp(self.token_embd.weight, "token_embd.weight")
            for l in range(4):
                b = f"blk.{l}."
                blk = self.blocks[l]
                cp(blk.attn_norm.weight, b + "attn_norm.weight")
                cp(blk.q_norm.weight, b + "attn_q_norm.weight")
                cp(blk.wq.weight, b + "attn_q.weight")
                cp(blk.wo.weight, b + "attn_output.weight")
                cp(blk.post_attention_norm.weight, b + "post_attention_norm.weight")
                cp(blk.ffn_norm.weight, b + "ffn_norm.weight")
                cp(blk.ffn_gate.weight, b + "ffn_gate.weight")
                cp(blk.ffn_up.weight, b + "ffn_up.weight")
                cp(blk.ffn_down.weight, b + "ffn_down.weight")
                cp(blk.post_ffw_norm.weight, b + "post_ffw_norm.weight")
                cp(blk.layer_output_scale, b + "layer_output_scale.weight")

        @torch.no_grad()
        def dump_to_gguf_tensors(self, template_tensors):
            out = dict(template_tensors)

            def put(key, param):
                dims, orig_t, _ = template_tensors[key]
                out[key] = (dims, orig_t, param.detach().float().cpu().numpy())

            put("nextn.pre_projection.weight", self.pre_proj.weight)
            put("nextn.post_projection.weight", self.post_proj.weight)
            put("output_norm.weight", self.output_norm.weight)
            put("token_embd.weight", self.token_embd.weight)
            for l in range(4):
                b = f"blk.{l}."
                blk = self.blocks[l]
                put(b + "attn_norm.weight", blk.attn_norm.weight)
                put(b + "attn_q_norm.weight", blk.q_norm.weight)
                put(b + "attn_q.weight", blk.wq.weight)
                put(b + "attn_output.weight", blk.wo.weight)
                put(b + "post_attention_norm.weight", blk.post_attention_norm.weight)
                put(b + "ffn_norm.weight", blk.ffn_norm.weight)
                put(b + "ffn_gate.weight", blk.ffn_gate.weight)
                put(b + "ffn_up.weight", blk.ffn_up.weight)
                put(b + "ffn_down.weight", blk.ffn_down.weight)
                put(b + "post_ffw_norm.weight", blk.post_ffw_norm.weight)
                put(b + "layer_output_scale.weight", blk.layer_output_scale)
            return out

    def make_causal_mask(T: int, window: int, device):
        seen = torch.arange(T, device=device)[:, None]
        key = torch.arange(T, device=device)[None, :]
        allowed = key <= seen
        if window > 0:
            allowed &= key > seen - window
        return allowed[None, None, :, :]

    def unrolled_loss(
        student,
        emb_s,
        tap,
        kv28,
        kv29,
        t_ids,
        t_probs,
        unroll_k: int,
        *,
        fixed_rope: bool = True,
        token_mask=None,
        kl_weight: float = 0.7,
    ):
        T = tap.shape[1]
        if not 1 <= unroll_k < T:
            raise ValueError(f"Need at least {unroll_k + 1} teacher positions, got {T}")
        swa = make_causal_mask(T - 1, student.blocks[0].window, tap.device)
        glob = make_causal_mask(T - 1, 0, tap.device)
        cur_tap = tap[:, :-1]
        kl_losses, ce_losses = [], []
        for k in range(unroll_k):
            cur_T = T - 1 - k
            cur_emb = emb_s[:, 1 + k : 1 + k + cur_T]
            logits, next_tap = student.forward_step(
                cur_emb,
                cur_tap,
                tuple(x[:, :cur_T] for x in kv28),
                tuple(x[:, :cur_T] for x in kv29),
                swa[..., :cur_T, :cur_T],
                glob[..., :cur_T, :cur_T],
                pos_offset=1 if fixed_rope else (1 + k),
            )
            cur_tap = next_tap[:, :-1]
            logp = F.log_softmax(logits.float(), dim=-1)
            logp_k = logp.gather(-1, t_ids[:, 1 + k : 1 + k + cur_T, :])
            probs = t_probs[:, 1 + k : 1 + k + cur_T, :]
            kl_per_pos = F.kl_div(logp_k, probs, reduction="none").sum(dim=-1)
            target = t_ids[:, 1 + k : 1 + k + cur_T, 0]
            ce_per_pos = F.nll_loss(logp.reshape(-1, logp.size(-1)), target.reshape(-1), reduction="none").view_as(kl_per_pos)
            if token_mask is not None:
                m = token_mask[:, 1 + k : 1 + k + cur_T].to(kl_per_pos.dtype)
                denom = m.sum()
                if float(denom.item()) >= 1.0:
                    kl_loss = (kl_per_pos * m).sum() / denom
                    ce_loss = (ce_per_pos * m).sum() / denom
                else:
                    kl_loss = kl_per_pos.mean()
                    ce_loss = ce_per_pos.mean()
            else:
                kl_loss = kl_per_pos.mean()
                ce_loss = ce_per_pos.mean()
            kl_losses.append(kl_loss)
            ce_losses.append(ce_loss)
        kl = torch.stack(kl_losses).mean()
        ce = torch.stack(ce_losses).mean()
        return kl_weight * kl + (1.0 - kl_weight) * ce, kl.detach(), ce.detach()

    # Load Warm-start GGUF — keep student master weights in FP32 for AMP (autocast BF16)
    # so lr=1.5e-4..1.5e-5 AdamW updates never underflow BF16 precision (~6.7 GiB total).
    t0 = time.time()
    print(f"[Warmstart] Loading {args.warmstart} ...")
    gguf_kvs, gguf_tensors, gguf_align = read_gguf_v3(args.warmstart)
    student_dtype = torch.float32 if vram_gb >= 65 else torch.bfloat16
    student = Gemma4MtpStudent(vocab=262144).to(device="cuda", dtype=student_dtype)
    student.load_from_gguf_tensors(gguf_tensors)
    if args.freeze_output_scales:
        student.output_norm.weight.requires_grad_(False)
        for blk in student.blocks:
            blk.layer_output_scale.requires_grad_(False)
        print("[Warmstart] Froze output_norm & blk.*.layer_output_scale (stochastic calibration protection)")
    print(f"[Warmstart] Loaded {len(gguf_tensors)} tensors ({student_dtype}) in {time.time() - t0:.1f}s")

    # Load Frozen Teacher
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or None
    t0 = time.time()
    print(f"[Teacher] Loading {args.teacher_id} ...")
    tok = AutoTokenizer.from_pretrained(args.teacher_id, token=hf_token)
    extra_load_kw: dict[str, Any] = {}
    has_pt27_props = hasattr(torch.cuda.get_device_properties(0), "memory_clock_rate")
    if args.experts_impl:
        extra_load_kw["experts_implementation"] = args.experts_impl
    elif not has_pt27_props:
        # Work around transformers 5.x moe._cuda_strategy requiring PyTorch 2.7+ device properties
        # (batched_mm copies expert weights per token*top_k and OOMs on T=1024 prefill; eager uses ~50 MiB)
        extra_load_kw["experts_implementation"] = "eager"
    print(f"[Teacher] torch={torch.__version__} | native_grouped_mm_ready={has_pt27_props} | experts_impl={extra_load_kw.get('experts_implementation', 'auto(grouped_mm)')}")
    if vram_gb >= 65 and not args.force_4bit:
        # transformers 5.x prefers `dtype`, fall back to `torch_dtype` for older versions
        try:
            teacher = AutoModelForCausalLM.from_pretrained(
                args.teacher_id, dtype=torch.bfloat16, device_map="cuda", token=hf_token, **extra_load_kw
            )
        except TypeError:
            teacher = AutoModelForCausalLM.from_pretrained(
                args.teacher_id, torch_dtype=torch.bfloat16, device_map="cuda", token=hf_token, **extra_load_kw
            )
    else:
        from transformers import BitsAndBytesConfig

        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4")
        teacher = AutoModelForCausalLM.from_pretrained(
            args.teacher_id, quantization_config=bnb, device_map="cuda", token=hf_token, **extra_load_kw
        )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    fwd_params = inspect.signature(teacher.forward).parameters
    cache_kw = "cache" if "cache" in fwd_params else "past_key_values"
    print(
        f"[Teacher] Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.1f} GiB | "
        f"cache_kw={cache_kw}"
    )

    # Build Dataset (either Stage-A on-policy JSONL or legacy HF off-policy streaming)
    def render_messages(msgs):
        norm = normalize_messages(msgs)
        if not norm:
            return ""
        return tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=False, enable_thinking=False)

    # Helper to compute exact assistant-prediction mask for Gemma 4 non-thinking turns.
    # IMPORTANT: teacher target `t_ids[:, j]` at position `j` predicts token `j + 1`,
    # so `pred_mask[0, j] = True` iff token `j + 1` is an assistant response token (incl. `<turn|>`).
    assist_start_thought_ids = tok.encode("<|turn>model\n<|channel>thought\n<channel|>", add_special_tokens=False)
    assist_start_plain_ids = tok.encode("<|turn>model\n", add_special_tokens=False)
    turn_end_ids = tok.encode("<turn|>", add_special_tokens=False)

    def build_assistant_pred_mask(id_list: list[int], prompt_len: int | None = None):
        n = len(id_list)
        tok_is_asst = torch.zeros(n, dtype=torch.bool)
        if prompt_len is not None and 0 < prompt_len < n:
            tok_is_asst[prompt_len:] = True
            # Exclude trailing newline after `<turn|>` if present at the very end
            if turn_end_ids and n >= len(turn_end_ids) + 1:
                le = len(turn_end_ids)
                if id_list[n - le - 1 : n - 1] == turn_end_ids:
                    tok_is_asst[n - 1] = False
        else:
            if not assist_start_plain_ids or not turn_end_ids:
                tok_is_asst[:] = True
            else:
                lt = len(assist_start_thought_ids)
                lp = len(assist_start_plain_ids)
                le = len(turn_end_ids)
                i = 0
                in_asst = False
                while i < n:
                    if not in_asst and lt > 0 and i + lt <= n and id_list[i : i + lt] == assist_start_thought_ids:
                        i += lt
                        in_asst = True
                        continue
                    if not in_asst and i + lp <= n and id_list[i : i + lp] == assist_start_plain_ids:
                        i += lp
                        in_asst = True
                        continue
                    if in_asst and i + le <= n and id_list[i : i + le] == turn_end_ids:
                        tok_is_asst[i : i + le] = True  # Include <turn|> stop prediction
                        i += le
                        in_asst = False
                        continue
                    if in_asst:
                        tok_is_asst[i] = True
                    i += 1
        pred_mask = torch.zeros((1, n), dtype=torch.bool)
        if n > 1:
            pred_mask[0, :-1] = tok_is_asst[1:]
        if int(pred_mask.sum().item()) < 8:
            pred_mask[:, :-1] = True
        return pred_mask

    t0 = time.time()
    use_asst_mask = bool(args.assistant_only_loss or args.onpolicy_jsonl)
    ko_rp_valid: list[tuple[Any, Any]] = []
    other_valid: list[tuple[Any, Any]] = []
    counts = {"ko_rp": 0, "ko_gen": 0, "en": 0}

    if args.onpolicy_jsonl:
        if not os.path.exists(args.onpolicy_jsonl):
            raise FileNotFoundError(f"--onpolicy-jsonl not found: {args.onpolicy_jsonl}")
        n_onpol = 0
        with open(args.onpolicy_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                source = str(rec.get("source") or "ko_rp")
                prompt_text = rec.get("prompt_text")
                prompt_tok_ids = rec.get("prompt_token_ids")
                resp_text = rec.get("response_text")
                if (prompt_tok_ids or prompt_text) and resp_text:
                    p_ids = list(prompt_tok_ids) if isinstance(prompt_tok_ids, list) and prompt_tok_ids else tok(prompt_text, add_special_tokens=False)["input_ids"]
                    r_ids = tok(resp_text + "<turn|>\n", add_special_tokens=False)["input_ids"]
                    if len(r_ids) < max(16, args.unroll_k + 4):
                        continue
                    # Preserve full response tail when total length exceeds seq_len!
                    max_p = max(32, seq_len - len(r_ids))
                    if len(p_ids) > max_p:
                        p_ids = p_ids[:16] + p_ids[-(max_p - 16) :]
                    full_ids = (p_ids + r_ids)[:seq_len]
                    p_len = min(len(p_ids), len(full_ids))
                    ids_t = torch.tensor([full_ids], dtype=torch.long)
                    mask_t = build_assistant_pred_mask(full_ids, prompt_len=p_len) if use_asst_mask else None
                else:
                    msgs = rec.get("messages") or []
                    rendered = render_messages(msgs)
                    if not rendered:
                        continue
                    ids_t = tok(rendered, truncation=True, max_length=seq_len, add_special_tokens=False, return_tensors="pt")["input_ids"]
                    mask_t = build_assistant_pred_mask(ids_t[0].tolist()) if use_asst_mask else None
                if ids_t.shape[1] < max(48, args.unroll_k + 8):
                    continue
                if source.startswith("ko_rp"):
                    ko_rp_valid.append((ids_t, mask_t))
                    counts["ko_rp"] += 1
                elif source.startswith("ko"):
                    other_valid.append((ids_t, mask_t))
                    counts["ko_gen"] += 1
                else:
                    other_valid.append((ids_t, mask_t))
                    counts["en"] += 1
                n_onpol += 1
        print(f"[Data] Loaded {n_onpol} on-policy trajectories from {args.onpolicy_jsonl} (assistant_only_loss={use_asst_mask})")
    else:
        samples: list[tuple[str, str]] = []
        if args.custom_jsonl and os.path.exists(args.custom_jsonl):
            custom_cnt = 0
            with open(args.custom_jsonl, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue
                    msgs = e.get("messages") or (e.get("payload") or {}).get("messages")
                    rendered = render_messages(msgs) if msgs else ""
                    if rendered:
                        for _ in range(max(1, args.custom_repeat)):
                            samples.append(("ko_rp_custom", rendered))
                        custom_cnt += 1
            print(f"[Data] Loaded {custom_cnt} custom Korean RP samples (x{max(1, args.custom_repeat)})")

        scale = max(0.05, args.data_scale)
        for tag, src_list in [("ko_rp", KO_RP_SOURCES), ("ko_gen", KO_GENERAL_SOURCES)]:
            for ds_id, cfg_name, split, base_limit, fmt in src_list:
                limit = max(1, int(round(base_limit * scale)))
                try:
                    ds = load_dataset(ds_id, cfg_name, split=split, streaming=True)
                    cnt = 0
                    for row in ds:
                        rendered = render_messages(extract_msgs_from_row(row, fmt))
                        if rendered:
                            samples.append((tag, rendered))
                            cnt += 1
                        if cnt >= limit:
                            break
                    print(f"[Data] Loaded {cnt:4d} from {ds_id} ({cfg_name})")
                except Exception as ex:
                    print(f"[Data] Skipping {ds_id} ({cfg_name}): {ex}")

        ko_count = sum(1 for tag, _ in samples if tag.startswith("ko"))
        en_target = max(int(round(400 * scale)), ko_count // 4)
        try:
            ds_en = load_dataset("HuggingFaceH4/ultrachat_200k", "default", split="train_sft", streaming=True)
            cnt = 0
            for row in ds_en:
                rendered = render_messages(row.get("messages") or [])
                if rendered:
                    samples.append(("en_replay", rendered))
                    cnt += 1
                if cnt >= en_target:
                    break
            print(f"[Data] Loaded {cnt:4d} from HuggingFaceH4/ultrachat_200k (English replay)")
        except Exception as ex:
            print(f"[Data] Skipping English replay: {ex}")

        for source, text in samples:
            lang = source.split("_", 1)[0]
            if not text or (lang == "ko" and not any("가" <= ch <= "힣" for ch in text)):
                continue
            ids = tok(text, truncation=True, max_length=seq_len, add_special_tokens=False, return_tensors="pt")["input_ids"]
            if ids.shape[1] < max(48, args.unroll_k + 8):
                continue
            mask_t = build_assistant_pred_mask(ids[0].tolist()) if use_asst_mask else None
            if source.startswith("ko_rp"):
                ko_rp_valid.append((ids, mask_t))
                counts["ko_rp"] += 1
            elif lang == "ko":
                other_valid.append((ids, mask_t))
                counts["ko_gen"] += 1
            else:
                other_valid.append((ids, mask_t))
                counts["en"] += 1

    total_ko = counts["ko_rp"] + counts["ko_gen"]
    total = total_ko + counts["en"]
    if total_ko == 0:
        raise RuntimeError("No valid Korean samples after tokenization.")
    rng = random.Random(args.seed)
    rng.shuffle(ko_rp_valid)
    n_val = min(args.val_samples, max(1, len(ko_rp_valid) // 10))
    val_samples = ko_rp_valid[:n_val]
    train_samples = ko_rp_valid[n_val:] + other_valid
    rng.shuffle(train_samples)
    print(
        f"[Data] Ready in {time.time() - t0:.1f}s | ko_rp={counts['ko_rp']}, ko_gen={counts['ko_gen']}, "
        f"en={counts['en']} (KO={100.0 * total_ko / total:.1f}%) | "
        f"train={len(train_samples)}, ko_rp_val={len(val_samples)}"
    )

    @torch.no_grad()
    def extract_teacher_targets(input_ids):
        weight = teacher.get_input_embeddings().weight
        emb_scaled = F.embedding(input_ids, weight) * math.sqrt(2816)
        taps = []
        handle = teacher.get_output_embeddings().register_forward_pre_hook(lambda module, hook_args: taps.append(hook_args[0]))
        cache = DynamicCache()
        try:
            out = teacher(input_ids=input_ids, use_cache=True, **{cache_kw: cache})
        finally:
            handle.remove()
        if len(taps) != 1 or taps[0].shape != emb_scaled.shape:
            raise RuntimeError("Expected one post-norm teacher tap per input position")

        def shared_kv(layer_idx: int, heads: int, hd: int):
            if hasattr(cache, "layers"):
                layer = cache.layers[layer_idx]
                k, v = layer.keys, layer.values
            else:
                k, v = cache[layer_idx][:2]
            if k.shape != v.shape or k.shape != (input_ids.size(0), heads, input_ids.size(1), hd):
                raise RuntimeError(f"Unexpected L{layer_idx} KV shape: {k.shape}, {v.shape}")
            return k.transpose(1, 2), v.transpose(1, 2)

        vals, ids = torch.topk(out.logits.float(), args.top_k_kl, dim=-1, sorted=True)
        return emb_scaled, taps[0], shared_kv(28, 8, 256), shared_kv(29, 2, 512), ids, vals.softmax(-1)

    @torch.no_grad()
    def evaluate_draft_acc(label: str) -> dict[str, Any]:
        was_training = student.training
        student.eval()
        device = student.pre_proj.weight.device
        top1_hits = [0] * args.unroll_k
        top5_hits = [0] * args.unroll_k
        totals = [0] * args.unroll_k
        for inp_cpu, mask_cpu in val_samples:
            inp = inp_cpu.to(device)
            mask_d = mask_cpu.to(device) if mask_cpu is not None else None
            emb_s, tap, kv28, kv29, t_ids, _ = extract_teacher_targets(inp)
            T = tap.shape[1]
            if T <= args.unroll_k + 1:
                continue
            swa = make_causal_mask(T - 1, student.blocks[0].window, device)
            glob = make_causal_mask(T - 1, 0, device)
            cur_tap = tap[:, :-1]
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for k in range(args.unroll_k):
                    cur_T = T - 1 - k
                    cur_emb = emb_s[:, 1 + k : 1 + k + cur_T]
                    logits, next_tap = student.forward_step(
                        cur_emb,
                        cur_tap,
                        tuple(x[:, :cur_T] for x in kv28),
                        tuple(x[:, :cur_T] for x in kv29),
                        swa[..., :cur_T, :cur_T],
                        glob[..., :cur_T, :cur_T],
                        pos_offset=1 if fixed_rope else (1 + k),
                    )
                    cur_tap = next_tap[:, :-1]
                    target = t_ids[:, 1 + k : 1 + k + cur_T, 0]
                    top5 = torch.topk(logits.float(), 5, dim=-1).indices
                    hit1 = (top5[..., 0] == target)
                    hit5 = (top5 == target.unsqueeze(-1)).any(dim=-1)
                    if mask_d is not None:
                        mk = mask_d[:, 1 + k : 1 + k + cur_T]
                        if int(mk.sum().item()) > 0:
                            top1_hits[k] += int((hit1 & mk).sum().item())
                            top5_hits[k] += int((hit5 & mk).sum().item())
                            totals[k] += int(mk.sum().item())
                            continue
                    top1_hits[k] += int(hit1.sum().item())
                    top5_hits[k] += int(hit5.sum().item())
                    totals[k] += int(target.numel())
        top1_rates = [top1_hits[k] / max(1, totals[k]) for k in range(args.unroll_k)]
        top5_rates = [top5_hits[k] / max(1, totals[k]) for k in range(args.unroll_k)]
        # Expected greedy accepted draft tokens (independence approx: sum_k prod_{j<=k} acc_j)
        e_accept = 0.0
        prod = 1.0
        for r in top1_rates:
            prod *= r
            e_accept += prod
        parts = [f"d{k+1}:{100.0*top1_rates[k]:.1f}%/{100.0*top5_rates[k]:.1f}%" for k in range(args.unroll_k)]
        print(f"[Val {label} ({len(val_samples)} KO-RP)] " + " | ".join(parts) + f" | E[acc]={e_accept:.3f}")
        if was_training:
            student.train()
        return {"label": label, "top1": top1_rates, "top5": top5_rates, "e_accept": e_accept}

    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    ckpt_path = os.path.join(args.out_dir, "student_ckpt_unroll.pt")
    best_q4_path = os.path.join(args.out_dir, "gemma-4-26B-A4B-ko-mtp-best-Q4_0.gguf")
    final_q4_path = os.path.join(args.out_dir, "gemma-4-26B-A4B-ko-mtp-Q4_0.gguf")
    final_f16_path = os.path.join(args.out_dir, "gemma-4-26B-A4B-ko-mtp-F16.gguf")

    def log_metric(entry: dict[str, Any]) -> None:
        entry["ts"] = round(time.time(), 2)
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(json.dumps(entry, ensure_ascii=False) + "\n")

    if args.eval_only:
        res = evaluate_draft_acc("eval_only")
        log_metric({"event": "eval_only", **res})
        return

    total_opt_steps = math.ceil(max_steps / args.grad_accum)
    trainable_params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=args.lr * 0.1)
    plan = (max_steps, args.grad_accum, args.unroll_k, fixed_rope)
    micro_step = 0
    opt_step = 0
    best_e_accept = -1.0
    best_tensors_fp32 = None

    if os.path.exists(ckpt_path) and not args.no_resume:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        micro_step, opt_step = ck["micro_step"], ck["opt_step"]
        if (
            ck["plan"] != plan
            or not 0 <= opt_step <= total_opt_steps
            or micro_step != min(opt_step * args.grad_accum, max_steps)
            or ck["sched"]["last_epoch"] != opt_step
        ):
            raise RuntimeError(f"Checkpoint {ckpt_path} does not match current plan {plan}")
        student.load_state_dict(ck["student"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best_e_accept = float(ck.get("best_e_accept", -1.0))
        del ck
        print(f"[Resume] microbatch {micro_step}/{max_steps}, opt {opt_step}/{total_opt_steps}, best_e_accept={best_e_accept:.3f}")

    base_val = evaluate_draft_acc(f"step={micro_step}")
    log_metric({"event": "val", "micro_step": micro_step, "opt_step": opt_step, **base_val})
    if best_e_accept < 0:
        best_e_accept = base_val["e_accept"]

    student.train()
    device = student.pre_proj.weight.device
    train_t0 = time.time()
    running_loss = running_kl = running_ce = 0.0
    running_n = 0

    while micro_step < max_steps:
        group_size = min(args.grad_accum, max_steps - micro_step)
        opt.zero_grad(set_to_none=True)
        for _ in range(group_size):
            inp_cpu, mask_cpu = train_samples[micro_step % len(train_samples)]
            inp = inp_cpu.to(device)
            mask_d = mask_cpu.to(device) if mask_cpu is not None else None
            targets = extract_teacher_targets(inp)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, kl, ce = unrolled_loss(
                    student,
                    *targets,
                    args.unroll_k,
                    fixed_rope=fixed_rope,
                    token_mask=mask_d,
                    kl_weight=args.kl_weight,
                )
            (loss / group_size).backward()
            running_loss += float(loss.item())
            running_kl += float(kl.item())
            running_ce += float(ce.item())
            running_n += 1
            micro_step += 1
            if micro_step % args.log_every == 0:
                elapsed = time.time() - train_t0
                rate = micro_step / max(1e-6, elapsed)
                eta_min = (max_steps - micro_step) / max(1e-6, rate) / 60.0
                avg_l = running_loss / running_n
                avg_k = running_kl / running_n
                avg_c = running_ce / running_n
                print(
                    f"[Train] step {micro_step:4d}/{max_steps} | loss={avg_l:.4f} (kl={avg_k:.4f}, ce={avg_c:.4f}) | "
                    f"lr={sched.get_last_lr()[0]:.2e} | {rate:.2f} step/s | ETA {eta_min:.1f}m"
                )
                log_metric(
                    {
                        "event": "train",
                        "micro_step": micro_step,
                        "opt_step": opt_step,
                        "loss": round(avg_l, 5),
                        "kl": round(avg_k, 5),
                        "ce": round(avg_c, 5),
                        "lr": sched.get_last_lr()[0],
                    }
                )
                running_loss = running_kl = running_ce = 0.0
                running_n = 0

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        opt_step += 1

        if micro_step // save_every > (micro_step - group_size) // save_every or micro_step == max_steps:
            val_res = evaluate_draft_acc(f"step={micro_step}")
            log_metric({"event": "val", "micro_step": micro_step, "opt_step": opt_step, **val_res})
            if val_res["e_accept"] > best_e_accept:
                best_e_accept = val_res["e_accept"]
                best_tensors_fp32 = student.dump_to_gguf_tensors(gguf_tensors)
                write_gguf_v3(best_q4_path, gguf_kvs, best_tensors_fp32, quant_mode="q4_0", align=gguf_align)
                print(
                    f"[Best] New best E[acc]={best_e_accept:.3f} -> exported {best_q4_path} "
                    f"({os.path.getsize(best_q4_path)/1024**2:.1f} MiB)"
                )
            torch.save(
                {
                    "micro_step": micro_step,
                    "opt_step": opt_step,
                    "plan": plan,
                    "best_e_accept": best_e_accept,
                    "student": student.state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                },
                ckpt_path,
            )
            print(f"[Ckpt] Saved {ckpt_path} at step {micro_step}/{max_steps} (opt {opt_step}/{total_opt_steps})")

    trained_tensors = student.dump_to_gguf_tensors(gguf_tensors)
    write_gguf_v3(final_q4_path, gguf_kvs, trained_tensors, quant_mode="q4_0", align=gguf_align)
    print(f"[Export] Q4_0 GGUF: {final_q4_path} ({os.path.getsize(final_q4_path)/1024**2:.1f} MiB)")
    if not args.skip_f16:
        write_gguf_v3(final_f16_path, gguf_kvs, trained_tensors, quant_mode="f16", align=gguf_align)
        print(f"[Export] F16  GGUF: {final_f16_path} ({os.path.getsize(final_f16_path)/1024**2:.1f} MiB)")
    if args.wise_ft_alphas:
        soup_src = best_tensors_fp32 if best_tensors_fp32 is not None else trained_tensors
        soup_tag = "best" if best_tensors_fp32 is not None else "final"
        for tok_a in args.wise_ft_alphas.split(","):
            tok_a = tok_a.strip()
            if not tok_a:
                continue
            alpha = float(tok_a)
            if not (0.0 < alpha < 1.0):
                continue
            blended = {}
            for k, (dims, orig_t, arr_new) in soup_src.items():
                _, _, arr_base = gguf_tensors[k]
                if k.endswith("layer_output_scale.weight") or k == "output_norm.weight":
                    blended[k] = (dims, orig_t, arr_base.copy())
                else:
                    blended[k] = (dims, orig_t, ((1.0 - alpha) * arr_base + alpha * arr_new).astype(np.float32))
            soup_path = os.path.join(args.out_dir, f"gemma-4-26B-A4B-ko-mtp-wiseft-a{int(round(alpha*100)):02d}-Q4_0.gguf")
            write_gguf_v3(soup_path, gguf_kvs, blended, quant_mode="q4_0", align=gguf_align)
            print(f"[Export] WiSE-FT ({soup_tag}) alpha={alpha:.2f}: {soup_path} ({os.path.getsize(soup_path)/1024**2:.1f} MiB)")
    print(f"[Done] Total training time: {(time.time() - train_t0)/60.0:.1f} min | Best E[acc]={best_e_accept:.3f}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="g4x Gemma 4 26B-A4B Korean RP/Chat MTP Drafter Distillation")
    p.add_argument("--warmstart", required=True, help="Path to warm-start gemma4-assistant GGUF (fresh-astra.gguf)")
    p.add_argument("--out-dir", default="./g4x_ko_mtp_out", help="Output directory for checkpoints, metrics, and GGUFs")
    p.add_argument("--teacher-id", default="google/gemma-4-26B-A4B-it", help="HuggingFace teacher model ID")
    p.add_argument("--hf-token", default="", help="Optional HuggingFace token (defaults to HF_TOKEN env)")
    p.add_argument("--seq-len", type=int, default=None, help="Max token length (default: 1024 on >=65GB, 512 otherwise)")
    p.add_argument("--max-steps", type=int, default=None, help="Total microbatches (default: 4000 on >=75GB)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation microbatches per optimizer update")
    p.add_argument("--save-every", type=int, default=None, help="Checkpoint & validation interval in microbatches")
    p.add_argument("--log-every", type=int, default=50, help="Training log interval in microbatches")
    p.add_argument("--unroll-k", type=int, default=4, help="Unrolled draft depth K")
    p.add_argument("--top-k-kl", type=int, default=64, help="Top-K logits for teacher KL divergence")
    p.add_argument("--lr", type=float, default=1.5e-4, help="AdamW peak learning rate")
    p.add_argument("--val-samples", type=int, default=32, help="Held-out Korean RP validation sample count")
    p.add_argument("--custom-jsonl", default="", help="Optional custom Korean RP JSONL ({\"messages\":[...]})")
    p.add_argument("--custom-repeat", type=int, default=3, help="Upsample weight for custom JSONL")
    p.add_argument("--onpolicy-jsonl", default="", help="Stage-A on-policy JSONL from generate_onpolicy_ko_rp.py (v2)")
    p.add_argument("--assistant-only-loss", action="store_true", help="Mask KL/CE & val strictly on assistant response tokens")
    p.add_argument("--freeze-output-scales", action="store_true", help="Freeze output_norm & blk.*.layer_output_scale for stochastic calibration")
    p.add_argument("--kl-weight", type=float, default=0.7, help="KL weight in (kl_weight*KL + (1-kl_weight)*CE); e.g. 0.85 for v2")
    p.add_argument("--wise-ft-alphas", default="", help="Comma-separated WiSE-FT blend alphas vs warmstart (e.g. 0.35,0.55,0.75)")
    p.add_argument("--data-scale", type=float, default=1.0, help="Scale factor for dataset limits (e.g. 0.1 for smoke test)")
    p.add_argument("--seed", type=int, default=42, help="Random seed for validation split & shuffle")
    p.add_argument("--incremental-rope", action="store_true", help="Use pos0+k instead of runtime-aligned fixed pos0")
    p.add_argument("--force-4bit", action="store_true", help="Force 4-bit NF4 teacher even on >=65GB GPUs")
    p.add_argument("--experts-impl", default="", help="Override transformers MoE experts_implementation (e.g. batched_mm, eager)")
    p.add_argument("--skip-f16", action="store_true", help="Skip F16 GGUF export (keep Q4_0 only)")
    p.add_argument("--no-resume", action="store_true", help="Ignore existing student_ckpt_unroll.pt")
    p.add_argument("--eval-only", action="store_true", help="Run baseline Korean RP validation only and exit")
    return p.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
