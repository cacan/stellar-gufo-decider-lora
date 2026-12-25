#!/usr/bin/env python3
"""Verify exported Qwen4-35B-A3B LoRA GGUF matches GUFO v0.44.0 (191 modules = 382 tensors incl. output.weight)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader

ALLOWED_PATTERNS = {
    "attn_q": re.compile(r"^blk\.\d+\.attn_q\.weight\.lora_[ab]$"),
    "attn_k": re.compile(r"^blk\.\d+\.attn_k\.weight\.lora_[ab]$"),
    "attn_v": re.compile(r"^blk\.\d+\.attn_v\.weight\.lora_[ab]$"),
    "attn_output": re.compile(r"^blk\.\d+\.attn_output\.weight\.lora_[ab]$"),
    "ssm_out": re.compile(r"^blk\.\d+\.ssm_out\.weight\.lora_[ab]$"),
    "ffn_gate_shexp": re.compile(r"^blk\.\d+\.ffn_gate_shexp\.weight\.lora_[ab]$"),
    "ffn_up_shexp": re.compile(r"^blk\.\d+\.ffn_up_shexp\.weight\.lora_[ab]$"),
    "ffn_down_shexp": re.compile(r"^blk\.\d+\.ffn_down_shexp\.weight\.lora_[ab]$"),
    "output_weight": re.compile(r"^output\.weight\.lora_[ab]$"),
}


def get_kv(reader: GGUFReader, key: str):
    field = reader.fields.get(key)
    if field is None:
        return None
    parts = [field.parts[idx] for idx in field.data]
    if len(parts) == 1:
        val = parts[0]
        if hasattr(val, "tobytes") and val.dtype == np.uint8:
            return val.tobytes().decode("utf-8", errors="replace")
        return val.item() if getattr(val, "size", 0) == 1 else val.tolist()
    return [p.item() if getattr(p, "size", 0) == 1 else p.tolist() for p in parts]


def main() -> int:
    if len(sys.argv) < 3:
        print("Usage: verify_gguf_lora_v044.py <gguf_path> <out_json> [expected_alpha]", file=sys.stderr)
        return 2
    gguf_path = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    expected_alpha = float(sys.argv[3]) if len(sys.argv) > 3 else 64.0

    reader = GGUFReader(str(gguf_path), "r")
    arch = get_kv(reader, "general.architecture")
    adapter_type = get_kv(reader, "adapter.type")
    alpha = get_kv(reader, "adapter.lora.alpha")

    counts = {k: 0 for k in ALLOWED_PATTERNS}
    counts["unexpected"] = 0
    unexpected_sample = []
    non_finite = []

    for t in reader.tensors:
        name = t.name
        matched = False
        for k, rx in ALLOWED_PATTERNS.items():
            if rx.match(name):
                counts[k] += 1
                matched = True
                break
        if not matched:
            counts["unexpected"] += 1
            if len(unexpected_sample) < 10:
                unexpected_sample.append(name)
        arr = np.asarray(t.data)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            non_finite.append(name)

    counts["total"] = len(reader.tensors)
    errors = []
    if arch != "qwen4exp":
        errors.append(f"arch={arch!r} != 'qwen4exp'")
    if adapter_type != "lora":
        errors.append(f"adapter.type={adapter_type!r} != 'lora'")
    if alpha is None or abs(float(alpha) - expected_alpha) > 1e-4:
        errors.append(f"alpha={alpha!r} != {expected_alpha}")
    if counts["unexpected"] != 0:
        errors.append(f"unexpected tensors: {unexpected_sample}")
    if non_finite:
        errors.append(f"non-finite tensors: {non_finite[:10]}")
    expected_counts = {
        "total": 382,
        "attn_q": 20,
        "attn_k": 20,
        "attn_v": 20,
        "attn_output": 20,
        "ssm_out": 60,
        "ffn_gate_shexp": 80,
        "ffn_up_shexp": 80,
        "ffn_down_shexp": 80,
        "output_weight": 2,
    }
    for k, exp in expected_counts.items():
        if counts[k] != exp:
            errors.append(f"{k}={counts[k]} != {exp}")

    report = {
        "gguf_path": str(gguf_path),
        "file_size_bytes": gguf_path.stat().st_size,
        "general.architecture": arch,
        "adapter.type": adapter_type,
        "adapter.lora.alpha": float(alpha) if alpha is not None else None,
        "tensor_counts": counts,
        "unexpected_sample": unexpected_sample,
        "non_finite_tensors": non_finite,
        "ok": len(errors) == 0,
        "errors": errors,
    }
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
