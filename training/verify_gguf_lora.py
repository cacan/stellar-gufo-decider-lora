#!/usr/bin/env python3
"""Verify exported GUFO-compatible Qwen4-35B-A3B LoRA GGUF file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gguf
import numpy as np

GGUF_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf")
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/content/out/gguf_verify.json")


def get_kv(reader: gguf.GGUFReader, key: str):
    if key not in reader.fields:
        return None
    f = reader.fields[key]
    val = f.parts[f.data[0]]
    if hasattr(val, "tobytes") and f.types and f.types[0] == gguf.GGUFValueType.STRING:
        return bytes(val).decode("utf-8")
    if len(val) == 1:
        item = val[0]
        return item.item() if hasattr(item, "item") else item
    return val.tolist() if hasattr(val, "tolist") else list(val)


def main() -> int:
    if not GGUF_PATH.is_file():
        print(f"[FAIL] GGUF file not found: {GGUF_PATH}", file=sys.stderr)
        return 1

    reader = gguf.GGUFReader(str(GGUF_PATH))
    arch = get_kv(reader, "general.architecture")
    adapter_type = get_kv(reader, "adapter.type")
    alpha = get_kv(reader, "adapter.lora.alpha")

    names = [t.name for t in reader.tensors]
    attn_out = [n for n in names if ".attn_output.weight.lora_" in n]
    ssm_out = [n for n in names if ".ssm_out.weight.lora_" in n]
    shexp_down = [n for n in names if ".ffn_down_shexp.weight.lora_" in n]
    bad = [n for n in names if n not in attn_out and n not in ssm_out and n not in shexp_down]

    non_finite: list[str] = []
    for t in reader.tensors:
        arr = np.asarray(t.data)
        if arr.dtype == np.uint8:
            continue
        if not np.isfinite(arr.astype(np.float32)).all():
            non_finite.append(t.name)

    report = {
        "gguf_path": str(GGUF_PATH),
        "file_size_bytes": GGUF_PATH.stat().st_size,
        "general.architecture": arch,
        "adapter.type": adapter_type,
        "adapter.lora.alpha": float(alpha) if alpha is not None else None,
        "tensor_counts": {
            "total": len(names),
            "attn_output": len(attn_out),
            "ssm_out": len(ssm_out),
            "ffn_down_shexp": len(shexp_down),
            "unexpected": len(bad),
        },
        "unexpected_sample": bad[:10],
        "non_finite_tensors": non_finite[:10],
    }

    errors: list[str] = []
    if arch != "qwen4exp":
        errors.append(f"general.architecture expected 'qwen4exp', got {arch!r}")
    if adapter_type != "lora":
        errors.append(f"adapter.type expected 'lora', got {adapter_type!r}")
    if alpha is None or abs(float(alpha) - 32.0) > 1e-4:
        errors.append(f"adapter.lora.alpha expected 32.0, got {alpha!r}")
    if len(names) != 160:
        errors.append(f"expected 160 tensors (80x A/B), got {len(names)}")
    if len(attn_out) != 20 or len(ssm_out) != 60 or len(shexp_down) != 80:
        errors.append(f"expected 20/60/80 tensors, got {len(attn_out)}/{len(ssm_out)}/{len(shexp_down)}")
    if bad:
        errors.append(f"unexpected tensors found: {bad[:5]}")
    if non_finite:
        errors.append(f"non-finite tensors found: {non_finite[:5]}")

    report["ok"] = len(errors) == 0
    report["errors"] = errors
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
