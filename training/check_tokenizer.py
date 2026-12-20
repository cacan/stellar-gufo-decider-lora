#!/usr/bin/env python3
"""Verify Qwen4-35B-A3B tokenizer-compat candidate tokens and chat template."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

BASE_MODEL = "Qwen/Qwen4-35B-A3B"
SUBFOLDER = "tokenizer-compat"
CANDIDATES = (
    [chr(ord("A") + i) for i in range(26)]
    + [str(i) for i in range(10)]
    + ["Y", "N"]
)


def main() -> int:
    try:
        from huggingface_hub import model_info
    except ImportError:
        model_info = None  # type: ignore[assignment]

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        print(f"ERROR: transformers not installed: {exc}", file=sys.stderr)
        return 2

    commit_sha: str | None = None
    if model_info is not None:
        try:
            info = model_info(BASE_MODEL)
            commit_sha = info.sha
        except Exception as exc:
            print(f"WARN: could not fetch HF model_info for {BASE_MODEL}: {exc}", file=sys.stderr)

    print(f"Loading tokenizer {BASE_MODEL} (subfolder={SUBFOLDER})...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder=SUBFOLDER)

    seen: dict[str, dict[str, Any]] = {}
    multi_token: list[str] = []
    for tok in CANDIDATES:
        if tok in seen:
            continue
        ids = tokenizer.encode(tok, add_special_tokens=False)
        ok = len(ids) == 1
        if not ok:
            multi_token.append(tok)
        seen[tok] = {
            "token_ids": ids,
            "single_token": ok,
            "decoded": [tokenizer.decode([tid]) for tid in ids],
        }

    messages = [
        {"role": "system", "content": "You are a System 1 typed-decision classifier. Output exactly one token."},
        {
            "role": "user",
            "content": "State:\nSample state.\n\nQuestion (choice): Pick one.\nOptions:\nA: first\nB: second\n\nAnswer with a single token:",
        },
    ]
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
        enable_thinking_supported = True
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
        enable_thinking_supported = False

    rendered_no_empty_think = rendered.replace("<think></think>", "")
    thinking_markers = [m for m in ("<think>", "<|think|>", "<|channel") if m in rendered_no_empty_think]
    has_closed_empty_think = "<think></think>" in rendered

    report = {
        "base_model": BASE_MODEL,
        "subfolder": SUBFOLDER,
        "commit_sha": commit_sha,
        "vocab_size": len(tokenizer),
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "enable_thinking_supported": enable_thinking_supported,
        "has_closed_empty_think": has_closed_empty_think,
        "thinking_markers_in_prompt": thinking_markers,
        "rendered_prompt_tail": rendered[-160:],
        "all_candidates_single_token": len(multi_token) == 0,
        "multi_token_candidates": multi_token,
        "candidates": seen,
    }

    out_path = Path(__file__).resolve().parent / "tokenizer_check.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(f"commit_sha={commit_sha}")
    print(f"all_candidates_single_token={report['all_candidates_single_token']}")
    print(f"thinking_markers_in_prompt={thinking_markers}")

    if multi_token:
        print(f"ERROR: multi-token candidates found: {multi_token}", file=sys.stderr)
        return 1
    if thinking_markers:
        print(f"ERROR: thinking markers found in rendered prompt: {thinking_markers}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
