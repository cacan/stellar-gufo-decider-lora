#!/usr/bin/env python3
"""Fit per-primitive temperature scaling on held-out calib.jsonl via GUFO.

Evaluates a GUFO LoRA adapter on ``calib.jsonl`` (strictly separate from both
``train.jsonl`` and ``eval.jsonl``), tracks top-20 candidate coverage per
primitive, fits temperatures ``T_choice``, ``T_noul``, and ``T_score`` on
``[0.2, 5.0]`` minimizing NLL (coarse grid + golden-section search), and
writes ``calibration.json`` compatible with ``gufo_systemone_bridge.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

POC_DIR = Path(__file__).resolve().parent
if str(POC_DIR) not in sys.path:
    sys.path.insert(0, str(POC_DIR))

from gufo_systemone_bridge import (  # noqa: E402
    DEFAULT_ADAPTER_NAME,
    DEFAULT_GUFO_URL,
    DEFAULT_MODEL,
    DEFAULT_TOP_LOGPROBS,
    BridgeError,
    CandidateLogprobMissingError,
    GufoSystemOneBridge,
    extract_candidate_logprobs,
    softmax_scaled,
)


def mean_nll(samples: list[tuple[list[float], int]], temperature: float) -> float:
    """Compute mean negative log-likelihood for candidate logprob vectors."""
    if not samples:
        return 0.0
    total = 0.0
    for lps, tgt_idx in samples:
        probs = softmax_scaled(lps, temperature=temperature)
        p = max(probs[tgt_idx], 1e-12)
        total -= math.log(p)
    return total / len(samples)


def fit_temperature(
    samples: list[tuple[list[float], int]],
    *,
    lo: float = 0.2,
    hi: float = 5.0,
    grid_steps: int = 49,
    refine_iters: int = 24,
) -> dict[str, Any]:
    """Fit scalar temperature minimizing NLL via coarse grid + golden section."""
    if not samples:
        return {"temperature": 1.0, "n": 0, "nll_before": None, "nll_after": None}

    nll_before = mean_nll(samples, 1.0)
    grid = [lo + (hi - lo) * i / max(1, grid_steps - 1) for i in range(grid_steps)]
    best_idx = min(range(len(grid)), key=lambda i: mean_nll(samples, grid[i]))

    a = grid[max(0, best_idx - 1)]
    b = grid[min(len(grid) - 1, best_idx + 1)]
    phi = (math.sqrt(5.0) - 1.0) / 2.0

    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = mean_nll(samples, c)
    fd = mean_nll(samples, d)
    for _ in range(refine_iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = mean_nll(samples, c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = mean_nll(samples, d)

    t_opt = round((a + b) / 2.0, 4)
    nll_after = mean_nll(samples, t_opt)
    return {
        "temperature": t_opt,
        "n": len(samples),
        "nll_before": round(nll_before, 5),
        "nll_after": round(nll_after, 5),
    }


def fit_noul_platt(
    samples: list[tuple[list[float], int]],
    *,
    t_lo: float = 0.2,
    t_hi: float = 5.0,
    b_lo: float = -3.0,
    b_hi: float = 3.0,
) -> dict[str, Any]:
    """Fit joint (temperature, bias) minimizing binary NLL for noul samples.

    Each sample is ``([lp_Y, lp_N], target_idx)`` where ``target_idx == 0`` is True.
    """
    if not samples:
        return {"temperature": 1.0, "noul_bias": 0.0, "n": 0, "nll_before": None, "nll_after": None}

    def _nll(temp: float, bias: float) -> float:
        total = 0.0
        for lps, tgt_idx in samples:
            # lps = [lp_true, lp_false]
            logit = (lps[0] - lps[1]) / temp + bias
            if logit >= 0:
                p_true = 1.0 / (1.0 + math.exp(-logit))
            else:
                z = math.exp(logit)
                p_true = z / (1.0 + z)
            p = p_true if tgt_idx == 0 else (1.0 - p_true)
            total -= math.log(max(p, 1e-12))
        return total / len(samples)

    nll_before = _nll(1.0, 0.0)
    best_t, best_b = 1.0, 0.0
    best_loss = nll_before
    for ti in range(25):
        t = t_lo + (t_hi - t_lo) * ti / 24.0
        for bi in range(25):
            b = b_lo + (b_hi - b_lo) * bi / 24.0
            loss = _nll(t, b)
            if loss < best_loss:
                best_loss, best_t, best_b = loss, t, b

    step_t, step_b = (t_hi - t_lo) / 24.0, (b_hi - b_lo) / 24.0
    for _ in range(12):
        improved = False
        for dt, db in ((-step_t, 0), (step_t, 0), (0, -step_b), (0, step_b)):
            nt = max(t_lo, min(t_hi, best_t + dt))
            nb = max(b_lo, min(b_hi, best_b + db))
            loss = _nll(nt, nb)
            if loss < best_loss:
                best_loss, best_t, best_b = loss, nt, nb
                improved = True
        if not improved:
            step_t *= 0.5
            step_b *= 0.5

    return {
        "temperature": round(best_t, 4),
        "noul_bias": round(best_b, 4),
        "n": len(samples),
        "nll_before": round(nll_before, 5),
        "nll_after": round(best_loss, 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit per-primitive temperatures on calib.jsonl via GUFO.")
    parser.add_argument("--gufo-url", default=os.environ.get("GUFO_URL", DEFAULT_GUFO_URL))
    parser.add_argument("--model", default=os.environ.get("GUFO_MODEL", DEFAULT_MODEL))
    parser.add_argument("--adapter-name", default=os.environ.get("GUFO_ADAPTER_NAME", DEFAULT_ADAPTER_NAME))
    parser.add_argument("--adapter-id", type=int, default=None)
    parser.add_argument("--adapter-scale", type=float, default=float(os.environ.get("GUFO_ADAPTER_SCALE", "1.0")))
    parser.add_argument("--top-logprobs", type=int, default=DEFAULT_TOP_LOGPROBS)
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    bridge = GufoSystemOneBridge(
        gufo_url=args.gufo_url,
        model=args.model,
        adapter_name=args.adapter_name,
        adapter_id=args.adapter_id,
        adapter_scale=args.adapter_scale,
        top_logprobs=args.top_logprobs,
        timeout=args.timeout,
    )
    adapter_id = bridge.resolve_adapter_id()

    rows = [json.loads(ln) for ln in args.calib.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]

    samples_by_kind: dict[str, list[tuple[list[float], int]]] = defaultdict(list)
    total_by_kind: dict[str, int] = defaultdict(int)
    missing_by_kind: dict[str, int] = defaultdict(int)
    other_err = 0

    for idx, rec in enumerate(rows, start=1):
        kind = str(rec["kind"]).strip().lower()
        total_by_kind[kind] += 1
        messages = rec["messages"][:-1]
        cand_tokens = list(rec["candidate_tokens"])
        target_tok = str(rec["target_token"])
        tgt_idx = cand_tokens.index(target_tok)
        try:
            gufo_resp = bridge._call_gufo_single_token(messages, adapter_id)
            cand_lps = extract_candidate_logprobs(gufo_resp, cand_tokens)
            samples_by_kind[kind].append((cand_lps, tgt_idx))
        except CandidateLogprobMissingError:
            missing_by_kind[kind] += 1
        except BridgeError:
            other_err += 1
        if idx % 50 == 0 or idx == len(rows):
            covered = sum(len(v) for v in samples_by_kind.values())
            missing = sum(missing_by_kind.values())
            print(f"[{idx}/{len(rows)}] covered={covered} missing_lp={missing} other_err={other_err}", flush=True)

    temperatures: dict[str, float] = {}
    stats: dict[str, Any] = {}
    for kind in ("choice", "noul", "score"):
        fit = fit_temperature(samples_by_kind[kind])
        fit["total"] = total_by_kind[kind]
        fit["missing_top20"] = missing_by_kind[kind]
        fit["coverage"] = round(fit["n"] / total_by_kind[kind], 4) if total_by_kind[kind] else 0.0
        temperatures[kind] = fit["temperature"]
        stats[kind] = fit

    payload = {
        "model": args.model,
        "adapter_name": args.adapter_name,
        "adapter_id": adapter_id,
        "adapter_scale": args.adapter_scale,
        "calib_file": args.calib.name,
        "temperatures": temperatures,
        "stats": stats,
        "other_errors": other_err,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
