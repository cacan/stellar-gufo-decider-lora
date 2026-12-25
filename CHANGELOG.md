# Changelog

All notable changes to `gufo-systemone-lora` (`stellar-decider`) are documented here.

## v3.0.0 — 2026-12-25 (`GUFO v0.44.0+` / `v0.45.0`)

### Added
- **`models/stellar-decider-v3-qwen4-35b-a3b-f16.gguf`** (`61.27 MB`, SHA-256 `6138594c2729d36ffab159f3468042b1a5bc8b0b79e2d4e148efe59e1815bcba`): wider-layer `r=32`, `alpha=64` LoRA (`191` modules / `382` F16 tensors) including **`lm_head` -> `output.weight`** (GUFO PR `#2213`).
- **`models/gguf_verify_v3.json`**: sanitized verification manifest (`ok: true`, `0` unexpected, `0` non-finite).
- **`training/train_stellar_decider_v3.py`** and **`training/verify_gguf_lora_v044.py`** (including `STELLAR_SMOKE_EXPORT_ONLY=1` dry-run support before full training).
- **`bridge/calibration.v3.example.json`**: held-out temperature calibration for recommended `scale: 0.25`.

- **Verified Wins vs `v2` (`GUFO v0.45.0`, AMD Strix Halo Radeon 8060S):**
  - **Diverse 300 (`300/300` valid, `--multi-question`, `scale: 0.25`):**
    - Combined accuracy: `83.50%` -> **`86.67%` (`+3.17 pts`)**
    - `noul` accuracy: `75.67%` -> **`83.00%` (`+7.33 pts`)**
    - `noul` Brier score: `0.1880` -> **`0.1324` (`-29.6%`)**
    - Score MAE: `0.3274` -> **`0.3031`** (`0.2860` with `s1.00` temps; **`0.2784`** at `scale: 0.35`, beating base JSON Schema `0.320`)
    - Latency `p50`: `290.8 ms` -> **`275.5–292.1 ms`** (`-39%` vs base JSON Schema `442 ms`)
  - **Unseen Knowledge & Reasoning 200 (`0%` training overlap):**
    - `v3`: **`91.37%` (`180/197`)** vs `v2` `89.95%` (`+1.42 pts`) and `Decider 4B` `80.50%` (`+10.87 pts`) — `BoolQ 100.0%`, `ARC-Challenge 98.0%`, `TruthfulQA 93.75%`, `MMLU 73.47%`.
  - **Core thesis:** The same `v3` training script (`train_stellar_decider_v3.py`) lets you fine-tune additional lightweight specialist LoRAs on your own labeled cases and serve them side by side on one resident `Qwen4-35B-A3B` server.

### Compatibility
- **`v3` requires GUFO `v0.44.0+`** (tested on `v0.45.0`) because it adapts `output.weight` (`#2213`).
- **`v2` (`10.64 MiB`, `160` tensors)** remains bundled in `models/` for older GUFO `v0.42.0–v0.43.0` servers.

## v2.0.0 — 2026-12-19 (`GUFO v0.42.0+`)

- Initial public release with `models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf` (`10.64 MiB`, `r=16`, `80` dense trunk modules / `160` F16 tensors), zero-dependency `/v1/systemone` bridge, multi-question GBNF packing, and `TRAINING.md`.
