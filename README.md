<p align="center">
  <img src="assets/banner.png" alt="GUFO SystemOne LoRA: no second base model (11–61 MB F16 LoRA), 35B Qwen4 knowledge in ~251–292 ms on AMD Strix Halo" width="1280">
</p>

<p align="center">
  <strong>One resident <code>Qwen4-35B-A3B</code> model on AMD Strix Halo + GUFO.</strong><br>
  Zero extra base VRAM. 35B world knowledge. Fast calibrated <code>/v1/systemone</code> decisions.
</p>

<p align="center"><img src="https://img.shields.io/badge/v3_LoRA-61.27_MB_F16-75E0C0?style=flat-square&amp;labelColor=14232C" alt="v3 LoRA: 61.27 MB F16"> <img src="https://img.shields.io/badge/v2_LoRA-10.64_MiB_F16-75E0C0?style=flat-square&amp;labelColor=14232C" alt="v2 LoRA: 10.64 MiB F16"> <img src="https://img.shields.io/badge/Unseen_200-91.37%25-75E0C0?style=flat-square&amp;labelColor=14232C" alt="Unseen 200: 91.37%"> <img src="https://img.shields.io/badge/p50_latency-~271_ms-75E0C0?style=flat-square&amp;labelColor=14232C" alt="p50 Latency: ~271 ms"> <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-75E0C0?style=flat-square&amp;labelColor=14232C" alt="License: MIT"></a></p>

<p align="center">
  <a href="#why-gufo--per-request-lora">Why</a> ·
  <a href="#architecture--request-flow">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#configuration-reference">Config</a> ·
  <a href="#system-one-api--drop-in-jev-compatibility">API</a> ·
  <a href="#measured-benchmarks-amd-strix-halo-radeon-8060s--gfx1151">Benchmarks</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="https://stellar-insights.com/resources/fine-tune-qwen4-35b-a3b-gufo-lora/">Field Report</a> ·
  <a href="https://local-ai-bench.stellar-insights.com/system1">Live Leaderboard</a> ·
  <a href="TRAINING.md">Training Guide</a> ·
  <a href="#credits">Credits</a>
</p>

---

Turn an already-running **GUFO** server on **AMD Strix Halo** into a fast **System 1 typed-decision engine** using a lightweight F16 LoRA sidecar plus a **zero-dependency Python bridge** that translates GUFO's `top_logprobs` into calibrated System One JSON probabilities.

Two adapters are bundled:
- **`stellar-decider-v3` (Recommended, GUFO `v0.44.0+` / `v0.45.0`):** **`61.27 MB` F16** (`r=32`, `alpha=64`, `191` modules / `382` tensors including `output.weight` from PR `#2213`).
- **`stellar-decider-v2` (Legacy, GUFO `v0.42.0–v0.43.0`):** **`10.64 MiB` F16** (`r=16`, `alpha=32`, `80` dense-only trunk modules / `160` tensors).

> **Core thesis:** The whole point is **saving memory and specializing per domain**. Instead of wasting gigabytes of unified memory / VRAM keeping separate specialist models loaded side by side, **GUFO + per-request LoRA + a strong underlying model (currently `Qwen4-35B-A3B`)** lets one capable resident backbone handle chat, coding, and any number of tiny (`11–61 MB`) specialist LoRAs trained on your own cases — with **no second base model** — and the exact same pattern carries forward as stronger base models arrive.

> **Full engineering write-up:** Read the complete walkthrough, failure log, and decision matrix in the published [Qwen4-35B-A3B GUFO LoRA Field Report](https://stellar-insights.com/resources/fine-tune-qwen4-35b-a3b-gufo-lora/).

---

## Why GUFO + Per-Request LoRA?

### Two Core Goals
If you already keep a strong model resident on a Strix Halo box via GUFO (currently `Qwen4-35B-A3B`) for chat, coding, or rewriting, running separate 4B–9B specialist services wastes unified memory and forces a tradeoff between memory and intelligence. **GUFO + per-request LoRA + a strong underlying model** solves **both** at once (`"lora": [{"id": N, "scale": S}]`):

1. **Save VRAM / Unified Memory:** Instead of keeping a separate **`Decider 4B` (`Qwen3.5 4B Q4_K_S`, ~2.7–3.5 GiB with 16K context)** loaded alongside your main model, you attach a **`61.27 MB` (`v3`) or `10.64 MiB` (`v2`) F16 LoRA sidecar** to your already-resident `Qwen4-35B-A3B` server — **no second base model**.
2. **Broader 35B World Knowledge & Reasoning:** A **35B-A3B** backbone knows vastly more across law, medicine, economics, science, engineering, and myth-resistance than a **4B** specialist model. On our **0% training-overlap** `Unseen Knowledge & Reasoning 200` benchmark, **`v3`** outperformed `Decider 4B` by **`+21.75 pts` on `TruthfulQA`**, **`+13.47 pts` on `MMLU` (law/med/econ)**, **`+6.00 pts` on `BoolQ` (`100.00%`)**, **`+2.00 pts` on `ARC-Challenge` (`98.00%`)**, and **`+10.87 pts` overall** (`91.37%` vs `80.50%`).

### Simultaneous Multi-LoRA Per-Request Serving
GUFO can keep **multiple LoRA adapters loaded simultaneously at default `scale: 0`** and select which adapter to activate **per request** using `"lora": [{"id": N, "scale": S}]`. Regular chat, coding, and agent requests pay zero LoRA overhead and stay untouched.

Because each LoRA sidecar is only **`11–61 MB`** on disk and shares the **same resident `Qwen4-35B-A3B` backbone**, this repository bundles the general-purpose **`stellar-decider-v3`** (for GUFO `v0.44+`) and **`stellar-decider-v2`** (for GUFO `v0.42–v0.43`). Using the included training guide ([TRAINING.md](TRAINING.md)), you can train and serve as many **field-specific / niche LoRA heads** side by side as you need — for example:
- **Legal / compliance / policy review** rubrics (`legal-rubric-de`)
- **Finance / billing / fraud triage** classifiers (`fraud-triage-en`)
- **Editorial / multilingual meaning QA** (`editorial-qa-hr`)
- **Moderation & safety** scoring heads

---

## Key Highlights

- **`11–61 MB` adapter overhead (no second base model)** (reuses resident `Qwen4-35B-A3B-UD-Q4_K_XL` — `33.75 GiB` on disk)
- **Simultaneous multi-LoRA serving** (swap adapters per request with `"lora": [{"id": N, "scale": S}]`)
- **Stronger `v3` decision quality** (**`91.37%` on `Unseen 200`**, **`86.67%` Combined / `83.00%` Noul / `0.1324` Brier** on `Diverse 300`, **`+10.87 pts` vs `Decider 4B`**)
- **Faster than `Decider 4B` at every concurrency level** on `Diverse 300` (`v3`: **`87.69s` vs `131.00s` at `c=1`**, **`58.04s` vs `103.30s` at `c=4`** — **`15.506` dec/s**; `v2`: **`67.96s` / `52.24s`** — **`17.229` dec/s**)
- **Zero-overlap intelligence advantage** (**`+21.75 pts`** on `TruthfulQA`, **`+13.47 pts`** on `MMLU` law/med/econ, **`+16.83 pts`** on `MMLU-Pro`)
- **Full calibrated probability distributions** for `choice`, `noul`, and `score`
- **Strict fail-closed safety** (HTTP `502` if a candidate token drops out of GUFO's `top_logprobs=20` window — never silently substitutes `0.0`)
- **Zero-dependency Python bridge** (stdlib only — no `pip install`, Docker optional)

---

## Architecture & Request Flow

```text
Caller (App / Agent / Benchmark)
        │  POST /v1/systemone  (state + choice/noul/score questions)
        ▼
gufo_systemone_bridge.py  (zero-dependency stdlib Python)
        │  1) Resolves LoRA adapter ID dynamically from GET /lora-adapters
        │  2) Packs K questions with \n-separated tokens + GBNF grammar
        │  3) Sends 1x POST /v1/chat/completions (max_tokens = 2K-1,
        │     logprobs=true, top_logprobs=20, reasoning_effort="none",
        │     lora=[{"id": N, "scale": S}])
        │  4) Applies held-out temperature scaling (+ optional Platt noul_bias)
        ▼
GUFO Server on AMD Strix Halo  (resident Qwen4-35B-A3B + 11–61 MB F16 LoRAs)
```

> **Note:** Docker is **purely optional**. The bridge uses **Python stdlib only** (`urllib`, `http.server`, `json`, `math`, `threading`) — no `pip install` needed.

---

## Repository Layout

```text
stellar-gufo-decider-lora/
├── models/
│   ├── stellar-decider-v3-qwen4-35b-a3b-f16.gguf   # Recommended 61.27 MB F16 LoRA (382 tensors, GUFO v0.44+)
│   ├── gguf_verify_v3.json                         # v3 GGUF verification manifest (ok: true)
│   ├── stellar-decider-v2-qwen4-35b-a3b-f16.gguf   # Legacy 10.64 MiB F16 LoRA (160 tensors, GUFO v0.42–v0.43)
│   └── gguf_verify.json                            # v2 GGUF verification manifest (ok: true)
├── bridge/
│   ├── gufo_systemone_bridge.py                    # Zero-dependency /v1/systemone HTTP bridge
│   ├── prompt_format.py                            # Single-Q & \n-separated multi-Q + GBNF builder
│   ├── calibrate_temperatures.py                   # Held-out temperature & Platt noul_bias fitter
│   ├── calibration.v3.example.json                 # Calibration file for v3 (scale=0.25)
│   └── calibration.example.json                    # Calibration file for v2 (scale=0.75)
├── training/
│   ├── check_tokenizer.py                          # tokenizer-compat & zero-merge invariant check
│   ├── train_stellar_decider_v3.py                 # v3 191-module + output.weight LoRA trainer
│   ├── verify_gguf_lora_v044.py                    # v3 GGUF tensor/alpha verifier (incl. output.weight)
│   ├── train_stellar_decider_lora.py               # v2 80-module dense-only LoRA trainer
│   └── verify_gguf_lora.py                         # v2 GGUF tensor/alpha verifier
├── tests/
│   └── test_bridge.py                              # Unit tests (prompting, multi-Q, fail-closed)
├── assets/
│   ├── banner.png                                  # README hero banner (1280×440)
│   └── social-preview.png                          # GitHub Social preview card (1280×640)
├── CHANGELOG.md                                    # Release notes & v2 → v3 comparison
├── Dockerfile                                      # Optional env-configured container
├── AGENT_SETUP_PROMPT.md                           # Copy-paste prompts for coding agents
├── TRAINING.md                                     # Full LoRA training & calibration guide
└── README.md
```

---

## Prerequisites

- **Hardware:** AMD Strix Halo (Ryzen AI Max+ 395 / Radeon 8060S, `gfx1151`, unified memory) — or any host running GUFO with `Qwen4-35B-A3B`.
- **Inference Server:** [GUFO](https://github.com/gufo-org/gufo) build with **per-request LoRA adapter support** (`GET /lora-adapters`, `"lora": [{"id": N, "scale": S}]` on `POST /v1/chat/completions`), `logprobs: true` (`top_logprobs <= 20`), `reasoning_effort: "none"`, and GBNF `grammar` support.
- **Base Model:** `Qwen4-35B-A3B` GGUF (tested with `UD-Q4_K_XL` on ROCm/HIP).
- **Bridge Runtime:** Python `3.10+` (zero third-party packages). Docker optional.
- **Training (optional, if training your own LoRA):** `>= 75 GiB` VRAM GPU (e.g. RTX PRO 6000 Blackwell 96 GB / A100 80 GB / H100), `transformers`, `peft`, `accelerate`, `datasets`, `gguf`, and `llama.cpp/convert_lora_to_gguf.py`. See [TRAINING.md](TRAINING.md).

---

## Quick Start

### Option A — Let Your AI Agent Set It Up (Recommended)

Copy and paste this prompt into your coding agent (Codex, Claude Code, Antigravity, Cursor, etc.) inside the cloned repo:

```text
Read AGENT_SETUP_PROMPT.md and follow "Prompt 1 — Full Setup & End-to-End Verification" step by step.
Verify the bundled LoRA SHA-256, confirm GUFO exposes per-request LoRA support with Qwen4-35B-A3B at default scale: 0, run pytest tests/test_bridge.py -v, start bridge/gufo_systemone_bridge.py with --multi-question --max-in-flight 1, and run the 3-question /v1/systemone smoke test. Do not restart an active GUFO server without asking me first.
```

See [AGENT_SETUP_PROMPT.md](AGENT_SETUP_PROMPT.md) for the full standalone prompt and a second prompt for training **field-specific / niche LoRA heads**.

### Option B — Manual Step-by-Step Setup on AMD Strix Halo

#### Step 1 — Check Strix Halo Memory & GUFO Capabilities
- Allocate at least **64 GB** unified memory to your Radeon 8060S (`gfx1151`) GPU (**96–128 GB** system RAM recommended so `Qwen4-35B-A3B-UD-Q4_K_XL` + KV cache stay resident without swapping).
- Verify your GUFO build supports `GET /lora-adapters`, per-request `"lora": [{"id": N, "scale": S}]`, `logprobs: true` (`top_logprobs <= 20`), `reasoning_effort: "none"`, and GBNF `grammar`.

#### Step 2 — Place the Bundled LoRA Sidecar
Keep your existing `Qwen4-35B-A3B-UD-Q4_K_XL` GGUF shards in your GUFO models directory, and copy your chosen F16 LoRA sidecar to your GUFO LoRA folder:

- **`v3` (Recommended for GUFO `v0.44.0+` / `v0.45.0`):** `models/stellar-decider-v3-qwen4-35b-a3b-f16.gguf` (`61,271,456` bytes, `382` F16 tensors incl. `output.weight`)
  - **SHA-256:** `6138594c2729d36ffab159f3468042b1a5bc8b0b79e2d4e148efe59e1815bcba`
  - **Verification report:** `models/gguf_verify_v3.json`
- **`v2` (Legacy for GUFO `v0.42.0–v0.43.0`):** `models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf` (`11,153,280` bytes, `160` F16 tensors)
  - **SHA-256:** `61fa92b9aedf6478f26808d7980e27843b8e4877e7748e8e9e501fbc1186832f`
  - **Verification report:** `models/gguf_verify.json`

#### Step 3 — Start GUFO with the Adapter at Default `scale: 0`
Register `stellar-decider-v3-qwen4-35b-a3b-f16.gguf` (or `v2` on GUFO `v0.42–v0.43`) in GUFO's LoRA list with default **`scale: 0`** so your regular chat/coding requests are untouched. Confirm it is loaded:

```bash
curl http://127.0.0.1:8080/lora-adapters
```
*(Replace `http://127.0.0.1:8080` with your GUFO host/port if different.)*

#### Step 4 — Start the Zero-Dependency Bridge
```bash
git clone <repo-url>
cd stellar-gufo-decider-lora

python bridge/gufo_systemone_bridge.py \
  --gufo-url http://127.0.0.1:8080 \
  --model qwen4-35b-a3b \
  --adapter-name stellar-decider-v3-qwen4-35b-a3b-f16.gguf \
  --adapter-scale 0.25 \
  --calibration-file bridge/calibration.v3.example.json \
  --multi-question \
  --max-in-flight 1 \
  --port 8096
```
*(For **10-option choice suites** like `MMLU-Pro` / `SuperGPQA`, use `--adapter-scale 0.50` so all 10 candidate letters remain inside GUFO's `top_logprobs=20` window. For legacy `v2` on GUFO `v0.42–v0.43`, use `--adapter-name stellar-decider-v2-qwen4-35b-a3b-f16.gguf --adapter-scale 0.75 --calibration-file bridge/calibration.example.json`.)*

*(Optional Docker alternative:)*
```bash
docker build -t gufo-systemone-bridge .
docker run --rm -p 8096:8096 \
  -e GUFO_URL=http://host.docker.internal:8080 \
  -e GUFO_ADAPTER_NAME=stellar-decider-v3-qwen4-35b-a3b-f16.gguf \
  -e GUFO_ADAPTER_SCALE=0.25 \
  gufo-systemone-bridge
```

#### Step 5 — Smoke-Test `/health` and `POST /v1/systemone`
```bash
curl http://127.0.0.1:8096/health

curl -s http://127.0.0.1:8096/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "state": "The customer received the wrong shoe size two weeks late and sees two charges on the card.",
    "questions": {
      "team": {
        "type": "choice",
        "instructions": "Which team should handle the primary issue?",
        "criteria": {
          "returns": "Exchanges, refunds, wrong or damaged items",
          "shipping": "Delivery status, delays, or lost packages",
          "billing": "Charges, invoices, or payment problems"
        }
      },
      "urgent": {
        "type": "noul",
        "instructions": "Does this require urgent human attention?"
      },
      "severity": {
        "type": "score",
        "instructions": "How severe is the customer impact?",
        "criteria": ["low", "medium", "high"]
      }
    }
  }'
```

#### Step 6 — (Optional) Calibrate & Point Existing Clients
```bash
python bridge/calibrate_temperatures.py \
  --gufo-url http://127.0.0.1:8080 \
  --adapter-name stellar-decider-v3-qwen4-35b-a3b-f16.gguf \
  --adapter-scale 0.25 \
  --calib path/to/calib.jsonl \
  --out calibration.json
```
Point any existing JEV / `Decider` / `Kev` / `Laya` client at `http://127.0.0.1:8096/v1/systemone`.

---

## Configuration Reference

Every bridge parameter is dynamic and can be set via CLI flag or environment variable:

| Env Var | CLI Flag | Default | Description |
| --- | --- | --- | --- |
| `GUFO_URL` | `--gufo-url` | `http://127.0.0.1:8080` | Base URL of your GUFO server |
| `GUFO_MODEL` | `--model` | `qwen4-35b-a3b` | Model ID served by GUFO |
| `GUFO_ADAPTER_NAME` | `--adapter-name` | `stellar-decider-v2-qwen4-35b-a3b-f16.gguf` | Adapter filename (`stellar-decider-v3-qwen4-35b-a3b-f16.gguf` recommended on GUFO `v0.44+`) |
| `GUFO_ADAPTER_SCALE` | `--adapter-scale` | `1.0` | Recommended: `0.25` for `v3` (`0.50` for 10-option suites); `0.75` for `v2` |
| `CALIBRATION_FILE` | `--calibration-file` | `None` | `bridge/calibration.v3.example.json` (`v3`) or `bridge/calibration.example.json` (`v2`) |
| `MAX_IN_FLIGHT` | `--max-in-flight` | `1` | Max concurrent requests forwarded to GUFO (`1` for lowest p50, `2–4` for peak batch RPS) |
| `BRIDGE_HOST` | `--host` | `127.0.0.1` | Bind address (`0.0.0.0` in Docker) |
| `PORT` / `BRIDGE_PORT` | `--port` | `8096` | Listening port of the bridge |

---

## System One API & Drop-In JEV Compatibility

### Example Response (Calibrated Probabilities)
```json
{
  "model": "qwen4-35b-a3b",
  "answers": {
    "team": {
      "type": "choice",
      "choice": "returns",
      "probabilities": {
        "returns": 0.956914,
        "shipping": 0.009791,
        "billing": 0.033295
      }
    },
    "urgent": {
      "type": "noul",
      "noul": 0.989418
    },
    "severity": {
      "type": "score",
      "score": 1.578171,
      "probabilities": {
        "0": 0.0011,
        "1": 0.419628,
        "2": 0.579271
      }
    }
  },
  "usage": {
    "input_tokens": 229,
    "output_tokens": 0
  }
}
```

### Typed-Decision Primitives
- **`choice` (categorical):** returns the argmax label **and** normalized probabilities across every option summing to `1.0` (up to `20` options).
- **`noul` (binary probability):** returns a continuous probability for `true` in `[0.0, 1.0]` instead of a brittle boolean — tune thresholds per workflow (`0.30` for fraud triage, `0.85` for auto-escalation).
- **`score` (ordered rubric):** returns the continuous expected value $\sum_i i \cdot p_i$ **and** the full probability distribution over every 0-indexed rubric level.

### API Parity vs JEV / `Decider 4B`

| Feature | JEV / `Decider 4B` | `GUFO LoRA + Bridge` |
| --- | :---: | :---: |
| `POST /v1/systemone` request/response | ✅ | ✅ |
| `choice` label + full `probabilities` map (sums to `1.0`) | ✅ | ✅ |
| `noul` continuous probability `[0.0, 1.0]` | ✅ | ✅ |
| `score` expected value + per-level `probabilities` map | ✅ | ✅ |
| Multiple questions in **1 call** | ✅ *(max 8 on Decider 4B)* | ✅ *(`--multi-question`, max 16 default)* |
| Extra VRAM Over Resident GUFO | Separate `~2.7–3.5 GiB` model | **`~61 MB` (`v3`) / `~11 MB` (`v2`)** |
| Max `choice` options | `255` | `20` *(GUFO `top_logprobs <= 20`)* |
| Concurrent throughput scaling (`c=4`) | `1.27×` (`103.30s`) | **`1.51×` `v3` (`58.04s`)** / **`1.30×` `v2` (`52.24s`)** |

---

## What's New in `v3` — Key Wins vs `v2` & `Decider 4B`

**`stellar-decider-v3`** (`models/stellar-decider-v3-qwen4-35b-a3b-f16.gguf`, `61.27 MB`, `r=32`, `alpha=64`, **`191` modules / `382` F16 tensors**) upgrades `v2` to take advantage of **GUFO `v0.44.0+` / `v0.45.0`** (`output.weight` LoRA from PR `#2213` + wider `attn_q/k/v` and `ffn_gate/up_shexp` trunk projections). See [CHANGELOG.md](CHANGELOG.md) for full details.

- **vs `stellar-decider-v2` (`10.64 MiB`, `80` modules, `GUFO v0.42.0+`):** **`+3.17 pts` Combined** (`86.67%` vs `83.50%`), **`+7.33 pts` `noul`** (`83.00%` vs `75.67%`), **`-29.6%` Brier** (`0.1324` vs `0.1880`), **`-15.0%` Score MAE** (`0.2784` at `0.35` vs `0.3274`), **`+1.42 pts` on `Unseen 200`** (`91.37%` vs `89.95%`), and faster `p50` (`275.5 ms` vs `290.8 ms`).
- **vs `Decider 4B` (`Qwen3.5 4B Q4_K_S`, dedicated ~2.7–3.5 GiB service):** **`+10.87 pts` on `Unseen 200`** (`91.37%` vs `80.50%`, including `BoolQ 100.0%` and `ARC-Challenge 98.0%`), **`-25%` to `-31%` Score MAE** on `Diverse 300`, and **`-29%` lower `p50` latency** (`275.5 ms` vs `385.8 ms`) with **no second base model**.
- **Built for custom domain fine-tuning:** the point of this architecture is that you can train additional lightweight `v3`-style LoRAs on **your own labeled cases** (fraud, compliance, editorial QA, routing) and serve them per request alongside chat/coding on the same resident `Qwen4-35B-A3B` server.
- **Compatibility:** **`v3` requires GUFO `v0.44.0+`** (tested on `v0.45.0`). **`v2` stays bundled** for GUFO `v0.42.0–v0.43.0`.

> **Recommended `v3` settings:** `"scale": 0.25` with [`bridge/calibration.v3.example.json`](bridge/calibration.v3.example.json) (`300/300`, `86.67%` Combined, `0.1324` Brier). Use `"scale": 0.35` if you prefer the lowest Score MAE (`0.2784`) and highest Choice (`91.33%`). Below `0.25`, `top_logprobs=20` drops begin (`0.20`: `299/300`, `0.15`: `296/300`).

---

## Measured Benchmarks (AMD Strix Halo, Radeon 8060S / `gfx1151`)

> [!NOTE]
> **Live Interactive Leaderboard:** Compare **`Stellar Decider v2 · Qwen4-35B-A3B LoRA (UD-Q4_K_XL · GUFO · Multi-Q)`** side-by-side against **80 System One profiles** (including `Decider 4B`, `Gemini Decision 1`, `Qwen4-35B-A3B JSON Schema`, and more) on **[Local AI Bench — System1 Bench](https://local-ai-bench.stellar-insights.com/system1)**.

All benchmark tables below compare **`Decider 4B`** vs **`stellar-decider-v2`** (`10.64 MiB`, `GUFO v0.42–v0.43`) vs **`stellar-decider-v3`** (`61.27 MB`, `GUFO v0.45.0`).

*Legend: 🏆 Winner · ⭐ Sweet spot / Recommended · 🟢 Best metric · ⚡ Lowest latency · 🤝 Tie*

### 1. Model, Footprint & VRAM Comparison

| Component | Baseline: `Decider 4B` | `GUFO Qwen4 LoRA v2` | **`GUFO Qwen4 LoRA v3` ⭐** |
| --- | --- | --- | --- |
| **Underlying Model** | `Qwen3.5 4B Q4_K_S` (dedicated service) | `Qwen4-35B-A3B-UD-Q4_K_XL` (resident) | `Qwen4-35B-A3B-UD-Q4_K_XL` (resident) |
| **GUFO Version** | — *(separate native GPU service)* | `v0.42.0+` | **`v0.44.0+`** *(tested `v0.45.0`)* |
| **LoRA Modules / Tensors** | — | `80` trunk / `160` F16 (`r=16, α=32`) | 🟢 **`191` (`+output.weight`) / `382` F16 (`r=32, α=64`)** |
| **Context Window** | `16,384` tokens | 🟢 **`125,000` tokens** (shared) | 🟢 **`125,000` tokens** (shared) |
| **On-Disk Adapter Weight** | `~2.7 GiB` separate model | 🟢 **`10.64 MiB`** (`11,153,280` B) | **`61.27 MB`** (`61,271,456` B) |
| **Extra VRAM Over GUFO** | `~2.7–3.5 GiB` *(+ 16K KV cache)* | 🏆 🟢 **`~11 MB`** *(no second model)* | 🏆 **`~61 MB`** *(no second model)* |
| **Recommended Scale** | — | `0.75` (`calibration.example.json`) | **`0.25`** (`0.50` for 10-opt suites) |
| **Max Questions / Call** | `8` | 🟢 **`16` default** | 🟢 **`16` default** |
| **Max `choice` Options** | `255` | `20` *(GUFO `top_logprobs<=20`)* | `20` *(GUFO `top_logprobs<=20`)* |

### 2. Unseen Knowledge & Reasoning 200 (**0% Training Overlap**)

Four public datasets with **zero overlap** with `v2` training (`50` cases each, verified `overlap_with_v2_train=0`):
- `truthfulqa/truthful_qa` (`multiple_choice`, `mc1_targets` — myth resistance & truthfulness)
- `cais/mmlu` (`professional_law` + `professional_medicine` + `econometrics` — specialist knowledge)
- `allenai/ai2_arc` (`ARC-Challenge`, `test` — hard science reasoning)
- `google/boolq` (`validation`, balanced 25/25 `noul` — reading comprehension)

| Suite | `Decider 4B` (`Q4_K_S`) | **`v2` (`#5`, `11 MB`)** | **`v3` (`#13 @ 0.25`, `61 MB`)** | Delta (`v3 − Decider 4B`) |
| --- | ---: | ---: | ---: | ---: |
| **`TruthfulQA` (`MC1`)** *(50)* | `72.00%` *(36/50)* | 🟢 **`93.88%`** *(46/49)* | **`93.75%`** *(45/48)* | 🏆 **`+21.75 pts`** |
| **`MMLU` (`law / med / econ`)** *(50)* | `60.00%` *(30/50)* | 🟢 **`76.00%`** *(38/50)* | **`73.47%`** *(36/49)* | 🏆 **`+13.47 pts`** |
| **`ARC-Challenge`** *(50)* | `96.00%` *(48/50)* | `96.00%` *(48/50)* | 🟢 **`98.00%`** *(49/50)* | 🏆 **`+2.00 pts`** |
| **`BoolQ` (`noul`)** *(50)* | `94.00%` *(47/50)* | `94.00%` *(47/50)* | 🟢 **`100.00%`** *(50/50)* | 🏆 **`+6.00 pts`** |
| **OVERALL** *(200)* | `80.50%` *(161/200)* | `89.95%` *(179/199)* | 🟢 **`91.37%`** *(180/197)* | 🏆 **`+10.87 pts`** |

### 3. Modern Generalist 200 (`200` cases, `400` decisions: `225 choice`, `75 noul`, `100 score`)

Four modern public benchmarks (`50` cases each, test items held out from training):
- `TIGER-Lab/MMLU-Pro` (`10`-option domain knowledge)
- `m-a-p/SuperGPQA` (`10`-option graduate science/engineering)
- `allenai/reward-bench-2` (`4`-option best-response selection)
- `LocalLLaMA/typed-decisions` (`5`-question System One cases)

| Suite | `Decider 4B` (`Q4_K_S`) | **`v2` `multi-Q` (`11 MB`)** | **`v3` `multi-Q` (`61 MB`, `s=0.50`)** | Delta (`v3 − Decider 4B`) |
| --- | ---: | ---: | ---: | ---: |
| **`MMLU-Pro`** *(50)* | `54.00%` *(50/50, 165ms)* | 🟢 **`73.47%`** *(49/50, 286ms)* | **`70.83%`** *(48/50, 284ms)* | 🏆 **`+16.83 pts`** |
| **`SuperGPQA`** *(50)* | `32.00%` *(50/50, 136ms)* | `32.00%` *(50/50, 627ms)* | 🟢 **`33.33%`** *(48/50, 656ms)* | 🏆 **`+1.33 pts`** |
| **`RewardBench-2`** *(50)* | `62.00%` *(50/50, 329ms)* | `62.00%` *(50/50, 356ms)* | 🟢 **`68.00%`** *(50/50, 369ms)* | 🏆 **`+6.00 pts`** |
| **`typed-decisions`** *(50, 5Q)* | `72.00%` / `0.448` *(776ms)* | 🟢 **`86.67%`** / `0.298` *(582ms)* | **`80.67%`** / 🟢 **`0.279`** *(⚡ **440ms**)* | 🏆 **`+8.67 pts`, `-0.169` MAE, `43%` faster** |
| **OVERALL** *(200)* | `60.67%` / `0.448` *(200/200)* | 🟢 **`71.24%`** / `0.298` *(199/200)* | **`69.26%`** / 🟢 **`0.279`** *(196/200)* | 🏆 **`+8.59 pts`, `-0.169` MAE** |

*(Total wall time on `modern_generalist_200`: `Decider 4B` `75.7s`, `v2 multi-Q` `94.1s`, **`v3 multi-Q (s=0.50)` `89.0s`**. Note: `s=0.50` is recommended over `s=0.25` for 10-option choice suites because `s=0.25` dropped 23 cases from GUFO's `top_logprobs=20` window (`177/200`), whereas `s=0.50` recovered to **`196/200`**.)*

### 4. Diverse 300 (System One Core Suite — 300 cases, 900 typed decisions)

| Model / Mode | Coverage | `p50` | Combined | Choice | Noul | Brier | Score MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 🏆 **`GUFO Qwen4 LoRA v3` (`scale=0.25`, `cal`)** | 🟢 **`300/300`** | **`292.1 ms`** | 🟢 **`86.67%`** | `90.33%` | 🟢 **`83.00%`** | 🟢 **`0.1324`** | **`0.3031`** |
| ⭐ **`GUFO Qwen4 LoRA v3` (`scale=0.25`, `T_s100`)** | 🟢 **`300/300`** | ⚡ **`275.5 ms`** | 🟢 **`86.67%`** | `90.33%` | 🟢 **`83.00%`** | `0.1458` | **`0.2860`** |
| **`GUFO Qwen4 LoRA v3` (`scale=0.35`, `T_s100`)** | 🟢 **`300/300`** | **`277.2 ms`** | `86.50%` | **`91.33%`** | `81.67%` | `0.1462` | 🟢 **`0.2784`** |
| **`GUFO Qwen4 LoRA v3` (`scale=0.50`, `T_s100`)** | 🟢 **`300/300`** | ⚡ 🟢 **`271.4 ms`** | 🟢 **`86.67%`** | `90.67%` | `82.67%` | `0.1478` | `0.2903` |
| `GUFO Qwen4 LoRA v2` (`scale=0.75`, `11 MB`) | 🟢 **`300/300`** | `290.8 ms` | `83.50%` | `91.33%` | `75.67%` | `0.1880` | `0.3274` |
| `GUFO Qwen4 json_schema` *(no choice probs)* | `300/300` | `441.5 ms` | `88.33%` | `92.33%` | `84.33%` | — | `0.320` |
| `Decider 4B` (`Qwen3.5 4B Q4_K_S`, `c=1`) | `300/300` | `385.8 ms` | `88.50%` | — | — | — | `0.404` |

### 5. Concurrency Sweep (`3 × 4` Runs on Diverse 300)

| Backend | `c` | Wall | Speedup | RPS | Dec/s | `p50` | `p95` | `ok/300` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Decider 4B` | `1` | `131.00s` | `1.00×` | `2.290` | `6.870` | `385.8ms` | `877.7ms` | `300/300` |
| `Decider 4B` | `2` | `111.18s` | `1.18×` | `2.698` | `8.095` | `690.3ms` | `789.8ms` | `300/300` |
| `Decider 4B` | `3` | `110.89s` | `1.18×` | `2.705` | `8.116` | `1,055.9ms` | `1,527.1ms` | `300/300` |
| `Decider 4B` | `4` | `103.30s` | `1.27×` | `2.904` | `8.712` | `1,364.5ms` | `1,522.1ms` | `300/300` |
| `LoRA v2` (`s=0.75`) | `1` | `67.96s` | `1.00×` | `4.414` | `13.243` | ⚡🟢 `250.5ms` | 🟢 `305.2ms` | 🟢 `300/300` |
| `LoRA v2` (`s=0.75`) | `2` | `54.13s` | `1.26×` | `5.542` | `16.627` | `360.7ms` | `510.8ms` | 🟢 `300/300` |
| `LoRA v2` (`s=0.75`) | `3` | `52.71s` | `1.29×` | `5.691` | `17.073` | `539.8ms` | `769.1ms` | 🟢 `300/300` |
| `LoRA v2` (`s=0.75`) | `4` | 🏆🟢 `52.24s` | `1.30×` | 🏆🟢 `5.743` | 🏆🟢 `17.229` | `692.4ms` | `968.8ms` | 🟢 `300/300` |
| **`LoRA v3`** (`s=0.25`) | `1` | `87.69s` | `1.00×` | `3.421` | `10.263` | `274.0ms` | `391.5ms` | 🟢 `300/300` |
| ⭐ **`LoRA v3`** (`s=0.25`) | `2` | `62.57s` | `1.40×` | `4.795` | `14.384` | `407.7ms` | `587.3ms` | 🟢 `300/300` |
| **`LoRA v3`** (`s=0.25`) | `3` | `59.09s` | `1.48×` | `5.077` | `15.231` | `596.2ms` | `885.2ms` | 🟢 `300/300` |
| **`LoRA v3`** (`s=0.25`) | `4` | `58.04s` | 🏆🟢 `1.51×` | `5.169` | `15.506` | `754.9ms` | `1,047.5ms` | 🟢 `300/300` |

> [!TIP]
> **Concurrency Sweet Spot (`c=2`):**
> - **`LoRA v3` (`s=0.25`, `GUFO v0.45.0`):** scales **`1.51×`** (`87.69s → 58.04s`, **`1.78×` faster than `Decider 4B`** at `c=4`), with **`c=2`** delivering `407.7ms` p50 and `14.384` dec/s.
> - **`LoRA v2` (`s=0.75`, `11 MB`):** lowest raw wall time (`52.24s` at `c=4`, `250.5ms` p50 at `c=1`) because it touches fewer projection tensors per request.
> - All 8 LoRA runs (`v2` and `v3`) achieved **`300/300` coverage** with zero errors (`503=0`, `miss_lp=0`).

---

## Training Your Own / Niche LoRA

For the full standalone training guide — hardware/VRAM layout, JSONL dataset format, all hyperparameters & environment variables, loss breakdown, GGUF conversion, and calibration — see **[TRAINING.md](TRAINING.md)**.

Key GUFO `qwen4exp` invariants verified on `Qwen/Qwen4-35B-A3B`:
1. **`v3` (`GUFO v0.44.0+`) — `191` modules (`190` dense trunk + `lm_head` → `output.weight` `#2213`):**
   - `r=32`, `lora_alpha=64` → **`30,621,696`** trainable params / **`382` F16 GGUF tensors** / **`61.27 MB`** (`training/train_stellar_decider_v3.py`).
   - Targets dense `self_attn.{q,k,v,o}_proj`, `linear_attn.{in_proj_qkv,out_proj}`, `mlp.shared_expert.{gate,up,down}_proj`, plus `lm_head`.
2. **`v2` (`GUFO v0.42.0–v0.43.0`) — Exact `80`-module dense-only trunk regex** (never bare `o_proj`/`out_proj`/`down_proj`, which leak into `mtp.*` and `visual.*`):
   ```regex
   ^(?:model\.(?:language_model\.)?|language_model\.)layers\.\d+\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.shared_expert\.down_proj)$
   ```
   (`r=16`, `lora_alpha=32` → `5,570,560` trainable params / `160` F16 GGUF tensors / `10.64 MiB`).
3. **Memory layout:** Keep the 41 GB frozen `ngram_embedding` table on CPU (`65.26 GiB` allocated / `69.57 GiB` peak at `max_seq_len=2048`).
4. **Tokenizer:** Always use `subfolder="tokenizer-compat"` and `enable_thinking=False` (`\n`, token ID `198`, has **0 BPE merges** with all candidates).
5. **Verify export:**
   ```bash
   python training/check_tokenizer.py
   # v3 (GUFO v0.44.0+, includes output.weight check):
   python training/verify_gguf_lora_v044.py models/stellar-decider-v3-qwen4-35b-a3b-f16.gguf models/gguf_verify_v3.json
   # v2 (GUFO v0.42.0–v0.43.0):
   python training/verify_gguf_lora.py models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf models/gguf_verify.json
   ```

---

## Known Limitations & Trade-Offs

- **Max 20 `choice` options** (GUFO caps `top_logprobs` at `20` and does not support `logit_bias`).
- **Autoregressive coupling in `--multi-question`:** Q2/Q3 condition on the emitted answer token of Q1 (often improves coherence, slightly differs from independent parallel scoring).
- **Binary `noul` class balance matters:** An imbalanced `human` vs `AI` auxiliary dataset (`33%`/`67%`) in `v2` introduced a `Y`-bias on `Diverse 300`; balance `noul` targets 50/50 when training custom datasets (or fit `noul_bias` on a held-out calibration split).

---

## Testing

```bash
pytest tests/test_bridge.py -v
```

---

## Credits

Built on top of great open-source models, engines, and public datasets:

- **Base Model:** [Qwen / `Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Inference Engine & GGUF Format:** [GUFO](https://github.com/gufo-org/gufo) & [llama.cpp](https://github.com/ggml-org/llama.cpp) (`convert_lora_to_gguf.py`, GBNF grammars, per-request LoRA)
- **System One Contract & Inspiration:** TypeSafe AI JEV (`/v1/systemone`), [Kev](https://github.com/jaredpalmer/kev), [Laya](https://github.com/NandhaKishorM/laya), and [Hopper](https://github.com/hopit-ai/hopper)
- **Public Datasets Used in Training & Benchmarking:**
  - [`tasksource/tasksource-jev-typed-decisions`](https://huggingface.co/datasets/tasksource/tasksource-jev-typed-decisions) (`license_use == "commercial"` subset)
  - [`LocalLLaMA/typed-decisions`](https://huggingface.co/datasets/LocalLLaMA/typed-decisions)
  - [`google-research-datasets/paws`](https://huggingface.co/datasets/google-research-datasets/paws)
  - [`TIGER-Lab/MMLU-Pro`](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro)
  - [`m-a-p/SuperGPQA`](https://huggingface.co/datasets/m-a-p/SuperGPQA)
  - [`allenai/reward-bench-2`](https://huggingface.co/datasets/allenai/reward-bench-2)
  - [`truthfulqa/truthful_qa`](https://huggingface.co/datasets/truthfulqa/truthful_qa)
  - [`cais/mmlu`](https://huggingface.co/datasets/cais/mmlu)
  - [`allenai/ai2_arc`](https://huggingface.co/datasets/allenai/ai2_arc)
  - [`google/boolq`](https://huggingface.co/datasets/google/boolq)
- **Training Ecosystem:** Hugging Face [`transformers`](https://github.com/huggingface/transformers), [`peft`](https://github.com/huggingface/peft), [`accelerate`](https://github.com/huggingface/accelerate), and [`datasets`](https://github.com/huggingface/datasets)

## License

MIT License — see [LICENSE](LICENSE). Model weights and third-party datasets remain under their respective upstream licenses.
