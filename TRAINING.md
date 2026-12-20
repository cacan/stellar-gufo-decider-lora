# LoRA Training Guide (`Qwen4-35B-A3B` + GUFO)

This guide explains how to train your own **~10.64 MiB F16 System One LoRA** — either a general-purpose replacement for `models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf` or a **field-specific / niche LoRA head** (legal, finance, moderation, multilingual QA, domain rubrics) — to serve alongside other adapters on the same resident **`Qwen4-35B-A3B`** GUFO server at **`~11 MB` adapter overhead (no second base model)**.

For the actual training script, see [training/train_stellar_decider_lora.py](training/train_stellar_decider_lora.py).

---

## 1. Hardware & Software Prerequisites

### GPU & Memory Layout
- **Recommended VRAM:** `>= 75 GiB` (tested on **NVIDIA RTX PRO 6000 Blackwell 96 GB**; A100 80 GB or H100 80 GB also fit).
- **Measured VRAM usage** at `max_seq_len=2048`, `bf16`, `batch_size=1`, gradient checkpointing (`use_reentrant=False`):
  - **Allocated after load:** `65.26 GiB`
  - **Training peak:** `69.57 GiB`
- **Why it fits on 80–96 GB:** `move_to_cuda_keep_ngram_on_cpu()` keeps the frozen **41 GB `ngram_embedding` table on CPU** while placing the rest of `Qwen4-35B-A3B` on `cuda:0`.

### Python Dependencies
- `torch` (CUDA build with `bf16` support)
- `transformers` (git main with `Qwen4MoeForConditionalGeneration` / `AutoModelForImageTextToText` fallback)
- `peft`
- `accelerate`
- `datasets`
- `gguf`
- `jinja2` (for chat-template rendering)
- `llama.cpp/convert_lora_to_gguf.py` (for exporting the PEFT adapter to F16 GGUF)

---

## 2. Dataset Format & Data Hygiene

`train_stellar_decider_lora.py` reads `train.jsonl` and `eval.jsonl` from `STELLAR_DATASET_DIR` (default: `/content/stellar_dataset_v2`). Keep a **separate `calib.jsonl`** for temperature calibration so calibration never leaks into checkpoint selection.

### 3-Way Split (Mandatory)
| File | Purpose |
| --- | --- |
| `train.jsonl` | Training examples (mix of single-Q `K=1` and multi-Q `K>1`) |
| `eval.jsonl` | Checkpoint selection only (`load_best_model_at_end=True`, `metric_for_best_model="eval_loss"`) |
| `calib.jsonl` | Held-out split used **only** by `bridge/calibrate_temperatures.py` after export |

### JSONL Row Schema
Each line in `train.jsonl` / `eval.jsonl` must contain:

```json
{
  "messages": [
    {"role": "system", "content": "You are a typed decision engine..."},
    {"role": "user", "content": "State + numbered questions with candidate labels..."},
    {"role": "assistant", "content": "A\nY\n2"}
  ],
  "target_tokens": ["A", "Y", "2"],
  "candidate_tokens_list": [
    ["A", "B", "C"],
    ["Y", "N"],
    ["0", "1", "2"]
  ],
  "kinds": ["choice", "noul", "score"],
  "target_indices": [0, 0, 2]
}
```

| Field | Description |
| --- | --- |
| `messages` | Chat messages (`messages[:-1]` rendered with `add_generation_prompt=True, enable_thinking=False`; the last assistant turn is ignored during tokenization because targets are appended directly from `target_tokens` separated by `\n`). |
| `target_tokens` | List of single-token target answers, one per question (`"A"`–`"T"` for `choice`, `"Y"`/`"N"` for `noul`, `"0"`–`"9"` for `score`). |
| `candidate_tokens_list` | List of candidate token lists per question. Every token must encode to **exactly 1 token ID**. |
| `kinds` | Question type per position: `"choice"`, `"noul"`, or `"score"`. |
| `target_indices` | 0-based index of the gold target inside each question's `candidate_tokens_list`. |

Single-question (`K=1`) and multi-question (`K>1`, `\n`-separated) rows can be mixed freely in the same batch:

```text
prompt_ids + [t_0, \n, t_1, \n, ..., t_{K-1}]
```

### Data Hygiene Rules
- **Cap `choice` at 20 options:** GUFO caps `top_logprobs` at `20` and does not support `logit_bias`.
- **Balance binary `noul` targets ~50/50:** In our `v2` run, an auxiliary dataset skewed `33% human` / `67% AI` introduced a `Y`-bias on `Diverse 300`. Always balance `Y`/`N` targets (or fit `noul_bias` with Platt scaling on `calib.jsonl`).
- **Shuffle option order and `Y`/`N` order:** Prevents positional memorization.
- **Deduplicate by state and isolate benchmarks:** Ensure zero state overlap between `train`, `eval`, `calib`, and your evaluation suites.
- **Filter licenses explicitly:** When mixing public datasets (e.g., `tasksource/tasksource-jev-typed-decisions`), check the license field strictly rather than allowing missing fields through.

---

## 3. LoRA Architecture & GUFO `qwen4exp` Invariants

These invariants are verified against `Qwen/Qwen4-35B-A3B` and enforced automatically by `verify_lora_targets()` inside `train_stellar_decider_lora.py`:

### Exact Target Modules Regex (80 Dense-Only Trunk Modules)
Never use bare `o_proj`, `out_proj`, or `down_proj` — they leak into `mtp.*` and `visual.*` layers that GUFO rejects or does not route:

```regex
^(?:model\.(?:language_model\.)?|language_model\.)layers\.\d+\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.shared_expert\.down_proj)$
```

| Module Type | Count |
| --- | ---: |
| `self_attn.o_proj` | `10` |
| `linear_attn.out_proj` | `30` |
| `mlp.shared_expert.down_proj` | `40` |
| `mtp.*` / `visual.*` | **`0`** *(asserted)* |
| **Total LoRA-targeted modules** | **`80`** *(asserted)* |

### LoRA Config & Resulting Artifact Size
| Parameter | Value |
| --- | --- |
| `r` (rank) | `16` |
| `lora_alpha` | `32` |
| `lora_dropout` | `0.05` |
| `bias` | `"none"` |
| `task_type` | `"CAUSAL_LM"` |
| Trainable parameters | `5,570,560` |
| Exported GGUF format | F16 (`160` tensors: `80` `lora_A` + `80` `lora_B`) |
| Exported GGUF file size | `11,153,280` bytes (**`10.64 MiB`**) |

### Tokenizer Invariants
- Always load the tokenizer with:
  ```python
  AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat")
  ```
- Always render chat templates with `enable_thinking=False` (emits closed empty `<think></think>`).
- Verify all candidates (`A`–`Z`, `0`–`9`, `Y`, `N`) and newline (`\n`, token ID `198`) are single tokens with **0 BPE merges** using `training/check_tokenizer.py`. (Avoid `,`, space, or `/` as multi-Q separators — they merge with candidate letters.)

---

## 4. Hyperparameters & Environment Variables

Every tunable parameter in `training/train_stellar_decider_lora.py` can be overridden via environment variables:

### Training & Data Env Vars
| Env Var | Default | Notes |
| --- | --- | --- |
| `STELLAR_BASE_MODEL` | `Qwen/Qwen4-35B-A3B` | Hugging Face base model ID or local path |
| `STELLAR_GGUF_NAME` | `stellar-decider-v2-qwen4-35b-a3b-f16.gguf` | Expected output GGUF filename metadata |
| `STELLAR_LORA_R` | `16` | LoRA rank (`r`) |
| `STELLAR_LORA_ALPHA` | `32` | LoRA scaling alpha (`lora_alpha`) |
| `STELLAR_LORA_DROPOUT` | `0.05` | LoRA dropout rate |
| `STELLAR_DATASET_DIR` | `/content/stellar_dataset_v2` | Directory containing `train.jsonl` and `eval.jsonl` |
| `STELLAR_OUT_DIR` | `/content/out_stellar_decider_v2` | Output directory for `checkpoints/`, `lora_adapter/`, `train_summary.json` |
| `STELLAR_MAX_SEQ_LEN` | `2048` | Sequences longer than this are skipped (logged with p95/p99/max stats) |
| `STELLAR_EPOCHS` | `2` | Number of training epochs |
| `STELLAR_BS` | `1` | `per_device_train_batch_size` (keep `1` for 80–96 GB VRAM headroom) |
| `STELLAR_GRAD_ACCUM` | `16` | Effective batch size = `STELLAR_BS × STELLAR_GRAD_ACCUM` (`16`) |
| `STELLAR_LR` | `1e-4` | Peak learning rate |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Set automatically to reduce CUDA fragmentation |

### Fixed Optimizer & Trainer Settings
| Setting | Value |
| --- | --- |
| `lr_scheduler_type` | `"cosine"` |
| `warmup_steps` | `5%` of total steps (`max(1, int(round(total_steps * 0.05)))`) |
| `weight_decay` | `0.01` |
| `bf16` | `True` |
| `gradient_checkpointing` | Enabled (`use_reentrant=False`) |
| `eval_strategy` / `save_strategy` | `"epoch"` (`save_total_limit=2`) |
| `load_best_model_at_end` | `True` (`metric_for_best_model="eval_loss"`, `greater_is_better=False`) |
| `logging_steps` | `20` |
| `seed` | `42` |

---

## 5. Multi-Position Decision Loss Breakdown

Instead of standard full-sequence LM loss, `compute_multi_position_decision_loss()` masks the prompt and computes loss **only** at answer tokens and `\n` separators:

$$L = \frac{1}{K}\sum_{j=1}^{K}\left(L_{\text{full\_ce}}^{(j)} + w_{\text{cand}} L_{\text{cand\_ce}}^{(j)} + \mathbb{1}[\text{score}]\, w_{\text{ord}} L_{\text{ord}}^{(j)}\right) + w_{\text{sep}} \cdot \frac{1}{K-1}\sum_{s=1}^{K-1} L_{\text{sep}}^{(s)}$$

| Component | Env Var | Default | Purpose |
| --- | --- | ---: | --- |
| `full_ce` (`label_smoothing`) | `STELLAR_LABEL_SMOOTHING` | `0.03` | Keeps probability mass on the right answer token over the full vocabulary |
| `cand_ce` (`label_smoothing=0.03`) | `STELLAR_CAND_CE_WEIGHT` | `0.5` | Sharply ranks valid candidates and keeps losing options inside GUFO's `top_logprobs=20` window |
| `ordinal_l1` (`score` only) | `STELLAR_ORDINAL_WEIGHT` | `0.1` | Penalizes `\|E[score] - target_index\|` so rubric probabilities reflect numeric distance |
| `sep_ce` (`\n` positions) | `STELLAR_SEP_CE_WEIGHT` | `0.2` | Teaches clean newline emission between packed multi-Q answers |

> **Reference `v2` eval loss:** Epoch 1 `1.0757` → Epoch 2 `1.0587` (`train=6,672` rows including `2,544` multi-Q rows; `eval=392`).

---

## 6. End-to-End Training & Deployment Workflow

### Step 1 — Verify Tokenizer & Special Tokens
```bash
python training/check_tokenizer.py
```

### Step 2 — Run Training
```bash
STELLAR_DATASET_DIR=/path/to/dataset \
STELLAR_OUT_DIR=/path/to/out \
STELLAR_EPOCHS=2 \
STELLAR_LR=1e-4 \
STELLAR_GRAD_ACCUM=16 \
python training/train_stellar_decider_lora.py
```

When finished, you will have:
- `<STELLAR_OUT_DIR>/lora_adapter/` (PEFT adapter weights + config)
- `<STELLAR_OUT_DIR>/train_summary.json` (VRAM peak, target counts, eval losses, runtime)

### Step 3 — Convert PEFT Adapter to F16 GGUF
```bash
python /path/to/llama.cpp/convert_lora_to_gguf.py \
  --base Qwen/Qwen4-35B-A3B \
  --outtype f16 \
  --outfile /path/to/out/my-systemone-qwen4-35b-a3b-f16.gguf \
  /path/to/out/lora_adapter
```

### Step 4 — Verify the Exported GGUF
```bash
python training/verify_gguf_lora.py \
  /path/to/out/my-systemone-qwen4-35b-a3b-f16.gguf \
  /path/to/out/gguf_verify.json
```

Confirm `"ok": true`, **`160` tensors**, and **`alpha: 32.0`** (expected size `~10.64 MiB`).

### Step 5 — Register in GUFO at Default `scale: 0`
Copy the `.gguf` file into GUFO's LoRA directory and register it with default **`scale: 0`** so existing chat/coding traffic and other LoRAs remain untouched. Confirm with:

```bash
curl http://127.0.0.1:8080/lora-adapters
```
*(Replace `http://127.0.0.1:8080` with your GUFO host/port if different.)*

### Step 6 — Calibrate on Your Held-Out `calib.jsonl`
Fit temperatures (`T_choice`, `T_noul`, `T_score`) and optional Platt `noul_bias` without leaking `eval.jsonl`:

```bash
python bridge/calibrate_temperatures.py \
  --gufo-url http://127.0.0.1:8080 \
  --adapter-name my-systemone-qwen4-35b-a3b-f16.gguf \
  --adapter-scale 0.75 \
  --calib /path/to/dataset/calib.jsonl \
  --out calibration.json
```

### Step 7 — Coverage & Scale Gate
Before promoting the adapter:
1. Run your evaluation suite through `bridge/gufo_systemone_bridge.py` (`--multi-question --max-in-flight 1`).
2. Check **coverage**: verify nearly `100%` of cases return HTTP `200` (all candidate tokens within `top_logprobs=20`).
3. Compare `--adapter-scale 1.0` vs `0.75` (lower scale often preserves more base-model generalization when fine-tuned on a smaller domain dataset).

---

## 7. Tips for Field-Specific / Niche LoRAs

Because GUFO can serve **multiple LoRAs simultaneously per request** (`"lora": [{"id": N, "scale": S}]`) on the same resident `Qwen4-35B-A3B` backbone (`~11 MB` adapter overhead (no second base model)), you can train dedicated `~10.64 MiB` heads for narrow workflows:

- **Smaller datasets (`500–2,000` rows):** Consider `STELLAR_LR=5e-5`, `STELLAR_EPOCHS=2` or `3`, and test `--adapter-scale 0.5–0.75` at inference time to avoid overfitting.
- **Strictly balanced `noul`:** Even small class skew pushes binary calibration heavily; keep `Y` and `N` near 50/50 in training and fit `noul_bias` on `calib.jsonl` if production priors differ.
- **Do not overwrite existing adapters:** Register each niche LoRA under its own filename with default `scale: 0` and run a separate bridge port (or pass the target adapter name per deployment).
