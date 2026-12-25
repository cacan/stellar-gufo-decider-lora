#!/usr/bin/env python3
"""Train GUFO v0.44.0 wider-layer + output.weight (#2213) bilingual multi-question Stellar Decider LoRA v3.

Targets 191 exact dense sites (382 F16 GGUF tensors):
  - 10x Full Attention: self_attn.{q,k,v,o}_proj (40)
  - 30x GDN Recurrent: linear_attn.out_proj (30)
  - 40x Shared Expert: mlp.shared_expert.{gate,up,down}_proj (120)
  - 1x Untied LM Head: lm_head -> output.weight (1, GUFO v0.44.0 PR #2213)

Preserves ngram_embedding on CPU, tokenizer-compat, enable_thinking=False,
and multi-position typed-decision loss (full CE + candidate CE + ordinal L1 + sep CE).

Supports STELLAR_SMOKE_EXPORT_ONLY=1 to save initialized PEFT adapter for
convert_lora_to_gguf.py dry-run verification before committing full GPU hours.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

BASE_MODEL = os.environ.get("STELLAR_BASE_MODEL", "Qwen/Qwen4-35B-A3B")
DATASET_DIR = Path(os.environ.get("STELLAR_DATASET_DIR", "/content/stellar_dataset_v3"))
OUT_DIR = Path(os.environ.get("STELLAR_OUT_DIR", "/content/out_stellar_v3"))
ADAPTER_DIR = OUT_DIR / "lora_adapter"
SMOKE_ADAPTER_DIR = OUT_DIR / "smoke_adapter"
SUMMARY_PATH = OUT_DIR / "train_summary.json"
EXPECTED_GGUF_NAME = os.environ.get("STELLAR_GGUF_NAME", "stellar-decider-v3-qwen4-35b-a3b-f16.gguf")
SMOKE_EXPORT_ONLY = os.environ.get("STELLAR_SMOKE_EXPORT_ONLY", "0") == "1"

TARGET_MODULES_REGEX = (
    r"^(?:(?:model\.(?:language_model\.)?|language_model\.)layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v|o)_proj|linear_attn\.out_proj|mlp\.shared_expert\.(?:gate|up|down)_proj)"
    r"|(?:language_model\.)?lm_head)$"
)

LORA_R = int(os.environ.get("STELLAR_LORA_R", "32"))
LORA_ALPHA = int(os.environ.get("STELLAR_LORA_ALPHA", "64"))
LORA_DROPOUT = float(os.environ.get("STELLAR_LORA_DROPOUT", "0.05"))

MAX_SEQ_LEN = int(os.environ.get("STELLAR_MAX_SEQ_LEN", "2048"))
EPOCHS = int(os.environ.get("STELLAR_EPOCHS", "2"))
BATCH_SIZE = int(os.environ.get("STELLAR_BS", "1"))
GRAD_ACCUM = int(os.environ.get("STELLAR_GRAD_ACCUM", "16"))
LR = float(os.environ.get("STELLAR_LR", "1e-4"))
LABEL_SMOOTHING = float(os.environ.get("STELLAR_LABEL_SMOOTHING", "0.03"))
CANDIDATE_CE_WEIGHT = float(os.environ.get("STELLAR_CAND_CE_WEIGHT", "0.5"))
ORDINAL_SCORE_WEIGHT = float(os.environ.get("STELLAR_ORDINAL_WEIGHT", "0.1"))
SEP_CE_WEIGHT = float(os.environ.get("STELLAR_SEP_CE_WEIGHT", "0.2"))

KIND_TO_ID = {"choice": 0, "noul": 1, "score": 2}


def compute_multi_position_decision_loss(
    logits: Any,
    input_ids: Any,
    answer_positions_list: list[list[int]],
    sep_positions_list: list[list[int]],
    candidate_token_ids_list: list[list[list[int]]],
    kind_ids_list: list[list[int]],
    target_indices_list: list[list[int]],
    *,
    label_smoothing: float = 0.03,
    candidate_ce_weight: float = 0.5,
    ordinal_score_weight: float = 0.1,
    sep_ce_weight: float = 0.2,
) -> Any:
    """Compute multi-position typed-decision loss from causal LM logits."""
    import torch
    import torch.nn.functional as F

    bsz = logits.size(0)
    sample_losses = []

    for i in range(bsz):
        ans_pos = answer_positions_list[i]
        sep_pos = sep_positions_list[i]
        cand_lists = candidate_token_ids_list[i]
        k_ids = kind_ids_list[i]
        t_idxs = target_indices_list[i]

        q_losses = []
        for pos, cand_ids_py, kind_id, tgt_idx_py in zip(ans_pos, cand_lists, k_ids, t_idxs):
            pred_pos = max(0, pos - 1)
            step_logits = logits[i, pred_pos, :].float()
            target_tok_id = input_ids[i, pos].view(1)

            full_ce = F.cross_entropy(
                step_logits.unsqueeze(0),
                target_tok_id,
                label_smoothing=label_smoothing,
            )
            cand_ids = torch.tensor(cand_ids_py, dtype=torch.long, device=step_logits.device)
            cand_logits = step_logits.index_select(0, cand_ids)
            tgt_idx = torch.tensor([tgt_idx_py], dtype=torch.long, device=step_logits.device)
            cand_ce = F.cross_entropy(
                cand_logits.unsqueeze(0),
                tgt_idx,
                label_smoothing=label_smoothing,
            )
            q_loss = full_ce + candidate_ce_weight * cand_ce

            if kind_id == KIND_TO_ID["score"] and ordinal_score_weight > 0.0:
                probs = F.softmax(cand_logits, dim=-1)
                levels = torch.arange(cand_logits.size(0), dtype=probs.dtype, device=probs.device)
                expected_score = torch.sum(levels * probs)
                ordinal_l1 = torch.abs(expected_score - float(tgt_idx_py))
                q_loss = q_loss + ordinal_score_weight * ordinal_l1
            q_losses.append(q_loss)

        loss_i = torch.stack(q_losses).mean()

        if sep_pos and sep_ce_weight > 0.0:
            s_losses = []
            for pos in sep_pos:
                pred_pos = max(0, pos - 1)
                step_logits = logits[i, pred_pos, :].float()
                target_tok_id = input_ids[i, pos].view(1)
                s_losses.append(F.cross_entropy(step_logits.unsqueeze(0), target_tok_id))
            loss_i = loss_i + sep_ce_weight * torch.stack(s_losses).mean()

        sample_losses.append(loss_i)

    return torch.stack(sample_losses).mean()


def move_to_cuda_keep_ngram_on_cpu(model: Any, device: str = "cuda:0") -> None:
    import torch

    target = torch.device(device)
    kept_cpu = []
    for name, module in model.named_modules():
        if name.endswith("ngram_embedding"):
            kept_cpu.append(name)
            continue
        for _, p in module.named_parameters(recurse=False):
            p.data = p.data.to(target, non_blocking=False)
        for _, b in module.named_buffers(recurse=False):
            b.data = b.data.to(target, non_blocking=False)
    model.hf_device_map = {"": 0, "ngram_embedding": "cpu"}
    torch.cuda.empty_cache()
    vram_used = round(torch.cuda.memory_allocated(target) / (1024 ** 3), 2)
    print(f"[MEM] Moved model to {device}; kept on CPU: {kept_cpu} | VRAM allocated={vram_used} GiB", flush=True)


def load_base_model() -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
        "attn_implementation": "sdpa",
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, **kwargs)
    except Exception as exc:
        print(f"[INFO] AutoModelForCausalLM failed ({type(exc).__name__}: {exc}); trying AutoModelForImageTextToText", flush=True)
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, **kwargs)
    move_to_cuda_keep_ngram_on_cpu(model, "cuda:0")
    return model


def verify_lora_targets(peft_model: Any) -> dict[str, int]:
    lora_a_names = [n for n, _ in peft_model.named_parameters() if ".lora_A." in n]
    attn_qkv_o = [n for n in lora_a_names if ".self_attn." in n]
    ssm_out = [n for n in lora_a_names if ".linear_attn.out_proj." in n]
    shexp = [n for n in lora_a_names if ".mlp.shared_expert." in n]
    lm_head = [n for n in lora_a_names if n.endswith("lm_head.lora_A.default.weight") or ".lm_head." in n]
    bad_mtp_vis = [n for n in lora_a_names if ("mtp." in n or "visual." in n)]
    bad_ab = [n for n in lora_a_names if ("in_proj_a" in n or "in_proj_b" in n)]
    counts = {
        "total_lora_a": len(lora_a_names),
        "self_attn_qkv_o": len(attn_qkv_o),
        "linear_attn_out_proj": len(ssm_out),
        "shared_expert_gate_up_down": len(shexp),
        "lm_head": len(lm_head),
        "bad_mtp_or_visual": len(bad_mtp_vis),
        "bad_alpha_beta": len(bad_ab),
    }
    print(f"[CHECK] LoRA target counts: {counts}", flush=True)
    if bad_mtp_vis or bad_ab:
        raise AssertionError(f"Forbidden modules matched: mtp/vis={bad_mtp_vis[:5]}, ab={bad_ab[:5]}")
    if (
        counts["total_lora_a"] != 191
        or counts["self_attn_qkv_o"] != 40
        or counts["linear_attn_out_proj"] != 30
        or counts["shared_expert_gate_up_down"] != 120
        or counts["lm_head"] != 1
    ):
        raise AssertionError(f"Expected 191 modules (40/30/120/1), got {counts}")
    return counts


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_gen_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_gen_prompt, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_gen_prompt)


def build_tokenized_dataset(path: Path, tokenizer: Any) -> Any:
    from datasets import Dataset

    nl_ids = tokenizer.encode("\n", add_special_tokens=False)
    assert len(nl_ids) == 1, f"Expected single token for newline, got {nl_ids}"
    nl_id = nl_ids[0]

    rows = [json.loads(ln) for ln in path.open("r", encoding="utf-8") if ln.strip()]
    input_ids_list: list[list[int]] = []
    attn_mask_list: list[list[int]] = []
    ans_pos_list: list[list[int]] = []
    sep_pos_list: list[list[int]] = []
    cand_ids_list: list[list[list[int]]] = []
    kind_ids_list: list[list[int]] = []
    target_indices_list: list[list[int]] = []

    skipped = 0
    raw_lens: list[int] = []
    for r in rows:
        msgs = r["messages"]
        prompt_text = render_chat(tokenizer, msgs[:-1], add_gen_prompt=True)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

        full_ids = list(prompt_ids)
        ans_pos: list[int] = []
        sep_pos: list[int] = []
        cand_lists: list[list[int]] = []
        k_ids: list[int] = []
        ok = True

        target_tokens = r["target_tokens"]
        for j, (tgt_tok, cands, kind) in enumerate(zip(target_tokens, r["candidate_tokens_list"], r["kinds"])):
            t_ids = tokenizer.encode(tgt_tok, add_special_tokens=False)
            if len(t_ids) != 1:
                ok = False
                break
            c_ids: list[int] = []
            for ct in cands:
                ci = tokenizer.encode(ct, add_special_tokens=False)
                if len(ci) != 1:
                    ok = False
                    break
                c_ids.append(ci[0])
            if not ok:
                break
            if j > 0:
                sep_pos.append(len(full_ids))
                full_ids.append(nl_id)
            ans_pos.append(len(full_ids))
            full_ids.append(t_ids[0])
            cand_lists.append(c_ids)
            k_ids.append(KIND_TO_ID[kind])

        if not ok or not ans_pos:
            skipped += 1
            continue

        raw_lens.append(len(full_ids))
        if len(full_ids) > MAX_SEQ_LEN:
            skipped += 1
            continue

        input_ids_list.append(full_ids)
        attn_mask_list.append([1] * len(full_ids))
        ans_pos_list.append(ans_pos)
        sep_pos_list.append(sep_pos)
        cand_ids_list.append(cand_lists)
        kind_ids_list.append(k_ids)
        target_indices_list.append([int(x) for x in r["target_indices"]])

    sl = sorted(raw_lens) or [0]
    print(f"[DATA] {path.name}: tokenized={len(input_ids_list)}, skipped={skipped}, max_seq_len={MAX_SEQ_LEN}", flush=True)
    print(
        f"[TOKENS] {path.name}: median={sl[len(sl)//2]} p95={sl[int(len(sl)*0.95)]} "
        f"p99={sl[int(len(sl)*0.99)]} max={sl[-1]} over_cap={sum(1 for x in sl if x > MAX_SEQ_LEN)}",
        flush=True,
    )
    return Dataset.from_dict(
        {
            "input_ids": input_ids_list,
            "attention_mask": attn_mask_list,
            "answer_positions": ans_pos_list,
            "sep_positions": sep_pos_list,
            "candidate_token_ids": cand_ids_list,
            "kind_ids": kind_ids_list,
            "target_indices": target_indices_list,
        }
    )


class StellarPadCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        max_len = ((max_len + 7) // 8) * 8
        bs = len(features)
        input_ids = torch.full((bs, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        for i, f in enumerate(features):
            n = len(f["input_ids"])
            input_ids[i, :n] = torch.tensor(f["input_ids"], dtype=torch.long)
            attention_mask[i, :n] = torch.tensor(f["attention_mask"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids,
            "answer_positions": [f["answer_positions"] for f in features],
            "sep_positions": [f["sep_positions"] for f in features],
            "candidate_token_ids": [f["candidate_token_ids"] for f in features],
            "kind_ids": [f["kind_ids"] for f in features],
            "target_indices": [f["target_indices"] for f in features],
        }


def main() -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    class StellarTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            ans_pos = inputs.pop("answer_positions")
            sep_pos = inputs.pop("sep_positions")
            cand_ids = inputs.pop("candidate_token_ids")
            k_ids = inputs.pop("kind_ids")
            t_idxs = inputs.pop("target_indices")
            inputs.pop("labels", None)
            outputs = model(**inputs)
            loss = compute_multi_position_decision_loss(
                outputs.logits,
                inputs["input_ids"],
                ans_pos,
                sep_pos,
                cand_ids,
                k_ids,
                t_idxs,
                label_smoothing=LABEL_SMOOTHING,
                candidate_ce_weight=CANDIDATE_CE_WEIGHT,
                ordinal_score_weight=ORDINAL_SCORE_WEIGHT,
                sep_ce_weight=SEP_CE_WEIGHT,
            )
            return (loss, outputs) if return_outputs else loss

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    print(f"[GPU] {gpu_name} | VRAM={vram_gb} GiB | SMOKE_EXPORT_ONLY={SMOKE_EXPORT_ONLY}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer-compat")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if not SMOKE_EXPORT_ONLY:
        train_ds = build_tokenized_dataset(DATASET_DIR / "train.jsonl", tokenizer)
        eval_ds = build_tokenized_dataset(DATASET_DIR / "eval.jsonl", tokenizer)

    print(f"[MODEL] Loading {BASE_MODEL} in bf16...", flush=True)
    model = load_base_model()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES_REGEX,
    )
    peft_model = get_peft_model(model, lora_cfg)
    target_counts = verify_lora_targets(peft_model)

    trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in peft_model.parameters())
    print(f"[PARAMS] trainable={trainable_params:,} / total={total_params:,} ({100.0 * trainable_params / total_params:.4f}%)", flush=True)

    if SMOKE_EXPORT_ONLY:
        SMOKE_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(SMOKE_ADAPTER_DIR))
        tokenizer.save_pretrained(str(SMOKE_ADAPTER_DIR))
        print(f"[SMOKE] Saved smoke adapter to {SMOKE_ADAPTER_DIR}", flush=True)
        return 0

    total_steps = max(1, (len(train_ds) // (BATCH_SIZE * GRAD_ACCUM)) * EPOCHS)
    warmup_steps = max(1, int(round(total_steps * 0.05)))
    train_args = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        bf16=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        seed=42,
    )

    trainer = StellarTrainer(
        model=peft_model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=StellarPadCollator(tokenizer.pad_token_id),
    )

    print("[TRAIN] Starting stellar-decider-v3-qwen4-35b-a3b training...", flush=True)
    train_res = trainer.train()

    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(ADAPTER_DIR))
    tokenizer.save_pretrained(str(ADAPTER_DIR))

    eval_losses = [
        {"epoch": h.get("epoch"), "eval_loss": h.get("eval_loss")}
        for h in trainer.state.log_history
        if "eval_loss" in h
    ]
    train_losses = [
        {"step": h.get("step"), "epoch": h.get("epoch"), "loss": h.get("loss")}
        for h in trainer.state.log_history
        if "loss" in h
    ]
    summary = {
        "base_model": BASE_MODEL,
        "adapter_name": "stellar-decider-v3-qwen4-35b-a3b",
        "expected_gguf_name": EXPECTED_GGUF_NAME,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "target_modules_regex": TARGET_MODULES_REGEX,
        "target_counts": target_counts,
        "lora": {"r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT, "bias": "none"},
        "loss_config": {
            "label_smoothing": LABEL_SMOOTHING,
            "candidate_ce_weight": CANDIDATE_CE_WEIGHT,
            "ordinal_score_weight": ORDINAL_SCORE_WEIGHT,
            "sep_ce_weight": SEP_CE_WEIGHT,
        },
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_rows": len(train_ds),
        "eval_rows": len(eval_ds),
        "max_seq_len": MAX_SEQ_LEN,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "grad_accum": GRAD_ACCUM,
        "learning_rate": LR,
        "warmup_steps": warmup_steps,
        "final_train_loss": train_res.training_loss,
        "eval_losses": eval_losses,
        "train_loss_curve": train_losses[-15:],
        "elapsed_sec": round(time.time() - t0, 2),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Saved v3 adapter to {ADAPTER_DIR} and summary to {SUMMARY_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
