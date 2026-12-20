# Autonomous Agent Setup Prompt

Copy and paste either prompt below into your coding agent (Codex, Claude Code, Antigravity, Cursor, etc.) so it can set up and verify **GUFO SystemOne LoRA** end-to-end on your AMD Strix Halo host.

---

## Prompt 1 — Full Setup & End-to-End Verification

```text
You are setting up GUFO SystemOne LoRA in this repository so an already-running GUFO server (currently serving Qwen4-35B-A3B) also serves fast, calibrated /v1/systemone typed decisions with no second base model (~11 MB LoRA).

Goal: save unified memory / VRAM by reusing the single resident Qwen4-35B-A3B backbone with a tiny ~10.64 MiB per-request F16 LoRA adapter instead of running a separate specialist model.

Follow these steps strictly in order:

1. Preflight & GUFO Discovery
   - Check Python version (require >= 3.10; the bridge uses stdlib only — do not install extra packages for the bridge).
   - Check if GUFO is reachable at http://127.0.0.1:8080 (or the GUFO_URL env var if set) by querying:
     - GET <GUFO_URL>/v1/models
     - GET <GUFO_URL>/lora-adapters
   - If GUFO is not reachable there, ask me for the exact GUFO URL and port before proceeding. Do not scan the network.
   - Confirm Qwen4-35B-A3B (or my active GUFO model ID) is loaded and that per-request LoRA routing is supported.

2. Verify the Bundled Winning LoRA Artifact
   - Confirm models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf exists (11,153,280 bytes).
   - Compute its SHA-256 and confirm it equals:
     61fa92b9aedf6478f26808d7980e27843b8e4877e7748e8e9e501fbc1186832f
   - Read models/gguf_verify.json and confirm 160 tensors, alpha=32.0, and ok=true.
   - If the hash or size does not match, STOP and report the mismatch.

3. Register the LoRA in GUFO at Default scale: 0
   - Do NOT restart an active GUFO server without asking me first.
   - Give me (or apply only after my confirmation) the exact file path to copy models/stellar-decider-v2-qwen4-35b-a3b-f16.gguf into GUFO's LoRA directory and register it with default scale: 0 so regular chat/coding requests are untouched.
   - Once registered, re-query GET <GUFO_URL>/lora-adapters and confirm an entry matching stellar-decider-v2-qwen4-35b-a3b-f16.gguf appears with "scale": 0. Record its resolved integer adapter id.

4. Run Tests & Start the Zero-Dependency Bridge
   - Run: pytest tests/test_bridge.py -v
   - Confirm all 4 tests pass.
   - Start the bridge on port 8096 (keeping --max-in-flight 1 for single-slot GUFO):
     python bridge/gufo_systemone_bridge.py \
       --gufo-url <GUFO_URL> \
       --model <MODEL_ID> \
       --adapter-name stellar-decider-v2-qwen4-35b-a3b-f16.gguf \
       --adapter-scale 0.75 \
       --calibration-file bridge/calibration.example.json \
       --multi-question \
       --max-in-flight 1 \
       --port 8096
   - Note: Docker is optional. If I ask for Docker, build from Dockerfile and pass GUFO_URL and GUFO_ADAPTER_NAME as env vars.

5. End-to-End Smoke Checks
   - Query GET http://127.0.0.1:8096/health and confirm HTTP 200 and resolved adapter_id.
   - Send one 3-question POST http://127.0.0.1:8096/v1/systemone request containing:
     - 1 choice question (3 options)
     - 1 noul question (binary probability)
     - 1 score question (3-level rubric ["low", "medium", "high"])
   - Measure wall-clock latency and verify:
     - HTTP 200 response
     - answers.<qid>.probabilities for choice and score sum to ~1.0 (within 0.001)
     - answers.<qid>.noul is in [0.0, 1.0]
     - answers.<qid>.score is in [0.0, 2.0]

6. Report Back
   - Summarize: GUFO URL, model ID, resolved adapter ID, SHA-256 verification status, pytest result, smoke-test latency (ms), and exact JSON output.
   - Remind me how to point existing JEV / Decider / Kev / Laya clients at http://127.0.0.1:8096/v1/systemone.

7. Optional Next Steps (Ask Before Running)
   - Fit temperatures (+ optional Platt noul_bias) on my own held-out calibration JSONL using bridge/calibrate_temperatures.py.
   - Train a field-specific / niche LoRA head for the same resident Qwen4-35B-A3B model using training/train_stellar_decider_lora.py (see Prompt 2 below).

Guardrails (Never Violate):
- Keep default adapter scale: 0 in GUFO so non-SystemOne traffic is completely unaffected.
- Keep --max-in-flight 1 on single-slot GUFO servers.
- Preserve fail-closed behavior (HTTP 502 when any candidate token drops out of top_logprobs=20). Never silently replace missing probabilities with 0.0.
- Never commit secrets, API keys, private LAN IPs, or personal filesystem paths.
```

---

## Prompt 2 — Train a Field-Specific / Niche LoRA for the Same Resident Model

```text
You are training a new ~10.64 MiB field-specific System One LoRA head for the same resident Qwen4-35B-A3B GUFO server (no second base model (~11 MB LoRA), served alongside existing LoRAs via per-request "lora": [{"id": N, "scale": S}]).

Requirements:
1. Run training/check_tokenizer.py first. Always load the tokenizer with:
   AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat")
   and enable_thinking=False.
2. Keep the exact GUFO qwen4exp dense-only LoRA target regex (80 modules: 10 self_attn.o_proj, 30 linear_attn.out_proj, 40 mlp.shared_expert.down_proj; zero mtp/visual modules):
   ^(?:model\.(?:language_model\.)?|language_model\.)layers\.\d+\.(self_attn\.o_proj|linear_attn\.out_proj|mlp\.shared_expert\.down_proj)$
3. Use r=16, lora_alpha=32 (160 F16 tensors, ~10.64 MiB GGUF). Keep the frozen 41 GB ngram_embedding table on CPU during training.
4. Ensure training data hygiene:
   - Strictly balance binary noul targets ~50/50 to avoid Y/N prior skew.
   - Deduplicate by state and keep a clean held-out calibration split (separate from checkpoint selection eval split).
   - Remove any overlap with evaluation benchmarks before training.
   - Cap choice questions at 20 options (GUFO caps top_logprobs at 20).
5. Use training/train_stellar_decider_lora.py as the template and verify the exported F16 GGUF with:
   python training/verify_gguf_lora.py <out.gguf> <gguf_verify.json>
6. Register the new niche LoRA in GUFO at default scale: 0 (do not overwrite or remove existing LoRAs). Fit temperatures on the held-out calibration split with bridge/calibrate_temperatures.py and verify with a live /v1/systemone smoke test.
```
