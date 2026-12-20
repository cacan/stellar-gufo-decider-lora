#!/usr/bin/env python3
"""Stateless HTTP bridge exposing POST /v1/systemone over GUFO + Qwen4 LoRA.

Uses Python stdlib only. Resolves the target LoRA adapter ID dynamically via
``GET {gufo_url}/lora-adapters`` (matching ``--adapter-name``) unless an
explicit ``--adapter-id`` is provided, then scores each question in a single
forward pass via ``POST {gufo_url}/v1/chat/completions`` with:
  - ``max_tokens: 1``
  - ``temperature: 0``
  - ``logprobs: true``
  - ``top_logprobs: 20``
  - ``reasoning_effort: "none"``
  - ``lora: [{"id": <adapter_id>, "scale": <adapter_scale>}]``

Fail-closed: if any candidate token is absent from ``top_logprobs``, the bridge
raises ``CandidateLogprobMissingError`` and returns HTTP 502 instead of silently
substituting 0.0 probability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

from prompt_format import build_multi_question_prompt, build_question_prompt

DEFAULT_GUFO_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL = "qwen4-35b-a3b"
DEFAULT_ADAPTER_NAME = "stellar-decider-v2-qwen4-35b-a3b-f16.gguf"
DEFAULT_TOP_LOGPROBS = 20


class BridgeError(RuntimeError):
    """Base error raised by the GUFO SystemOne bridge."""

    status_code: int = 502


class CandidateLogprobMissingError(BridgeError):
    """Raised when one or more candidate tokens are missing from top_logprobs."""

    status_code = 502


def softmax_scaled(logprobs: list[float], temperature: float = 1.0) -> list[float]:
    """Compute numerically stable temperature-scaled softmax probabilities."""
    if not logprobs:
        raise ValueError("logprobs must be non-empty")
    temp = float(temperature)
    if temp <= 0.0 or not math.isfinite(temp):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    scaled = [lp / temp for lp in logprobs]
    max_val = max(scaled)
    exps = [math.exp(v - max_val) for v in scaled]
    total = sum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("softmax denominator is invalid")
    return [e / total for e in exps]


def load_calibration(path: str | Path | None) -> dict[str, float]:
    """Load optional per-primitive temperature scaling and Platt noul bias."""
    temps = {"choice": 1.0, "noul": 1.0, "score": 1.0, "noul_bias": 0.0}
    if not path:
        return temps
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("temperatures", data)
    for kind in ("choice", "noul", "score"):
        if kind in raw:
            val = float(raw[kind])
            if val <= 0.0 or not math.isfinite(val):
                raise ValueError(f"Invalid temperature for {kind}: {val!r}")
            temps[kind] = val
    if "noul_bias" in data:
        nb = float(data["noul_bias"])
        if not math.isfinite(nb):
            raise ValueError(f"Invalid noul_bias: {nb!r}")
        temps["noul_bias"] = nb
    return temps


def extract_candidate_logprobs_at(
    gufo_response: Mapping[str, Any],
    candidate_tokens: list[str],
    position: int = 0,
) -> list[float]:
    """Extract exact candidate-token logprobs at token index ``position``.

    Fail-closed: raises ``CandidateLogprobMissingError`` if the position is
    absent or if any candidate token is missing from its ``top_logprobs``.
    """
    choices = gufo_response.get("choices")
    if not isinstance(choices, list) or not choices:
        raise BridgeError("GUFO response is missing choices[0]")
    logprobs_obj = choices[0].get("logprobs")
    if not isinstance(logprobs_obj, dict):
        raise BridgeError("GUFO response is missing choices[0].logprobs")
    content = logprobs_obj.get("content")
    if not isinstance(content, list) or len(content) <= position:
        raise BridgeError(
            f"GUFO response is missing choices[0].logprobs.content[{position}] "
            f"(returned {len(content) if isinstance(content, list) else 0} tokens)"
        )
    top_entries = content[position].get("top_logprobs")
    if not isinstance(top_entries, list) or not top_entries:
        raise BridgeError(f"GUFO response is missing top_logprobs at position {position}")

    tok_to_lp: dict[str, float] = {}
    for entry in top_entries:
        if not isinstance(entry, dict):
            continue
        tok = entry.get("token")
        lp = entry.get("logprob")
        if isinstance(tok, str) and isinstance(lp, (int, float)) and math.isfinite(lp):
            val = float(lp)
            if tok not in tok_to_lp or val > tok_to_lp[tok]:
                tok_to_lp[tok] = val

    missing = [tok for tok in candidate_tokens if tok not in tok_to_lp]
    if missing:
        returned = sorted(tok_to_lp.keys())
        raise CandidateLogprobMissingError(
            f"Missing candidate logprobs at pos {position} for {missing}; refusing approximate scores. "
            f"Returned tokens ({len(returned)}): {returned}"
        )

    return [tok_to_lp[tok] for tok in candidate_tokens]


def extract_candidate_logprobs(
    gufo_response: Mapping[str, Any],
    candidate_tokens: list[str],
) -> list[float]:
    """Extract exact candidate-token logprobs from position 0 of a GUFO reply."""
    return extract_candidate_logprobs_at(gufo_response, candidate_tokens, position=0)


def format_typed_answer(
    kind: str,
    candidate_tokens: list[str],
    token_to_label: Mapping[str, Any],
    candidate_logprobs: list[float],
    *,
    temperature: float = 1.0,
    noul_bias: float = 0.0,
) -> dict[str, Any]:
    """Convert raw candidate logprobs into a strict /v1/systemone answer object."""
    normalized_kind = kind.strip().lower()

    if normalized_kind == "noul":
        lp_by_bool = {bool(token_to_label[tok]): float(lp) for tok, lp in zip(candidate_tokens, candidate_logprobs)}
        temp = float(temperature)
        if temp <= 0.0 or not math.isfinite(temp):
            raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
        logit = (lp_by_bool[True] - lp_by_bool[False]) / temp + float(noul_bias)
        if logit >= 0:
            z = math.exp(-logit)
            p_true = 1.0 / (1.0 + z)
        else:
            z = math.exp(logit)
            p_true = z / (1.0 + z)
        return {
            "type": "noul",
            "noul": round(p_true, 6),
        }

    probs = softmax_scaled(candidate_logprobs, temperature=temperature)

    if normalized_kind == "choice":
        prob_map = {str(token_to_label[tok]): round(p, 6) for tok, p in zip(candidate_tokens, probs)}
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        best_label = str(token_to_label[candidate_tokens[best_idx]])
        return {
            "type": "choice",
            "choice": best_label,
            "probabilities": prob_map,
        }

    if normalized_kind == "score":
        prob_map = {str(int(token_to_label[tok])): round(p, 6) for tok, p in zip(candidate_tokens, probs)}
        expected = sum(float(int(token_to_label[tok])) * p for tok, p in zip(candidate_tokens, probs))
        return {
            "type": "score",
            "score": round(expected, 6),
            "probabilities": prob_map,
        }

    raise ValueError(f"Unsupported question kind: {kind!r}")


class GufoSystemOneBridge:
    """Thin client wrapper connecting /v1/systemone to a GUFO LoRA endpoint."""

    def __init__(
        self,
        *,
        gufo_url: str = DEFAULT_GUFO_URL,
        model: str = DEFAULT_MODEL,
        adapter_name: str = DEFAULT_ADAPTER_NAME,
        adapter_id: int | None = None,
        adapter_scale: float = 1.0,
        calibration: dict[str, float] | None = None,
        timeout: float = 60.0,
        top_logprobs: int = DEFAULT_TOP_LOGPROBS,
        max_questions: int = 16,
        max_in_flight: int = 2,
        multi_question: bool = False,
    ) -> None:
        self.gufo_url = gufo_url.rstrip("/")
        self.model = model
        self.adapter_name = adapter_name
        self.explicit_adapter_id = adapter_id
        self.adapter_scale = float(adapter_scale)
        self.calibration = calibration or {"choice": 1.0, "noul": 1.0, "score": 1.0}
        self.timeout = float(timeout)
        self.top_logprobs = int(top_logprobs)
        self.max_questions = int(max_questions)
        self.max_in_flight = max(1, int(max_in_flight))
        self.multi_question = bool(multi_question)
        self._semaphore = threading.Semaphore(self.max_in_flight)

    def resolve_adapter_id(self) -> int:
        if self.explicit_adapter_id is not None:
            return self.explicit_adapter_id
        url = f"{self.gufo_url}/lora-adapters"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                adapters = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise BridgeError(f"Failed to query GUFO /lora-adapters: {exc}") from exc

        if not isinstance(adapters, list):
            raise BridgeError("GUFO /lora-adapters did not return a list")

        for item in adapters:
            path = str(item.get("path", ""))
            if self.adapter_name in path and "id" in item:
                return int(item["id"])
        raise BridgeError(
            f"Adapter matching {self.adapter_name!r} not found in GUFO /lora-adapters "
            f"(available count={len(adapters)})"
        )

    def _call_gufo(
        self,
        messages: list[dict[str, str]],
        adapter_id: int,
        *,
        max_tokens: int = 1,
        grammar: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "reasoning_effort": "none",
            "lora": [{"id": adapter_id, "scale": self.adapter_scale}],
        }
        if grammar is not None:
            payload["grammar"] = grammar
        req = urllib.request.Request(
            f"{self.gufo_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise BridgeError(f"GUFO returned HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise BridgeError(f"GUFO request failed: {exc}") from exc

    def _call_gufo_single_token(
        self,
        messages: list[dict[str, str]],
        adapter_id: int,
    ) -> dict[str, Any]:
        return self._call_gufo(messages, adapter_id, max_tokens=1, grammar=None)

    def handle_systemone(self, body: Mapping[str, Any]) -> dict[str, Any]:
        state = body.get("state")
        questions = body.get("questions")
        if not isinstance(state, str) or not isinstance(questions, Mapping) or not questions:
            raise ValueError("Request must contain string 'state' and non-empty object 'questions'")
        if len(questions) > self.max_questions:
            raise ValueError(
                f"Too many questions in request ({len(questions)}); max_questions={self.max_questions}"
            )

        with self._semaphore:
            adapter_id = self.resolve_adapter_id()
            answers: dict[str, Any] = {}
            total_input_tokens = 0

            if self.multi_question and len(questions) > 1:
                messages, specs, grammar = build_multi_question_prompt(state, questions, rng=None)
                max_tokens = 2 * len(specs) - 1
                gufo_resp = self._call_gufo(messages, adapter_id, max_tokens=max_tokens, grammar=grammar)
                for idx, (qid, kind, candidate_tokens, token_to_label) in enumerate(specs):
                    cand_lps = extract_candidate_logprobs_at(gufo_resp, candidate_tokens, position=2 * idx)
                    temp = self.calibration.get(kind, 1.0)
                    nb = self.calibration.get("noul_bias", 0.0) if kind == "noul" else 0.0
                    answers[qid] = format_typed_answer(
                        kind, candidate_tokens, token_to_label, cand_lps, temperature=temp, noul_bias=nb
                    )
                usage = gufo_resp.get("usage")
                if isinstance(usage, Mapping):
                    total_input_tokens = int(usage.get("prompt_tokens", 0) or 0)
            else:
                for qid, q in questions.items():
                    if not isinstance(q, Mapping):
                        raise ValueError(f"Question {qid!r} must be an object")
                    kind = str(q.get("type", "")).strip().lower()
                    instructions = str(q.get("instructions", "")).strip()
                    criteria = q.get("criteria")
                    if not instructions:
                        raise ValueError(f"Question {qid!r} is missing 'instructions'")

                    messages, candidate_tokens, token_to_label = build_question_prompt(
                        state, kind, instructions, criteria, rng=None
                    )
                    gufo_resp = self._call_gufo_single_token(messages, adapter_id)
                    cand_lps = extract_candidate_logprobs(gufo_resp, candidate_tokens)
                    temp = self.calibration.get(kind, 1.0)
                    nb = self.calibration.get("noul_bias", 0.0) if kind == "noul" else 0.0
                    answers[str(qid)] = format_typed_answer(
                        kind, candidate_tokens, token_to_label, cand_lps, temperature=temp, noul_bias=nb
                    )
                    usage = gufo_resp.get("usage")
                    if isinstance(usage, Mapping):
                        total_input_tokens += int(usage.get("prompt_tokens", 0) or 0)

        return {
            "model": str(body.get("model") or self.model),
            "answers": answers,
            "usage": {
                "input_tokens": total_input_tokens,
                "output_tokens": 0,
            },
        }


def make_handler(bridge: GufoSystemOneBridge) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "model": bridge.model,
                        "adapter_name": bridge.adapter_name,
                        "adapter_id": bridge.explicit_adapter_id,
                        "adapter_scale": bridge.adapter_scale,
                        "calibration": bridge.calibration,
                    },
                )
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/systemone":
                self._send_json(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                result = bridge.handle_systemone(body)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except BridgeError as exc:
                self._send_json(exc.status_code, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(500, {"error": f"internal_error: {exc}"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Stateless GUFO /v1/systemone bridge for Qwen4 LoRA.")
    parser.add_argument("--host", default=os.environ.get("BRIDGE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", os.environ.get("BRIDGE_PORT", "8096"))))
    parser.add_argument("--gufo-url", default=os.environ.get("GUFO_URL", DEFAULT_GUFO_URL))
    parser.add_argument("--model", default=os.environ.get("GUFO_MODEL", DEFAULT_MODEL))
    parser.add_argument("--adapter-name", default=os.environ.get("GUFO_ADAPTER_NAME", DEFAULT_ADAPTER_NAME))
    parser.add_argument("--adapter-id", type=int, default=None)
    parser.add_argument("--adapter-scale", type=float, default=float(os.environ.get("GUFO_ADAPTER_SCALE", "1.0")))
    parser.add_argument("--calibration-file", default=os.environ.get("CALIBRATION_FILE") or None)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--top-logprobs", type=int, default=DEFAULT_TOP_LOGPROBS)
    parser.add_argument("--max-questions", type=int, default=16)
    parser.add_argument("--max-in-flight", type=int, default=int(os.environ.get("MAX_IN_FLIGHT", "1")))
    parser.add_argument("--multi-question", action="store_true")
    args = parser.parse_args()

    calibration = load_calibration(args.calibration_file)
    bridge = GufoSystemOneBridge(
        gufo_url=args.gufo_url,
        model=args.model,
        adapter_name=args.adapter_name,
        adapter_id=args.adapter_id,
        adapter_scale=args.adapter_scale,
        calibration=calibration,
        timeout=args.timeout,
        top_logprobs=args.top_logprobs,
        max_questions=args.max_questions,
        max_in_flight=args.max_in_flight,
        multi_question=args.multi_question,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(bridge))
    print(f"GUFO SystemOne bridge listening on http://{args.host}:{args.port} -> {args.gufo_url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
