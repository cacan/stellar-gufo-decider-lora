"""Standalone unit tests for gufo-systemone-lora bridge and prompt contract."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_DIR = REPO_ROOT / "bridge"
if str(BRIDGE_DIR) not in sys.path:
    sys.path.insert(0, str(BRIDGE_DIR))

import calibrate_temperatures as calib_mod  # noqa: E402
import gufo_systemone_bridge as bridge_mod  # noqa: E402
import prompt_format  # noqa: E402


def test_choice_prompt_and_20_option_cap() -> None:
    criteria = {
        "returns": "Refunds and exchanges",
        "shipping": "Delays and lost parcels",
        "billing": "Card charges",
        "account": "Login issues",
    }
    msgs_a, cands_a, map_a = prompt_format.build_question_prompt(
        "Wrong item.", "choice", "Which team?", criteria, rng=random.Random(7)
    )
    msgs_b, cands_b, map_b = prompt_format.build_question_prompt(
        "Wrong item.", "choice", "Which team?", criteria, rng=random.Random(7)
    )
    assert cands_a == ["A", "B", "C", "D"]
    assert msgs_a == msgs_b and map_a == map_b
    assert msgs_a[1]["content"].startswith("State:\nWrong item.")

    with pytest.raises(ValueError, match="at most 20"):
        prompt_format.build_question_prompt(
            "s", "choice", "q", {f"k{i}": f"d{i}" for i in range(21)}
        )


def test_noul_shuffle_and_score_prompt() -> None:
    orders = {
        tuple(prompt_format.build_question_prompt("s", "noul", "q?", rng=random.Random(i))[1])
        for i in range(20)
    }
    assert orders == {("Y", "N"), ("N", "Y")}

    _, cands, tok_map = prompt_format.build_question_prompt(
        "Glitch.", "score", "Severity?", ["low", "mid", "high"]
    )
    assert cands == ["0", "1", "2"]
    assert tok_map == {"0": 0, "1": 1, "2": 2}


def test_multi_question_prompt_and_bridge_positions() -> None:
    questions = {
        "team": {"type": "choice", "instructions": "Route?", "criteria": {"billing": "Pay", "ship": "Del"}},
        "urgent": {"type": "noul", "instructions": "Urgent?"},
        "severity": {"type": "score", "instructions": "Severity?", "criteria": ["low", "mid", "high"]},
    }
    msgs, specs, grammar = prompt_format.build_multi_question_prompt("Double charged.", questions)
    assert len(specs) == 3
    assert msgs[1]["content"].startswith("State:\nDouble charged.")
    assert grammar == 'root ::= ("A" | "B") "\\n" ("Y" | "N") "\\n" ("0" | "1" | "2")'

    b = bridge_mod.GufoSystemOneBridge(adapter_id=6, adapter_scale=1.0, multi_question=True)
    calls: list[dict[str, Any]] = []

    def fake_call(messages, adapter_id, *, max_tokens=1, grammar=None):
        calls.append({"adapter_id": adapter_id, "max_tokens": max_tokens, "grammar": grammar})
        return {
            "choices": [
                {
                    "logprobs": {
                        "content": [
                            {"token": "A", "logprob": -0.1, "top_logprobs": [{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.4}]},
                            {"token": "\n", "logprob": -0.0, "top_logprobs": [{"token": "\n", "logprob": -0.0}]},
                            {"token": "Y", "logprob": -0.2, "top_logprobs": [{"token": "Y", "logprob": -0.2}, {"token": "N", "logprob": -1.7}]},
                            {"token": "\n", "logprob": -0.0, "top_logprobs": [{"token": "\n", "logprob": -0.0}]},
                            {"token": "2", "logprob": -0.3, "top_logprobs": [{"token": "2", "logprob": -0.3}, {"token": "1", "logprob": -1.5}, {"token": "0", "logprob": -4.0}]},
                        ]
                    }
                }
            ],
            "usage": {"prompt_tokens": 110, "completion_tokens": 5},
        }

    b._call_gufo = fake_call  # type: ignore[method-assign]
    resp = b.handle_systemone({"model": "qwen4-35b-a3b", "state": "Double charged.", "questions": questions})
    assert len(calls) == 1 and calls[0]["max_tokens"] == 5
    assert resp["answers"]["team"]["choice"] == "billing"
    assert math.isclose(sum(resp["answers"]["team"]["probabilities"].values()), 1.0, abs_tol=1e-4)
    assert resp["answers"]["urgent"]["noul"] > 0.7
    assert 1.5 < resp["answers"]["severity"]["score"] <= 2.0
    assert resp["usage"] == {"input_tokens": 110, "output_tokens": 0}


def test_fail_closed_and_noul_bias_calibration() -> None:
    resp = {
        "choices": [
            {
                "logprobs": {
                    "content": [
                        {"token": "A", "logprob": -0.01, "top_logprobs": [{"token": "A", "logprob": -0.01}, {"token": "B", "logprob": -5.0}]}
                    ]
                }
            }
        ]
    }
    with pytest.raises(bridge_mod.CandidateLogprobMissingError, match="Missing candidate logprobs at pos 0"):
        bridge_mod.extract_candidate_logprobs(resp, ["A", "B", "C"])

    samples = [([0.0, -1.5], 1)] * 6 + [([0.0, -1.5], 0)] * 4
    fit = calib_mod.fit_noul_platt(samples)
    assert fit["noul_bias"] < 0.0
    assert fit["nll_after"] < fit["nll_before"]
