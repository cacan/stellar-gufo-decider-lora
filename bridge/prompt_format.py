#!/usr/bin/env python3
"""Shared prompt contract for Qwen4-35B-A3B GUFO JEV SystemOne LoRA PoC.

Used by both dataset construction (build_dataset.py) and the stateless
GUFO /v1/systemone bridge (gufo_systemone_bridge.py) so training and
serving prompts stay byte-identical.
"""

from __future__ import annotations

import random
from typing import Any, Mapping, Sequence

SYSTEM_PROMPT = (
    "You are a System 1 typed-decision classifier. "
    "Respond with exactly one candidate token and nothing else."
)

CHOICE_TOKENS = tuple(chr(ord("A") + i) for i in range(20))
NOUL_TOKENS = ("N", "Y")  # index 0 = False, index 1 = True
SCORE_TOKENS = tuple(str(i) for i in range(10))


def build_question_prompt(
    state: str,
    kind: str,
    instructions: str,
    criteria: Any = None,
    *,
    rng: random.Random | None = None,
) -> tuple[list[dict[str, str]], list[str], dict[str, Any]]:
    """Build chat messages, candidate tokens, and token->label mapping.

    The state block is placed first in the user message so GUFO's prefix/KV
    cache can reuse the encoded state across multiple questions on the same
    ``/v1/systemone`` request.

    Parameters
    ----------
    state:
        Shared case context / state text.
    kind:
        One of ``"choice"``, ``"noul"``, or ``"score"``.
    instructions:
        Question text for this decision.
    criteria:
        - For ``choice``: mapping of ``{label_key: description}``.
        - For ``noul``: optional mapping ``{"false": ..., "true": ...}`` or None.
        - For ``score``: sequence of ordered level descriptions (0-indexed).
    rng:
        Optional ``random.Random`` instance. When provided and ``kind == "choice"``,
        option presentation order is shuffled deterministically.

    Returns
    -------
    (messages, candidate_tokens, token_to_label)
        - ``messages``: list of ``{"role", "content"}`` dicts (system + user).
        - ``candidate_tokens``: ordered single-token strings expected from the model.
        - ``token_to_label``: mapping from each candidate token to its API label
          (choice key string, bool for noul, or int level index for score).
    """
    normalized_kind = kind.strip().lower()
    option_lines: list[str] = []
    candidate_tokens: list[str] = []
    token_to_label: dict[str, Any] = {}

    if normalized_kind == "choice":
        if not isinstance(criteria, Mapping) or len(criteria) < 2:
            raise ValueError("choice criteria must be a mapping with at least 2 options")
        if len(criteria) > len(CHOICE_TOKENS):
            raise ValueError(f"choice supports at most {len(CHOICE_TOKENS)} options, got {len(criteria)}")
        items = [(str(k), str(v)) for k, v in criteria.items()]
        if rng is not None:
            rng.shuffle(items)
        for idx, (label_key, desc) in enumerate(items):
            tok = CHOICE_TOKENS[idx]
            candidate_tokens.append(tok)
            token_to_label[tok] = label_key
            option_lines.append(f"{tok}: {desc}")

    elif normalized_kind == "noul":
        false_desc = "No / false"
        true_desc = "Yes / true"
        if isinstance(criteria, Mapping):
            if "false" in criteria:
                false_desc = str(criteria["false"])
            if "true" in criteria:
                true_desc = str(criteria["true"])
        noul_items: list[tuple[str, bool, str]] = [
            ("Y", True, true_desc),
            ("N", False, false_desc),
        ]
        if rng is not None:
            rng.shuffle(noul_items)
        candidate_tokens = [tok for tok, _, _ in noul_items]
        token_to_label = {tok: lbl for tok, lbl, _ in noul_items}
        option_lines = [f"{tok}: {desc}" for tok, _, desc in noul_items]

    elif normalized_kind == "score":
        if not isinstance(criteria, Sequence) or isinstance(criteria, (str, bytes)) or len(criteria) < 2:
            raise ValueError("score criteria must be a sequence with at least 2 ordered levels")
        if len(criteria) > len(SCORE_TOKENS):
            raise ValueError(f"score supports at most {len(SCORE_TOKENS)} levels, got {len(criteria)}")
        for idx, desc in enumerate(criteria):
            tok = SCORE_TOKENS[idx]
            candidate_tokens.append(tok)
            token_to_label[tok] = idx
            option_lines.append(f"{tok}: {desc}")

    else:
        raise ValueError(f"Unsupported question kind: {kind!r}")

    options_block = "\n".join(option_lines)
    valid_list = ", ".join(candidate_tokens)
    user_content = (
        f"State:\n{state}\n\n"
        f"Question ({normalized_kind}): {instructions}\n"
        f"Options:\n{options_block}\n\n"
        f"Answer with a single token ({valid_list}):"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return messages, candidate_tokens, token_to_label


def build_multi_question_prompt(
    state: str,
    questions: Mapping[str, Mapping[str, Any]],
    *,
    rng: random.Random | None = None,
) -> tuple[list[dict[str, str]], list[tuple[str, str, list[str], dict[str, Any]]], str]:
    """Build one shared prompt for K questions separated by newline tokens.

    Verified on Qwen4 ``tokenizer-compat`` that ``\\n`` (token ID 198) has zero
    BPE merges with all candidate tokens (``A``-``T``, ``Y``, ``N``, ``0``-``9``),
    so answer positions are deterministically locked at ``0, 2, 4, ..., 2*(K-1)``.
    """
    if not questions:
        raise ValueError("questions must be non-empty")

    blocks: list[str] = []
    specs: list[tuple[str, str, list[str], dict[str, Any]]] = []
    grammar_parts: list[str] = []

    for q_idx, (qid, q) in enumerate(questions.items(), start=1):
        if not isinstance(q, Mapping):
            raise ValueError(f"Question {qid!r} must be an object")
        kind = str(q.get("type", "")).strip().lower()
        instructions = str(q.get("instructions", "")).strip()
        criteria = q.get("criteria")
        if not instructions:
            raise ValueError(f"Question {qid!r} is missing 'instructions'")

        single_msgs, candidate_tokens, token_to_label = build_question_prompt(
            state, kind, instructions, criteria, rng=rng
        )
        # Reuse the exact Options section from build_question_prompt.
        tail = single_msgs[1]["content"].split("\n\nQuestion (", 1)[1]
        opt_section = tail.split("\n\nAnswer with a single token", 1)[0]
        blocks.append(f"Q{q_idx} ({opt_section}")
        specs.append((str(qid), kind, candidate_tokens, token_to_label))
        alts = " | ".join(f'"{t}"' for t in candidate_tokens)
        grammar_parts.append(f"({alts})")

    k = len(specs)
    user_content = (
        f"State:\n{state}\n\n"
        + "\n\n".join(blocks)
        + f"\n\nAnswer with exactly {k} lines (one token per line for Q1..Q{k}):"
    )
    messages = [
        {
            "role": "system",
            "content": "You are a System 1 typed-decision classifier. Output one candidate token per line and nothing else.",
        },
        {"role": "user", "content": user_content},
    ]
    grammar = 'root ::= ' + ' "\\n" '.join(grammar_parts)
    return messages, specs, grammar
