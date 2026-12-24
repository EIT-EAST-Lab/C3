# -*- coding: utf-8 -*-
"""SearchEnv reward: HotpotQA's exact match of the Answerer's answer.

Registry contract (see envs/registry.py):
  score_search(*, prediction: str, label: str | None = None, meta: dict | None = None) -> (reward, info)

The answer is the text of the last <answer>...</answer> pair of the prediction, else its last non-empty line, once the
end-of-turn token's text is taken off its end (a message the generation path records keeps it, retrieval.py). The
answer and the gold answer (label) go through normalize_answer of HotpotQA's own evaluation script
(hotpot_evaluate_v1.py of https://github.com/hotpotqa/hotpot, Apache License 2.0: lower case, no punctuation, no
articles a/an/the, whitespace collapsed); equal gives 1, else 0. info holds the script's F1 of the two (f1_score) and
whether the answer came from an <answer> pair (answer_tag).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, Optional, Tuple

from c3.envs.search.retrieval import last_pair
from c3.utils.text_sanitize import without_end_of_turn


def normalize_answer(s):
    """hotpot_evaluate_v1.py's normalize_answer, as it is."""

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth):
    """hotpot_evaluate_v1.py's f1_score, as it is: (f1, precision, recall)."""
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def answer_of(message: str) -> Tuple[str, bool]:
    """The answer of a message, and whether it is the text of an <answer> pair (else the last non-empty line)."""
    text = without_end_of_turn(message)
    inside = last_pair(text, "<answer>", "</answer>")
    if inside is not None:
        return inside, True
    lines = [line for line in text.split("\n") if line.strip()]
    return (lines[-1] if lines else ""), False


def score_search(
    *,
    prediction: str,
    label: Optional[str] = None,
    meta: Optional[dict] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Registry entrypoint."""
    meta = meta if isinstance(meta, dict) else {}
    answer, tagged = answer_of(str(prediction or ""))
    gold = "" if label is None else str(label)
    f1, precision, recall = f1_score(answer, gold)
    info = {
        "env_name": "SearchEnv",
        "reward_mode": "hotpotqa_exact_match",
        "answer": answer,
        "answer_tag": tagged,
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "answer_role": meta.get("answer_role"),
        "question_id": meta.get("question_id"),
        "k_id": meta.get("k_id"),
    }
    return float(normalize_answer(answer) == normalize_answer(gold)), info
