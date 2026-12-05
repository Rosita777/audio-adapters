"""Metrics for output-only audio-grounded QA experiments."""

from __future__ import annotations

import collections
import re
import string


def normalize_text(text: object) -> str:
    value = str(text or "").lower()
    value = value.translate(str.maketrans("", "", string.punctuation))
    value = re.sub(r"\b(a|an|the)\b", " ", value)
    return " ".join(value.split())


def exact_match(prediction: object, reference: object) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction: object, reference: object) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = collections.Counter(pred_tokens) & collections.Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def contains_target(text: object, target: object) -> float:
    target_norm = normalize_text(target)
    if not target_norm:
        return 0.0
    return float(target_norm in normalize_text(text))
