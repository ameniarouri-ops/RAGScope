"""Deterministic lexical baseline metrics; these are proxies, not semantic judgments."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _coverage(target: list[str], evidence: list[str]) -> float | None:
    if not target:
        return None
    target_counts, evidence_counts = Counter(target), Counter(evidence)
    matched = sum(min(count, evidence_counts[token]) for token, count in target_counts.items())
    return matched / sum(target_counts.values())


def _f1(reference: list[str], prediction: list[str]) -> float | None:
    if not reference or not prediction:
        return None
    precision, recall = _coverage(prediction, reference), _coverage(reference, prediction)
    if precision is None or recall is None or precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_record(record: dict[str, Any]) -> dict[str, Any]:
    question_tokens = tokenize(record["question"])
    answer_tokens = tokenize(record["answer"])
    context_tokens = tokenize(" ".join(record["contexts"]))
    reference = record.get("reference")
    reference_tokens = tokenize(reference) if reference else []
    return {
        "id": record["id"],
        "answer_token_f1": _f1(reference_tokens, answer_tokens),
        "question_coverage": _coverage(question_tokens, answer_tokens),
        "context_relevance": _coverage(question_tokens, context_tokens),
        "context_coverage": _coverage(reference_tokens, context_tokens),
    }


def evaluate_dataset(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [evaluate_record(record) for record in records]
