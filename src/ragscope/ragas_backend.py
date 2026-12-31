"""Optional Ragas adapter, isolated from the dependency-free baseline."""
from __future__ import annotations

from typing import Any


def evaluate_with_ragas(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "Ragas dependencies are missing. Install with: python -m pip install -e '.[ragas]'"
        ) from exc
    samples = [
        {
            "user_input": row["question"],
            "response": row["answer"],
            "retrieved_contexts": row["contexts"],
        }
        for row in records
    ]
    dataset = EvaluationDataset.from_list(samples)
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
    return result.to_pandas().to_dict(orient="records")
