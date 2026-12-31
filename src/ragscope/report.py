"""Report aggregation and serialization."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    names = ["answer_token_f1", "question_coverage", "context_relevance", "context_coverage"]
    metrics: dict[str, Any] = {}
    for name in names:
        values = [row[name] for row in results if row[name] is not None]
        metrics[name] = {
            "mean": round(sum(values) / len(values), 4) if values else None,
            "scored_examples": len(values),
        }
    return {"example_count": len(results), "metrics": metrics}


def write_report(results: list[dict[str, Any]], output_path: str | Path) -> tuple[Path, Path]:
    json_path = Path(output_path)
    csv_path = json_path.with_suffix(".csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summarize(results), "results": results}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    columns = list(results[0].keys()) if results else []
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        if columns:
            writer.writeheader()
            writer.writerows(results)
    return json_path, csv_path
