"""Dataset loading and validation for RAGScope."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class DatasetError(ValueError):
    """Raised when an evaluation dataset is malformed."""


def validate_record(record: Any, line_number: int) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise DatasetError(f"Line {line_number}: each JSONL row must be an object.")
    for field in ("question", "answer", "contexts"):
        if field not in record:
            raise DatasetError(f"Line {line_number}: missing required field '{field}'.")
    for field in ("question", "answer"):
        if not isinstance(record[field], str) or not record[field].strip():
            raise DatasetError(f"Line {line_number}: '{field}' must be a non-empty string.")
    if not isinstance(record["contexts"], list) or not all(
        isinstance(x, str) for x in record["contexts"]
    ):
        raise DatasetError(f"Line {line_number}: 'contexts' must be a list of strings.")
    if record.get("reference") is not None and not isinstance(record["reference"], str):
        raise DatasetError(f"Line {line_number}: 'reference' must be a string or null.")
    if "reference_contexts" in record and (
        not isinstance(record["reference_contexts"], list)
        or not all(isinstance(x, str) for x in record["reference_contexts"])
    ):
        raise DatasetError(f"Line {line_number}: 'reference_contexts' must be a list of strings.")
    normalized = dict(record)
    normalized.setdefault("id", f"row-{line_number}")
    normalized.setdefault("reference", None)
    normalized.setdefault("reference_contexts", [])
    return normalized


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise DatasetError(f"Dataset file not found: {dataset_path}")
    records: list[dict[str, Any]] = []
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                parsed = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"Line {line_number}: invalid JSON ({exc.msg}).") from exc
            records.append(validate_record(parsed, line_number))
    if not records:
        raise DatasetError("Dataset is empty; add at least one JSONL record.")
    return records
