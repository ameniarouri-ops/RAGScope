import json

import pytest

from ragscope.dataset import DatasetError, load_dataset, validate_record


def test_validate_record_adds_defaults():
    row = validate_record({"question": "What?", "answer": "This.", "contexts": ["A context."]}, 1)
    assert row["id"] == "row-1"
    assert row["reference"] is None
    assert row["reference_contexts"] == []


def test_missing_required_field_is_rejected():
    with pytest.raises(DatasetError, match="missing required field"):
        validate_record({"question": "What?", "contexts": []}, 3)


def test_load_dataset_reads_jsonl(tmp_path):
    path = tmp_path / "examples.jsonl"
    payload = json.dumps({"question": "Q", "answer": "A", "contexts": []}) + "\n"
    path.write_text(payload, encoding="utf-8")
    assert len(load_dataset(path)) == 1


def test_empty_dataset_is_rejected(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(path)
