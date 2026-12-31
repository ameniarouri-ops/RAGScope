from ragscope.metrics import evaluate_dataset, evaluate_record
from ragscope.report import summarize


def sample():
    return {
        "id": "one",
        "question": "What is MQTT topic?",
        "answer": "An MQTT topic routes a message.",
        "contexts": ["A topic routes MQTT messages to subscribers."],
        "reference": "An MQTT topic routes a message.",
        "reference_contexts": [],
    }


def test_exact_answer_has_perfect_f1():
    assert evaluate_record(sample())["answer_token_f1"] == 1.0


def test_context_coverage_is_computed():
    result = evaluate_record(sample())
    assert 0 < result["context_coverage"] <= 1


def test_missing_reference_returns_null_for_reference_metrics():
    row = sample()
    row["reference"] = None
    result = evaluate_record(row)
    assert result["answer_token_f1"] is None
    assert result["context_coverage"] is None


def test_summary_ignores_unscored_values():
    summary = summarize(evaluate_dataset([sample()]))
    assert summary["example_count"] == 1
    assert summary["metrics"]["answer_token_f1"]["mean"] == 1.0
