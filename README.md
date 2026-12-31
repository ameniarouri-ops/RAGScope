# RAGScope

[![CI](https://github.com/ameniarouri-ops/RAGScope/actions/workflows/ci.yml/badge.svg)](https://github.com/ameniarouri-ops/RAGScope/actions/workflows/ci.yml)

RAGScope is a practical evaluation lab for Retrieval-Augmented Generation (RAG) systems. It loads JSONL examples, validates them, computes transparent baseline quality signals, and writes JSON/CSV reports. An optional Ragas backend provides model-based metrics.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
ragscope validate data/sample.jsonl
ragscope evaluate data/sample.jsonl --out reports/sample.json
```

## Input format

One JSON object per line. Required fields: `question`, `answer`, and `contexts` (a list of retrieved passages). Optional fields: `id`, `reference`, and `reference_contexts`.

```json
{"id":"mqtt-01","question":"What identifies an MQTT message destination?","answer":"An MQTT topic identifies the destination.","contexts":["Publishers send messages to topics."],"reference":"An MQTT topic identifies the destination."}
```

## Metrics

The dependency-free baseline reports answer token F1, question coverage, context relevance, and context coverage. These are lexical overlap proxies, not semantic judgments or calibrated probabilities. They cannot prove correctness, grounding, or safety.

For model-based evaluation, install the optional extra and run `ragscope evaluate data/sample.jsonl --out reports/ragas.json --ragas`. Configure credentials and model-provider integrations supported by your installed Ragas version. Model-based evaluation may incur API costs. See the Ragas documentation: https://docs.ragas.io/.

## Development

```bash
pytest
ruff check .
```

The GitHub Actions workflow runs tests, linting, dataset validation, and a sample evaluation.

## License

MIT
