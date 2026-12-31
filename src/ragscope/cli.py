"""Command-line interface for RAGScope."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ragscope.dataset import DatasetError, load_dataset
from ragscope.metrics import evaluate_dataset
from ragscope.ragas_backend import evaluate_with_ragas
from ragscope.report import summarize, write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragscope", description="Evaluate RAG datasets.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="Validate a JSONL dataset.")
    validate_parser.add_argument("dataset")
    evaluate_parser = subparsers.add_parser("evaluate", help="Evaluate a JSONL dataset.")
    evaluate_parser.add_argument("dataset")
    evaluate_parser.add_argument("--out", default="reports/evaluation.json")
    evaluate_parser.add_argument(
        "--ragas", action="store_true", help="Also run optional Ragas metrics."
    )
    return parser

def main() -> None:
    args = build_parser().parse_args()
    try:
        records = load_dataset(args.dataset)
        if args.command == "validate":
            print(f"Valid dataset: {len(records)} example(s).")
            return
        results = evaluate_dataset(records)
        json_path, csv_path = write_report(results, args.out)
        print(json.dumps(summarize(results), indent=2))
        print(f"JSON report: {json_path}")
        print(f"CSV report:  {csv_path}")
        if args.ragas:
            ragas_results = evaluate_with_ragas(records)
            ragas_path = Path(args.out).with_name(f"{Path(args.out).stem}_ragas.json")
            ragas_path.write_text(
                json.dumps(ragas_results, indent=2, default=str), encoding="utf-8"
            )
            print(f"Ragas report: {ragas_path}")
    except (DatasetError, RuntimeError, OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
