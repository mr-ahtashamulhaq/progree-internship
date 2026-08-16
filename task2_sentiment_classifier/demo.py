"""Run the Task 2 classifier and save evaluation artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentiment_classifier import load_dataset, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=None, help="CSV with text and label columns")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--test-size", type=float, default=0.25)
    args = parser.parse_args()

    data = load_dataset(args.csv)
    model, result = train_and_evaluate(data, test_size=args.test_size)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = model.save_confusion_matrix(result, args.output_dir / "confusion_matrix.png")
    summary = {
        "rows": int(len(data)),
        "labels": result.labels,
        "macro_f1": result.macro_f1,
        "weighted_f1": result.weighted_f1,
        "confusion_matrix": result.confusion.tolist(),
        "report": result.report,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Rows: {len(data)}")
    print(f"Labels: {', '.join(result.labels)}")
    print(f"Macro F1: {result.macro_f1:.3f}")
    print(f"Weighted F1: {result.weighted_f1:.3f}")
    print(f"Confusion matrix: {matrix_path}")
    print(f"Metrics: {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
