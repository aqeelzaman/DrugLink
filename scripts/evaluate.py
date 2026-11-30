"""Validate one prediction file, then print its metrics, per-class table, and confusion matrix."""

import argparse
import sys
from pathlib import Path

from druglink.data.loaders import load_split
from druglink.eval.metrics import align, compute_metrics, confusion, format_report
from druglink.eval.predictions import EVAL_SPLITS, read_predictions
from druglink.eval.validate import validate_predictions
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Score a prediction CSV against the gold labels of one split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pred_file", type=Path, help="Prediction CSV to score.")
    parser.add_argument("--split", choices=EVAL_SPLITS, default="test", help="Gold split.")
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    gold_df = load_split(args.split, args.config)
    problems = validate_predictions(args.pred_file, gold_df)
    if problems:
        for problem in problems:
            logger.error(problem)
        sys.exit(f"Not scored: {args.pred_file} failed validation.")

    gold, pred = align(gold_df, read_predictions(args.pred_file))
    report = format_report(compute_metrics(gold, pred), confusion(gold, pred))
    print(f"# {args.pred_file.name} ({args.split}, {len(gold)} pairs)\n\n{report}")


if __name__ == "__main__":
    main()
