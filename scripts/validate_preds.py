"""Check a prediction CSV (and its run JSON, if present) before committing it."""

import argparse
import sys
from pathlib import Path

from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.eval.predictions import EVAL_SPLITS
from druglink.eval.validate import validate_predictions, validate_run_meta
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Exit with status 1 and list every problem if the files break the contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pred_file", type=Path, help="Prediction CSV, e.g. preds/x_y_seed0.csv")
    parser.add_argument("--split", choices=EVAL_SPLITS, default="test", help="Gold split.")
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    problems = validate_predictions(args.pred_file, load_split(args.split, args.config))
    run_path = Path(load_config(args.config)["paths"]["runs_dir"]) / f"{args.pred_file.stem}.json"
    if run_path.exists():
        problems += [f"{run_path.name}: {p}" for p in validate_run_meta(run_path)]
    else:
        logger.warning("No run metadata found at %s; add it before committing.", run_path)

    for problem in problems:
        logger.error(problem)
    if problems:
        print(f"INVALID: {args.pred_file} has {len(problems)} problem(s).")
        sys.exit(1)
    print(f"OK: {args.pred_file} is valid for the {args.split} split.")


if __name__ == "__main__":
    main()
