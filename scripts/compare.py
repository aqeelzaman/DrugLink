"""Score all prediction files and write the main, per-class, significance, and cost tables."""

import argparse
from pathlib import Path

from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.eval.predictions import EVAL_SPLITS
from druglink.eval.tables import build_tables, write_tables
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write the tables to results/ and print the main table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=EVAL_SPLITS, default="test", help="Split to score.")
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    results_dir = Path(load_config(args.config)["paths"]["results_dir"])
    # Dev tables get a suffix so they never overwrite the test results.
    suffix = "" if args.split == "test" else f"_{args.split}"
    tables = build_tables(args.split, args.config)
    markdown = write_tables(tables, load_split(args.split, args.config), results_dir, suffix)
    logger.info("Wrote %d tables to %s", len(tables), results_dir)
    print(f"# Main table ({args.split})\n\n{markdown['main_table']}")


if __name__ == "__main__":
    main()
