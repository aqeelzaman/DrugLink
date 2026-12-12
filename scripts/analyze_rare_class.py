"""Write the rare-class report: per-class scores vs train frequency and where int pairs go."""

import argparse

from druglink.analysis.rare_class import run_rare_class
from druglink.eval.predictions import EVAL_SPLITS
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write results/rare_class.md and print it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=EVAL_SPLITS, default="test", help="Split to score.")
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    path = run_rare_class(args.split, args.config)
    logger.info("Wrote %s", path)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
