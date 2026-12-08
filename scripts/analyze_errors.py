"""Compare two test prediction files and export their errors and an annotation sheet."""

import argparse
from pathlib import Path

from druglink.analysis.errors import run_error_analysis
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write error_groups.md, the errors CSV, and annotation_sheet.csv to results/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True, help="Prediction CSV for method A.")
    parser.add_argument("--b", type=Path, required=True, help="Prediction CSV for method B.")
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    paths = run_error_analysis(args.a, args.b, args.config)
    for path in paths.values():
        logger.info("Wrote %s", path)
    print(paths["groups"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
