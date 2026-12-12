"""Write label, sentence, and pair statistics for the train/dev/test files, plus a label figure."""

import argparse
from pathlib import Path

import pandas as pd

from druglink.config import load_config
from druglink.data.loaders import read_jsonl
from druglink.data.stats import SPLIT_ORDER, format_stats, plot_label_distribution
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Save results/data_stats.md and reports/figures/label_distribution.png."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    paths = load_config(args.config)["paths"]
    records = pd.concat(
        [read_jsonl(Path(paths["processed_dir"]) / f"{split}.jsonl") for split in SPLIT_ORDER],
        ignore_index=True,
    )

    report = format_stats(records)
    report_path = Path(paths["results_dir"]) / "data_stats.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    figure_path = Path(paths["figures_dir"]) / "label_distribution.png"
    plot_label_distribution(records, figure_path)

    logger.info("Saved %s and %s", report_path, figure_path)
    print(report)


if __name__ == "__main__":
    main()
