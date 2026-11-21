"""Count documents, entities, and pairs in the raw DDI corpus and save a markdown report."""

import argparse
from pathlib import Path

from druglink.config import load_config
from druglink.data.corpus import find_xml_files, format_inspection, inspect_corpus
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Inspect the corpus and write results/corpus_inspection.md."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    files = find_xml_files(config["paths"]["raw_dir"])
    report = format_inspection(inspect_corpus(files))

    out_path = Path(config["paths"]["results_dir"]) / "corpus_inspection.md"
    out_path.write_text(report, encoding="utf-8")
    logger.info("Saved %s", out_path)
    print(report)


if __name__ == "__main__":
    main()
