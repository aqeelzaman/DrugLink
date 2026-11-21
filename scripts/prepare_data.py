"""Parse the raw DDI corpus into pair JSONL files and a small label-balanced sample."""

import argparse
from pathlib import Path

from druglink.config import load_config
from druglink.data.corpus import load_corpus
from druglink.data.loaders import write_jsonl
from druglink.data.split import sample_by_label
from druglink.labels import LABELS
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write train_full.jsonl, test.jsonl, and sample_pairs.jsonl."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    parser.add_argument("--sample-size", type=int, default=30, help="Rows in the sample file.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    processed = Path(paths["processed_dir"])

    train = load_corpus(paths["raw_dir"], "train")
    test = load_corpus(paths["raw_dir"], "test")
    write_jsonl(train, processed / "train_full.jsonl")
    write_jsonl(test, processed / "test.jsonl")

    # The sample comes from train so quick tests never touch the test set.
    sample = sample_by_label(train, args.sample_size, list(LABELS), config["seed"])
    write_jsonl(sample, Path(paths["sample_dir"]) / "sample_pairs.jsonl")

    logger.info("Wrote files to %s and %s", processed, paths["sample_dir"])
    summary = [f"{name}: {len(df)} pairs\n{df.label.value_counts().to_string()}"
               for name, df in (("train_full", train), ("test", test), ("sample", sample))]
    print("\n\n".join(summary))


if __name__ == "__main__":
    main()
