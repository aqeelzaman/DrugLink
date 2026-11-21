"""Parse the raw DDI corpus into train/dev/test pair files and a small label-balanced sample."""

import argparse
from pathlib import Path

import pandas as pd

from druglink.config import load_config
from druglink.data.corpus import load_corpus
from druglink.data.loaders import write_jsonl
from druglink.data.split import check_no_leakage, make_dev_split, sample_by_label
from druglink.labels import LABELS
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write train_full, train, dev, and test JSONL files plus sample_pairs.jsonl."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    parser.add_argument("--sample-size", type=int, default=30, help="Rows in the sample file.")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    processed = Path(paths["processed_dir"])

    train_full = load_corpus(paths["raw_dir"], "train")
    test = load_corpus(paths["raw_dir"], "test")
    train, dev = make_dev_split(
        train_full, config["split"]["n_folds"], config["split"]["dev_fold"], config["seed"]
    )
    check_no_leakage(train, dev, test)

    splits = {"train_full": train_full, "train": train, "dev": dev, "test": test}
    for name, records in splits.items():
        write_jsonl(records, processed / f"{name}.jsonl")
        logger.info("%s: %d pairs, %s", name, len(records), records["label"].value_counts().to_dict())

    # The sample comes from the final train split so quick tests never touch dev or test.
    sample = sample_by_label(train, args.sample_size, list(LABELS), config["seed"])
    write_jsonl(sample, Path(paths["sample_dir"]) / "sample_pairs.jsonl")

    counts = pd.DataFrame({name: df["label"].value_counts() for name, df in splits.items()})
    counts = counts.reindex(list(LABELS)).fillna(0).astype(int)
    counts.loc["total"] = counts.sum()
    counts.loc["documents"] = [df["doc_id"].nunique() for df in splits.values()]
    print(counts.to_markdown())


if __name__ == "__main__":
    main()
