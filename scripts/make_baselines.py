"""Write sanity-check baseline predictions for dev and test, and run metadata for test."""

import argparse
from pathlib import Path

from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.eval.baselines import baseline_run_meta, make_baselines
from druglink.eval.predictions import (
    EVAL_SPLITS,
    predictions_dir,
    write_predictions,
    write_run_meta,
)
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write all-none, majority-positive, and random baselines and their run metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config["seed"]
    runs_dir = Path(config["paths"]["runs_dir"])
    # Baselines learn only from train labels, never from the split they predict.
    train_labels = load_split("train", args.config)["label"]
    written = []
    for split in EVAL_SPLITS:
        pair_ids = load_split(split, args.config)["pair_id"]
        out_dir = predictions_dir(split, args.config)
        for stem, preds in make_baselines(pair_ids, train_labels, seed).items():
            path = out_dir / f"{stem}.csv"
            write_predictions(preds, path)
            logger.info("Wrote %d %s predictions to %s", len(preds), split, path)
            written.append(path)
            # runs/ is keyed by file stem only, so it holds metadata for test runs.
            if split == "test":
                run_path = runs_dir / f"{stem}.json"
                write_run_meta(baseline_run_meta(stem, split, len(preds)), run_path)
                written.append(run_path)
    print(f"Wrote {len(written)} baseline files.")


if __name__ == "__main__":
    main()
