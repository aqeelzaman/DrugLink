"""Find prediction files, score each one, and summarize scores over seeds."""

import re
from pathlib import Path

import pandas as pd

from druglink.eval.metrics import SUMMARY_KEYS, align, compute_metrics
from druglink.eval.predictions import read_predictions
from druglink.eval.validate import check_predictions
from druglink.labels import POSITIVE_LABELS
from druglink.logging_utils import get_logger

logger = get_logger(__name__)

# Underscores separate the parts, so method and setting may not contain them.
STEM_PATTERN = re.compile(r"(?P<method>[a-z0-9-]+)_(?P<setting>[a-z0-9-]+)_seed(?P<seed>\d+)")
SUMMARY_METRICS: tuple[str, ...] = SUMMARY_KEYS
PER_CLASS_F1: tuple[str, ...] = tuple(f"f1_{label}" for label in POSITIVE_LABELS)
SEED_METRICS: tuple[str, ...] = (
    "micro_precision", "micro_recall", "micro_f1", "macro_f1", "mcc", "detection_precision",
    "detection_recall", "detection_f1", "type_accuracy", *PER_CLASS_F1,
)


def parse_pred_name(path: str | Path) -> dict[str, str | int] | None:
    """Split a file name {method}_{setting}_seed{N}.csv into its parts, or return None."""
    match = STEM_PATTERN.fullmatch(Path(path).stem)
    if match is None:
        return None
    return {"method": match["method"], "setting": match["setting"], "seed": int(match["seed"])}


def discover_predictions(preds_dir: str | Path, split: str) -> pd.DataFrame:
    """List the prediction CSVs directly inside ``preds_dir``, one row per well-named file.

    Subfolders are not searched, so dev files in preds/dev never mix with test files.
    """
    rows = []
    for path in sorted(Path(preds_dir).glob("*.csv")):
        parts = parse_pred_name(path)
        if parts is None:
            logger.warning("Skipping %s: name is not {method}_{setting}_seed{N}.csv", path.name)
            continue
        rows.append({**parts, "split": split, "path": str(path)})
    columns = ["method", "setting", "seed", "split", "path"]
    return pd.DataFrame(rows, columns=columns).sort_values(["method", "setting", "seed"],
                                                           ignore_index=True)


def score_file(path: str | Path, gold_df: pd.DataFrame) -> dict[str, float] | None:
    """Return the summary metrics and per-class F1 for one file, or None if it is invalid."""
    preds = read_predictions(path)
    problems = check_predictions(preds, gold_df)
    if problems:
        logger.warning("Skipping %s: %s", Path(path).name, "; ".join(problems))
        return None
    gold, pred = align(gold_df, preds)
    metrics = compute_metrics(gold, pred)
    per_class = metrics["per_class"]["f1"]
    return {
        **{name: metrics[name] for name in SUMMARY_METRICS},
        **{f"f1_{label}": float(per_class[label]) for label in POSITIVE_LABELS},
    }


def score_all(predictions: pd.DataFrame, gold_df: pd.DataFrame) -> pd.DataFrame:
    """Score every file listed by discover_predictions and return one row per valid file."""
    rows = []
    for file in predictions.itertuples(index=False):
        scores = score_file(file.path, gold_df)
        if scores is not None:
            rows.append({"method": file.method, "setting": file.setting, "seed": file.seed,
                         **scores})
    columns = ["method", "setting", "seed", *SUMMARY_METRICS, *PER_CLASS_F1]
    return pd.DataFrame(rows, columns=columns)


def aggregate_seeds(scores: pd.DataFrame) -> pd.DataFrame:
    """Return the mean and std over seeds for each (method, setting), plus the seed count.

    The std is the sample std (ddof=1), so it is NaN when a method has a single seed.
    """
    grouped = scores.groupby(["method", "setting"], sort=True)
    summary = grouped[list(SEED_METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = grouped["seed"].nunique()
    return summary.reset_index()
