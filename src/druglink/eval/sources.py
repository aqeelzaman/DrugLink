"""Scores split by corpus source (DrugBank vs MedLine), since the two differ in style and difficulty."""

from pathlib import Path

import pandas as pd

from druglink.eval.metrics import align, compute_metrics
from druglink.eval.predictions import read_predictions
from druglink.eval.validate import check_predictions
from druglink.labels import NEGATIVE_LABEL
from druglink.logging_utils import get_logger

logger = get_logger(__name__)

ALL_SOURCES = "all"
KEYS: list[str] = ["method", "setting"]
SOURCE_METRICS: tuple[str, ...] = ("micro_f1", "detection_f1", "type_accuracy")


def source_masks(gold_df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return a positional boolean mask for all pairs and for each source, in that order."""
    source = gold_df["source"].reset_index(drop=True)
    masks = {ALL_SOURCES: pd.Series(True, index=source.index)}
    masks.update({name: source == name for name in sorted(source.unique())})
    return masks


def score_by_source(predictions: pd.DataFrame, gold_df: pd.DataFrame) -> pd.DataFrame:
    """Score every valid listed file per source; one row per (file, source).

    Files that fail validation are skipped with a warning.
    """
    masks = source_masks(gold_df)
    rows = []
    for file in predictions.itertuples(index=False):
        preds = read_predictions(file.path)
        problems = check_predictions(preds, gold_df)
        if problems:
            logger.warning("Skipping %s: %s", Path(file.path).name, "; ".join(problems))
            continue
        gold, pred = align(gold_df, preds)
        for source, mask in masks.items():
            metrics = compute_metrics(gold[mask], pred[mask])
            rows.append({"method": file.method, "setting": file.setting, "seed": file.seed,
                         "source": source, **{m: metrics[m] for m in SOURCE_METRICS}})
    return pd.DataFrame(rows, columns=[*KEYS, "seed", "source", *SOURCE_METRICS])


def source_table(rows: pd.DataFrame, gold_df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per (method, setting, source) with each metric's mean and std over seeds.

    The number of gold positive pairs in each source is included, because small sources
    such as MedLine give noisy scores.
    """
    grouped = rows.groupby([*KEYS, "source"], sort=False)
    summary = grouped[list(SOURCE_METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = grouped["seed"].nunique()
    positives = {source: int((gold_df["label"].reset_index(drop=True)[mask] != NEGATIVE_LABEL).sum())
                 for source, mask in source_masks(gold_df).items()}
    table = summary.reset_index()
    table.insert(3, "n_positive", table["source"].map(positives))
    order = {source: index for index, source in enumerate(positives)}
    return table.sort_values(["source", *KEYS], key=lambda c: c.map(order) if c.name == "source" else c,
                             ignore_index=True)
