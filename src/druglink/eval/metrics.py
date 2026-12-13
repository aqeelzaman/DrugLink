"""Scores for DDI predictions: micro and macro F1 over interaction labels, per class, accuracy.

Two extra views follow the SemEval-2013 Task 9.2 split into detection (does the pair interact?)
and typing (which interaction?), and MCC gives one imbalance-robust score over all five labels.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

from druglink.labels import LABELS, NEGATIVE_LABEL, POSITIVE_LABELS

SUMMARY_KEYS: tuple[str, ...] = (
    "micro_precision", "micro_recall", "micro_f1", "macro_f1", "accuracy",
    "detection_precision", "detection_recall", "detection_f1", "type_accuracy", "mcc",
)


def align(gold_df: pd.DataFrame, preds: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return gold labels and predictions matched by pair_id, in gold order."""
    pred = preds.set_index("pair_id")["pred"].reindex(gold_df["pair_id"])
    if pred.isna().any():
        raise ValueError(f"{int(pred.isna().sum())} gold pair_ids have no prediction")
    return gold_df["label"].reset_index(drop=True), pred.reset_index(drop=True)


def per_class_scores(gold: Sequence[str], pred: Sequence[str]) -> pd.DataFrame:
    """Return precision, recall, F1, and support for each of the five labels."""
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=list(LABELS), average=None, zero_division=0
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(LABELS, name="label"),
    )


def detection_scores(gold: Sequence[str], pred: Sequence[str]) -> dict[str, float]:
    """Return binary P/R/F1 for "the pair interacts" (any positive label) against ``none``."""
    gold_pos = np.asarray(gold) != NEGATIVE_LABEL
    pred_pos = np.asarray(pred) != NEGATIVE_LABEL
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold_pos, pred_pos, average="binary", zero_division=0
    )
    return {"detection_precision": float(precision), "detection_recall": float(recall),
            "detection_f1": float(f1)}


def type_accuracy(gold: Sequence[str], pred: Sequence[str]) -> float:
    """Return the share of correct types among pairs that both gold and prediction call positive.

    This isolates typing from detection. It is NaN when no pair is positive on both sides.
    """
    gold, pred = np.asarray(gold), np.asarray(pred)
    both = (gold != NEGATIVE_LABEL) & (pred != NEGATIVE_LABEL)
    return float(accuracy_score(gold[both], pred[both])) if both.any() else float("nan")


def compute_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict[str, Any]:
    """Return the summary scores in SUMMARY_KEYS plus per-class scores.

    ``none`` is left out of the micro and macro averages, as in SemEval-2013 Task 9.2.
    Labels with no gold or predicted pairs score 0 rather than raising a warning.
    """
    micro_p, micro_r, micro_f1, _ = precision_recall_fscore_support(
        gold, pred, labels=list(POSITIVE_LABELS), average="micro", zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        gold, pred, labels=list(POSITIVE_LABELS), average="macro", zero_division=0
    )
    return {
        "micro_precision": float(micro_p),
        "micro_recall": float(micro_r),
        "micro_f1": float(micro_f1),
        "macro_f1": float(macro_f1),
        "accuracy": float(accuracy_score(gold, pred)),
        **detection_scores(gold, pred),
        "type_accuracy": type_accuracy(gold, pred),
        "mcc": float(matthews_corrcoef(gold, pred)),
        "per_class": per_class_scores(gold, pred),
    }


def confusion(gold: Sequence[str], pred: Sequence[str]) -> pd.DataFrame:
    """Return the confusion matrix with gold labels as rows and predictions as columns."""
    matrix = confusion_matrix(gold, pred, labels=list(LABELS))
    return pd.DataFrame(
        matrix,
        index=pd.Index(LABELS, name="gold"),
        columns=pd.Index(LABELS, name="pred"),
    )


def format_report(metrics: dict[str, Any], matrix: pd.DataFrame) -> str:
    """Render the metrics and confusion matrix as markdown for the console."""
    main_keys, extra_keys = SUMMARY_KEYS[:5], SUMMARY_KEYS[5:]
    summary = pd.DataFrame({k: [metrics[k]] for k in main_keys})
    extra = pd.DataFrame({k: [metrics[k]] for k in extra_keys})
    return "\n\n".join(
        [
            "## Summary (micro and macro over mechanism, effect, advise, int)",
            summary.to_markdown(index=False, floatfmt=".4f"),
            "## Detection (interaction vs none), typing of detected pairs, and 5-way MCC",
            extra.to_markdown(index=False, floatfmt=".4f"),
            "## Per class",
            metrics["per_class"].to_markdown(floatfmt=("", ".4f", ".4f", ".4f", ".0f")),
            "## Confusion matrix (rows = gold, columns = pred)",
            matrix.to_markdown(),
        ]
    )
