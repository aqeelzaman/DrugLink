"""Scores for DDI predictions: micro and macro F1 over interaction labels, per class, accuracy."""

from collections.abc import Sequence
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from druglink.labels import LABELS, POSITIVE_LABELS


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


def compute_metrics(gold: Sequence[str], pred: Sequence[str]) -> dict[str, Any]:
    """Return micro P/R/F1 and macro F1 over the positive labels, per-class scores, and accuracy.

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
    summary = pd.DataFrame(
        {k: [metrics[k]] for k in ("micro_precision", "micro_recall", "micro_f1", "macro_f1",
                                   "accuracy")}
    )
    return "\n\n".join(
        [
            "## Summary (micro and macro over mechanism, effect, advise, int)",
            summary.to_markdown(index=False, floatfmt=".4f"),
            "## Per class",
            metrics["per_class"].to_markdown(floatfmt=("", ".4f", ".4f", ".4f", ".0f")),
            "## Confusion matrix (rows = gold, columns = pred)",
            matrix.to_markdown(),
        ]
    )
