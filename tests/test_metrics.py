"""Tests for micro/macro F1, per-class scores, accuracy, and the confusion matrix."""

import math

import pandas as pd
import pytest

from druglink.eval.metrics import align, compute_metrics, confusion
from druglink.labels import LABELS

GOLD = ["mechanism", "effect", "effect", "int", "none", "none"]
PRED = ["mechanism", "effect", "none", "effect", "effect", "none"]


def test_perfect_predictions() -> None:
    metrics = compute_metrics(GOLD, GOLD)
    assert metrics["micro_f1"] == 1.0
    assert metrics["accuracy"] == 1.0


def test_all_none_gives_zero_micro_f1() -> None:
    metrics = compute_metrics(GOLD, ["none"] * len(GOLD))
    assert metrics["micro_f1"] == 0.0
    assert metrics["macro_f1"] == 0.0
    assert metrics["accuracy"] == pytest.approx(2 / 6)


def test_hand_computed_example() -> None:
    # Positive predictions: mechanism, effect, effect, effect -> 2 correct of 4.
    # Positive gold: mechanism, effect, effect, int -> 2 found of 4.
    metrics = compute_metrics(GOLD, PRED)
    assert metrics["micro_precision"] == pytest.approx(0.5)
    assert metrics["micro_recall"] == pytest.approx(0.5)
    assert metrics["micro_f1"] == pytest.approx(0.5)
    # effect: P = 1/3, R = 1/2, F1 = 0.4. Macro = (1 + 0.4 + 0 + 0) / 4.
    per_class = metrics["per_class"]
    assert per_class.loc["effect", "f1"] == pytest.approx(0.4)
    assert per_class.loc["mechanism", "f1"] == 1.0
    assert per_class.loc["int", "support"] == 1
    assert metrics["macro_f1"] == pytest.approx(0.35)
    assert metrics["accuracy"] == pytest.approx(0.5)


def test_confusion_uses_label_order() -> None:
    matrix = confusion(GOLD, PRED)
    assert list(matrix.index) == list(LABELS)
    assert list(matrix.columns) == list(LABELS)
    assert matrix.loc["int", "effect"] == 1
    assert matrix.to_numpy().sum() == len(GOLD)


def test_align_matches_by_pair_id() -> None:
    gold_df = pd.DataFrame({"pair_id": ["a", "b"], "label": ["effect", "none"]})
    preds = pd.DataFrame({"pair_id": ["b", "a"], "pred": ["none", "advise"]})
    gold, pred = align(gold_df, preds)
    assert gold.tolist() == ["effect", "none"]
    assert pred.tolist() == ["advise", "none"]
    with pytest.raises(ValueError):
        align(gold_df, preds.iloc[:1])


def test_detection_and_type_accuracy_hand_computed() -> None:
    # Detection: gold positives 4, predicted positives 4, both positive 3 -> P = R = F1 = 3/4.
    # Typing on those 3 pairs (mechanism, effect, int->effect): 2 of 3 correct.
    metrics = compute_metrics(GOLD, PRED)
    assert metrics["detection_precision"] == pytest.approx(0.75)
    assert metrics["detection_recall"] == pytest.approx(0.75)
    assert metrics["detection_f1"] == pytest.approx(0.75)
    assert metrics["type_accuracy"] == pytest.approx(2 / 3)


def test_type_accuracy_is_nan_without_detected_pairs() -> None:
    metrics = compute_metrics(GOLD, ["none"] * len(GOLD))
    assert math.isnan(metrics["type_accuracy"])
    assert metrics["detection_f1"] == 0.0


def test_mcc_is_one_for_perfect_and_zero_for_constant() -> None:
    assert compute_metrics(GOLD, GOLD)["mcc"] == pytest.approx(1.0)
    assert compute_metrics(GOLD, ["effect"] * len(GOLD))["mcc"] == 0.0
