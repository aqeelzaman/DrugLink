"""Tests for bootstrap micro-F1 intervals and the paired bootstrap test."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from druglink.eval.aggregate import discover_predictions
from druglink.eval.bootstrap import (
    bootstrap_f1,
    bootstrap_tables,
    observed_f1,
    paired_p_value,
    percentile_interval,
)
from druglink.eval.metrics import compute_metrics
from druglink.eval.predictions import write_predictions

N = 400
LABELS_CYCLE = ["effect", "mechanism", "none", "none"]
GOLD = pd.DataFrame({"pair_id": [f"p{i}" for i in range(N)],
                     "label": [LABELS_CYCLE[i % 4] for i in range(N)]})
CONFIG = {"seed": 42, "bootstrap": {"n_resamples": 1000, "ci_level": 0.95}}


def preds_with_errors(n_wrong: int) -> pd.DataFrame:
    """Copy the gold labels and turn the first n_wrong positive pairs into 'none'."""
    labels = GOLD["label"].tolist()
    positives = [i for i, label in enumerate(labels) if label != "none"][:n_wrong]
    for i in positives:
        labels[i] = "none"
    return pd.DataFrame({"pair_id": GOLD["pair_id"], "pred": labels})


def test_observed_f1_matches_sklearn_micro_f1() -> None:
    pred = preds_with_errors(50)["pred"]
    pred.iloc[2] = "advise"  # A false positive on a gold none pair.
    expected = compute_metrics(GOLD["label"], pred)["micro_f1"]
    assert observed_f1(GOLD["label"], pred) == pytest.approx(expected)


def test_bootstrap_is_seeded_and_brackets_the_observed_score() -> None:
    preds = {"a": preds_with_errors(40)["pred"]}
    first = bootstrap_f1(GOLD["label"], preds, 300, seed=1)
    assert first.equals(bootstrap_f1(GOLD["label"], preds, 300, seed=1))
    low, high = percentile_interval(first["a"], 0.95)
    assert low < observed_f1(GOLD["label"], preds["a"]) < high


def test_perfect_predictions_have_a_point_interval() -> None:
    samples = bootstrap_f1(GOLD["label"], {"a": GOLD["label"]}, 200, seed=0)
    assert percentile_interval(samples["a"], 0.95) == (1.0, 1.0)


def test_paired_p_value_bounds() -> None:
    assert paired_p_value(pd.Series(np.zeros(99)), 0.0) == 1.0
    assert paired_p_value(pd.Series(np.full(99, 0.3)), 0.3) == pytest.approx(1 / 100)


def test_bootstrap_tables_rank_a_clearly_better_model(tmp_path: Path) -> None:
    write_predictions(preds_with_errors(5), tmp_path / "good_finetune_seed1.csv")
    write_predictions(preds_with_errors(120), tmp_path / "bad_zeroshot_seed0.csv")
    write_predictions(preds_with_errors(5).iloc[:10], tmp_path / "short_x_seed0.csv")
    tables = bootstrap_tables(discover_predictions(tmp_path, "test"), GOLD, CONFIG)

    ci = tables["f1_ci"].set_index("method")
    assert set(ci.index) == {"good", "bad"}
    assert (ci["ci_low"] <= ci["micro_f1"]).all() and (ci["micro_f1"] <= ci["ci_high"]).all()

    test = tables["significance_f1"].iloc[0]
    assert len(tables["significance_f1"]) == 1
    assert test["f1_diff"] == pytest.approx(test["f1_a"] - test["f1_b"])
    assert test["diff_ci_low"] > 0 or test["diff_ci_high"] < 0
    assert test["p_holm"] < 0.01
