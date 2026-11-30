"""Tests for McNemar's test and the all-pairs comparison with Holm correction."""

from pathlib import Path

import pandas as pd
import pytest

from druglink.eval.aggregate import discover_predictions
from druglink.eval.predictions import write_predictions
from druglink.eval.significance import compare_all, correctness, mcnemar_test, summarize_comparisons

N = 200
GOLD = pd.DataFrame({"pair_id": [f"p{i}" for i in range(N)], "label": ["effect"] * N})


def preds_with_errors(n_wrong: int, offset: int = 0) -> pd.DataFrame:
    """Predict 'effect' everywhere except n_wrong pairs starting at offset, which get 'none'."""
    labels = ["effect"] * N
    for i in range(offset, offset + n_wrong):
        labels[i] = "none"
    return pd.DataFrame({"pair_id": GOLD["pair_id"], "pred": labels})


def test_correctness_is_aligned_by_pair_id() -> None:
    preds = preds_with_errors(1).iloc[::-1]
    correct = correctness(GOLD, preds)
    assert list(correct.index) == GOLD["pair_id"].tolist()
    assert not correct["p0"]
    assert correct.sum() == N - 1


def test_identical_predictions_give_p_one() -> None:
    preds = preds_with_errors(30)
    result = mcnemar_test(GOLD, preds, preds)
    assert result["p_value"] == 1.0
    assert result["test"] == "exact"
    assert result["a_only_correct"] == result["b_only_correct"] == 0


def test_clearly_better_model_gives_small_p() -> None:
    result = mcnemar_test(GOLD, preds_with_errors(2), preds_with_errors(60))
    assert result["p_value"] < 1e-6
    assert result["test"] == "chi2-corrected"
    assert result["a_only_correct"] == 58
    assert sum(result[k] for k in ("both_correct", "a_only_correct", "b_only_correct",
                                   "both_wrong")) == N


def test_small_disagreement_uses_exact_test() -> None:
    result = mcnemar_test(GOLD, preds_with_errors(0), preds_with_errors(10))
    assert result["test"] == "exact"
    assert result["p_value"] == pytest.approx(2 * 0.5**10)


def test_compare_all_per_seed_with_holm(tmp_path: Path) -> None:
    write_predictions(preds_with_errors(2), tmp_path / "good_finetune_seed1.csv")
    write_predictions(preds_with_errors(3, offset=50), tmp_path / "good_finetune_seed2.csv")
    write_predictions(preds_with_errors(60), tmp_path / "bad_zeroshot_seed0.csv")
    results = compare_all(discover_predictions(tmp_path, "test"), GOLD)
    assert len(results) == 2
    assert set(results["seed_b"]) == {1, 2}
    assert (results["p_holm"] >= results["p_value"]).all()

    summary = summarize_comparisons(results)
    assert summary.loc[0, "n_comparisons"] == 2
    assert summary.loc[0, "n_significant_holm"] == 2
