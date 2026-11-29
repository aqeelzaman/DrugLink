"""Tests for discovering, scoring, and aggregating prediction files."""

from pathlib import Path

import pandas as pd
import pytest

from druglink.eval.aggregate import (
    aggregate_seeds,
    discover_predictions,
    parse_pred_name,
    score_all,
)
from druglink.eval.predictions import write_predictions

GOLD = pd.DataFrame(
    {"pair_id": ["a", "b", "c", "d"], "label": ["effect", "mechanism", "none", "none"]}
)
# Two fake methods with two seeds each. Micro F1: good = 1.0 and 2/3, bad = 0.0 for both.
PREDS = {
    "good_finetune_seed1": ["effect", "mechanism", "none", "none"],
    "good_finetune_seed2": ["effect", "none", "none", "none"],
    "bad_zeroshot_seed0": ["none", "none", "none", "none"],
    "bad_zeroshot_seed1": ["none", "none", "effect", "none"],
}


@pytest.fixture
def preds_dir(tmp_path: Path) -> Path:
    """Write the fake prediction files, plus files that must be ignored."""
    for stem, labels in PREDS.items():
        write_predictions(pd.DataFrame({"pair_id": GOLD["pair_id"], "pred": labels}),
                          tmp_path / f"{stem}.csv")
    write_predictions(pd.DataFrame({"pair_id": ["a"], "pred": ["none"]}),
                      tmp_path / "bad_name.csv")
    write_predictions(pd.DataFrame({"pair_id": ["a"], "pred": ["none"]}),
                      tmp_path / "dev" / "good_finetune_seed9.csv")
    return tmp_path


def test_parse_pred_name() -> None:
    assert parse_pred_name("preds/llama3-8b_fewshot5_seed0.csv") == {
        "method": "llama3-8b", "setting": "fewshot5", "seed": 0
    }
    assert parse_pred_name("my_model_x_seed1.csv") is None
    assert parse_pred_name("Model_x_seed1.csv") is None


def test_discover_skips_bad_names_and_subfolders(preds_dir: Path) -> None:
    found = discover_predictions(preds_dir, "test")
    assert len(found) == 4
    assert set(found["split"]) == {"test"}
    assert found.loc[found["method"] == "good", "seed"].tolist() == [1, 2]


def test_score_all_one_row_per_file(preds_dir: Path) -> None:
    scores = score_all(discover_predictions(preds_dir, "test"), GOLD).set_index(["method", "seed"])
    assert len(scores) == 4
    assert scores.loc[("good", 1), "micro_f1"] == 1.0
    assert scores.loc[("good", 2), "micro_f1"] == pytest.approx(2 / 3)
    assert scores.loc[("good", 2), "f1_mechanism"] == 0.0
    assert scores.loc[("bad", 0), "micro_f1"] == 0.0


def test_score_all_skips_invalid_files(preds_dir: Path) -> None:
    write_predictions(pd.DataFrame({"pair_id": ["a"], "pred": ["none"]}),
                      preds_dir / "short_x_seed0.csv")
    scores = score_all(discover_predictions(preds_dir, "test"), GOLD)
    assert "short" not in set(scores["method"])
    assert len(scores) == 4


def test_aggregate_seeds(preds_dir: Path) -> None:
    scores = score_all(discover_predictions(preds_dir, "test"), GOLD)
    summary = aggregate_seeds(scores).set_index(["method", "setting"])
    assert summary["n_seeds"].tolist() == [2, 2]
    good = summary.loc[("good", "finetune")]
    assert good["micro_f1_mean"] == pytest.approx((1 + 2 / 3) / 2)
    assert good["micro_f1_std"] == pytest.approx(pd.Series([1, 2 / 3]).std())
    assert summary.loc[("bad", "zeroshot"), "micro_f1_mean"] == 0.0
