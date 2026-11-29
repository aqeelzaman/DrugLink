"""Tests for the prediction and run metadata validators."""

import json
from pathlib import Path

import pandas as pd

from druglink.eval.predictions import read_predictions, write_predictions
from druglink.eval.validate import check_predictions, validate_predictions, validate_run_meta

GOLD = pd.DataFrame({"pair_id": ["a", "b", "c"], "label": ["effect", "none", "int"]})
RUN = {
    "method": "pubmedbert", "setting": "finetune", "seed": 1, "split": "test",
    "n_examples": 3, "train_time_sec": 1.0, "infer_time_sec": 1.0,
    "hardware": "cpu", "gpu_count": 0, "notes": "",
}


def test_valid_file_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "preds" / "m_s_seed0.csv"
    write_predictions(pd.DataFrame({"pair_id": ["a", "b", "c"], "pred": ["none"] * 3}), path)
    assert read_predictions(path)["pred"].tolist() == ["none"] * 3
    assert validate_predictions(path, GOLD) == []


def test_wrong_columns() -> None:
    preds = pd.DataFrame({"id": ["a"], "label": ["none"]})
    assert "columns" in check_predictions(preds, GOLD)[0]


def test_duplicates_missing_extra_and_bad_labels() -> None:
    preds = pd.DataFrame({"pair_id": ["a", "a", "z"], "pred": ["Effect", "none", "none"]})
    problems = " | ".join(check_predictions(preds, GOLD))
    assert "duplicated" in problems
    assert "2 gold pair_ids missing" in problems
    assert "not in the gold split" in problems
    assert "'Effect'" in problems


def test_run_meta(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(RUN))
    bad.write_text(json.dumps({**RUN, "split": "train", "extra": 1}))
    assert validate_run_meta(good) == []
    problems = validate_run_meta(bad)
    assert any(p.startswith("split") for p in problems)
    assert any(p.startswith("extra") for p in problems)
