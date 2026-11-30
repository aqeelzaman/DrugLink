"""Tests for the sanity-check baselines."""

import pandas as pd

from druglink.eval.baselines import baseline_run_meta, majority_positive_label, make_baselines

TRAIN = pd.Series(["none"] * 6 + ["effect"] * 3 + ["advise"] * 1)
PAIR_IDS = pd.Series([f"p{i}" for i in range(200)])


def test_majority_positive_ignores_none() -> None:
    assert majority_positive_label(TRAIN) == "effect"


def test_baseline_files_and_values() -> None:
    baselines = make_baselines(PAIR_IDS, TRAIN, seed=42)
    assert set(baselines) == {
        "baseline_allnone_seed0", "baseline_majoritypos_seed0", "baseline_random_seed42"
    }
    assert set(baselines["baseline_allnone_seed0"]["pred"]) == {"none"}
    assert set(baselines["baseline_majoritypos_seed0"]["pred"]) == {"effect"}
    for preds in baselines.values():
        assert preds["pair_id"].tolist() == PAIR_IDS.tolist()


def test_random_follows_train_labels_and_seed() -> None:
    first = make_baselines(PAIR_IDS, TRAIN, seed=42)["baseline_random_seed42"]
    second = make_baselines(PAIR_IDS, TRAIN, seed=42)["baseline_random_seed42"]
    assert first.equals(second)
    assert set(first["pred"]) <= {"none", "effect", "advise"}


def test_baseline_run_meta() -> None:
    run = baseline_run_meta("baseline_random_seed42", "test", 5716)
    assert (run.method, run.setting, run.seed) == ("baseline", "random", 42)
    assert run.gpu_count == 0 and run.hardware == "cpu"
