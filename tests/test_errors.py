"""Tests for the two-method error comparison and the annotation sheet sample."""

import pandas as pd
import pytest

from druglink.analysis.errors import (
    ANNOTATION_COLUMNS,
    ERROR_COLUMNS,
    GROUPS,
    assign_groups,
    group_counts,
    join_errors,
    load_valid_predictions,
    sample_for_annotation,
)
from druglink.eval.predictions import write_predictions

SENTENCE = "aspirin increases warfarin levels."
GOLD = pd.DataFrame({
    "pair_id": ["p0", "p1", "p2", "p3"],
    "source": ["DrugBank", "DrugBank", "MedLine", "MedLine"],
    "sentence": [SENTENCE] * 4,
    "e1_span": [[0, 7]] * 4,
    "e2_span": [[18, 26]] * 4,
    "label": ["effect", "int", "none", "mechanism"],
})


def preds(labels: list[str]) -> pd.DataFrame:
    """Build a prediction table for the GOLD pairs."""
    return pd.DataFrame({"pair_id": GOLD["pair_id"], "pred": labels})


def test_assign_groups_covers_all_four_cases() -> None:
    gold = pd.Series(["effect", "int", "none", "mechanism"])
    pred_a = pd.Series(["effect", "int", "effect", "none"])
    pred_b = pd.Series(["effect", "none", "none", "none"])
    assert assign_groups(gold, pred_a, pred_b).tolist() == list(GROUPS)


def test_join_errors_marks_drugs_and_aligns_by_pair_id() -> None:
    preds_a = preds(["effect", "int", "effect", "none"]).iloc[::-1]
    preds_b = preds(["effect", "none", "none", "none"])
    errors = join_errors(GOLD, preds_a, preds_b)
    assert list(errors.columns) == list(ERROR_COLUMNS)
    assert errors["pair_id"].tolist() == GOLD["pair_id"].tolist()
    assert errors.loc[0, "sentence"] == "<e1>aspirin</e1> increases <e2>warfarin</e2> levels."
    assert errors["group"].tolist() == list(GROUPS)


def test_group_counts_has_every_label_and_totals() -> None:
    errors = join_errors(GOLD, preds(["effect", "int", "effect", "none"]),
                         preds(["effect", "none", "none", "none"]))
    counts = group_counts(errors).set_index("gold")
    assert list(counts.index) == ["mechanism", "effect", "advise", "int", "none", "total"]
    assert counts.loc["total", "total"] == len(GOLD)
    assert counts.loc["advise"].sum() == 0
    assert counts.loc["int", "only_a_correct"] == 1


def make_errors(n_int: int, n_effect: int, n_none: int, n_correct: int) -> pd.DataFrame:
    """Build an errors table with the given number of wrong pairs per gold label."""
    gold = ["int"] * n_int + ["effect"] * n_effect + ["none"] * n_none + ["advise"] * n_correct
    groups = ["both_wrong"] * (n_int + n_effect + n_none) + ["both_correct"] * n_correct
    return pd.DataFrame({
        "pair_id": [f"p{i}" for i in range(len(gold))], "gold": gold, "group": groups,
    })


def test_annotation_sample_keeps_all_int_errors_and_skips_correct_pairs() -> None:
    errors = make_errors(n_int=7, n_effect=30, n_none=60, n_correct=50)
    sheet = sample_for_annotation(errors, size=37, seed=42)
    assert (sheet["gold"] == "int").sum() == 7
    assert "both_correct" not in set(sheet["group"])
    assert len(sheet) == 37
    # The non-int rows follow the 1:2 effect:none ratio of the wrong pairs.
    assert (sheet["gold"] == "effect").sum() == 10
    assert all(sheet[column].eq("").all() for column in ANNOTATION_COLUMNS)


def test_annotation_sample_is_reproducible_with_the_seed() -> None:
    errors = make_errors(n_int=3, n_effect=40, n_none=40, n_correct=10)
    first = sample_for_annotation(errors, size=20, seed=42)
    second = sample_for_annotation(errors, size=20, seed=42)
    pd.testing.assert_frame_equal(first, second)


def test_annotation_sample_keeps_int_errors_beyond_the_target_size() -> None:
    errors = make_errors(n_int=12, n_effect=5, n_none=5, n_correct=0)
    sheet = sample_for_annotation(errors, size=10, seed=42)
    assert len(sheet) == 12
    assert set(sheet["gold"]) == {"int"}


def test_load_valid_predictions_rejects_a_bad_file(tmp_path) -> None:
    path = tmp_path / "bad_file_seed0.csv"
    write_predictions(preds(["effect", "int", "EFFECT", "none"]), path)
    with pytest.raises(ValueError, match="failed validation"):
        load_valid_predictions(path, GOLD)
