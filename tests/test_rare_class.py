"""Tests for the rare-class tables: per-source scores, train frequency, and int confusion counts."""

import pandas as pd
import pytest

from druglink.analysis.rare_class import (
    ALL_SOURCES,
    class_table,
    collect_scores,
    int_table,
    label_frequency,
    rare_class_markdown,
    source_masks,
)
from druglink.eval.predictions import write_predictions
from druglink.labels import LABELS

GOLD = pd.DataFrame({
    "pair_id": [f"p{i}" for i in range(6)],
    "source": ["DrugBank", "DrugBank", "DrugBank", "MedLine", "MedLine", "MedLine"],
    "label": ["int", "int", "effect", "int", "none", "none"],
})
TRAIN = pd.DataFrame({
    "source": ["DrugBank"] * 3 + ["MedLine"],
    "label": ["int", "none", "none", "effect"],
})


def write_files(tmp_path, files: dict[str, list[str]]) -> pd.DataFrame:
    """Write prediction CSVs named {method}_{setting}_seed{N} and list them like discover_predictions."""
    rows = []
    for stem, labels in files.items():
        method, setting, seed = stem.split("_")
        path = tmp_path / f"{stem}.csv"
        write_predictions(pd.DataFrame({"pair_id": GOLD["pair_id"], "pred": labels}), path)
        rows.append({"method": method, "setting": setting, "seed": int(seed[4:]), "path": str(path)})
    return pd.DataFrame(rows)


def test_source_masks_list_all_then_each_source() -> None:
    masks = source_masks(GOLD)
    assert list(masks) == [ALL_SOURCES, "DrugBank", "MedLine"]
    assert masks[ALL_SOURCES].all()
    assert masks["MedLine"].sum() == 3


def test_label_frequency_counts_every_label_per_source() -> None:
    freq = label_frequency(TRAIN, "train").set_index(["source", "label"])
    assert freq.loc[(ALL_SOURCES, "none"), "train_n"] == 2
    assert freq.loc[(ALL_SOURCES, "none"), "train_pct"] == pytest.approx(50.0)
    assert freq.loc[("MedLine", "int"), "train_n"] == 0
    assert len(freq) == 3 * len(LABELS)


def test_scores_average_over_seeds_and_split_by_source(tmp_path) -> None:
    predictions = write_files(tmp_path, {
        # Seed 1 finds both DrugBank int pairs, seed 2 finds one; neither finds the MedLine one.
        "bert_ft_seed1": ["int", "int", "effect", "none", "none", "none"],
        "bert_ft_seed2": ["int", "effect", "effect", "none", "none", "none"],
    })
    class_rows, int_rows = collect_scores(predictions, GOLD)
    classes = class_table(class_rows, TRAIN, GOLD).set_index(["source", "label"])
    assert classes.loc[("DrugBank", "int"), "recall_mean"] == pytest.approx(0.75)
    assert classes.loc[("DrugBank", "int"), "n_seeds"] == 2
    assert classes.loc[("MedLine", "int"), "recall_mean"] == 0
    assert classes.loc[(ALL_SOURCES, "int"), "train_n"] == 1

    ints = int_table(int_rows).set_index(["source", "direction"])
    gold_int = ints.loc[(ALL_SOURCES, "gold_int")]
    assert gold_int["int"] == pytest.approx(1.5)
    assert gold_int["effect"] == pytest.approx(0.5)
    assert gold_int["none"] == pytest.approx(1.0)
    assert gold_int["total"] == pytest.approx(3.0)
    # Only correct int predictions were made, so the predicted-int column holds just the diagonal.
    assert ints.loc[(ALL_SOURCES, "pred_int"), "total"] == pytest.approx(1.5)


def test_class_table_orders_all_sources_first_and_labels_in_label_order(tmp_path) -> None:
    predictions = write_files(tmp_path, {"llm_zeroshot_seed0": ["none"] * 6})
    class_rows, _ = collect_scores(predictions, GOLD)
    table = class_table(class_rows, TRAIN, GOLD)
    assert list(dict.fromkeys(table["source"])) == [ALL_SOURCES, "DrugBank", "MedLine"]
    assert table["label"].iloc[: len(LABELS)].tolist() == list(LABELS)


def test_invalid_files_are_skipped(tmp_path) -> None:
    predictions = write_files(tmp_path, {
        "good_x_seed0": ["none"] * 6,
        "bad_x_seed0": ["NONE"] * 6,
    })
    class_rows, _ = collect_scores(predictions, GOLD)
    assert set(class_rows["method"]) == {"good"}


def test_markdown_has_headline_and_one_section_per_source(tmp_path) -> None:
    predictions = write_files(tmp_path, {"llm_zeroshot_seed0": ["int"] * 6})
    class_rows, int_rows = collect_scores(predictions, GOLD)
    tables = {"classes": class_table(class_rows, TRAIN, GOLD), "int": int_table(int_rows)}
    text = rare_class_markdown(tables, "test")
    assert "## int at a glance" in text
    for heading in ("## All sources", "## DrugBank", "## MedLine", "Gold int pairs (n=3)"):
        assert heading in text
