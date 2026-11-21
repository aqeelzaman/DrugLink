"""Tests for data statistics and the label-distribution figure."""

from pathlib import Path

import pandas as pd

from druglink.data.stats import (
    format_stats,
    label_distribution,
    pairs_per_sentence,
    plot_label_distribution,
    sentence_length,
    wide_label_table,
)


def make_records() -> pd.DataFrame:
    """Return a tiny pair table: train has 2 sentences (3 + 1 pairs), test and dev 1 each."""
    rows = [
        ("train", "DrugBank", "s1", "a b c d", "effect"),
        ("train", "DrugBank", "s1", "a b c d", "none"),
        ("train", "DrugBank", "s1", "a b c d", "none"),
        ("train", "MedLine", "s2", "a b", "int"),
        ("dev", "DrugBank", "s3", "a b c", "none"),
        ("test", "MedLine", "s4", "a  b\tc d e", "advise"),
    ]
    return pd.DataFrame(rows, columns=["split", "source", "sent_id", "sentence", "label"])


def test_label_distribution_percentages() -> None:
    dist = label_distribution(make_records(), ["split"])
    train = dist[dist["split"] == "train"].set_index("label")
    assert train.loc["none", "n"] == 2
    assert train["pct"].sum() == 100
    assert train.loc["int", "pct"] == 25


def test_wide_table_orders_splits_and_fills_missing() -> None:
    table = wide_label_table(label_distribution(make_records(), ["split"]), ["split"])
    assert list(table.columns) == ["train", "dev", "test"]
    assert table.loc["total", "train"] == "4"
    assert table.loc["mechanism", "dev"] == "0 (0.0%)"


def test_wide_table_by_source_uses_split_order() -> None:
    by = ["split", "source"]
    table = wide_label_table(label_distribution(make_records(), by), by)
    assert list(table.columns) == ["train / DrugBank", "train / MedLine", "dev / DrugBank", "test / MedLine"]


def test_pairs_per_sentence() -> None:
    summary = pairs_per_sentence(make_records())
    assert list(summary.index) == ["train", "dev", "test"]
    assert summary.loc["train", "sentences"] == 2
    assert summary.loc["train", "max"] == 3
    assert summary.loc["train", "mean"] == 2.0


def test_sentence_length_counts_each_sentence_once() -> None:
    summary = sentence_length(make_records())
    assert summary.loc["train", "sentences"] == 2
    assert summary.loc["train", "mean"] == 3.0
    assert summary.loc["test", "max"] == 5


def test_format_stats_sections() -> None:
    report = format_stats(make_records())
    for heading in ("## Labels per split", "## Labels per split and source", "## Pairs per sentence", "## Sentence length"):
        assert heading in report


def test_plot_label_distribution_writes_png(tmp_path: Path) -> None:
    path = tmp_path / "figs" / "labels.png"
    plot_label_distribution(make_records(), path)
    assert path.read_bytes()[:4] == b"\x89PNG"
