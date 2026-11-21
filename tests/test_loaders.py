"""Tests for JSONL reading and writing, split loading, and label maps."""

from pathlib import Path

import pandas as pd
import pytest

from druglink.data.loaders import load_label_maps, load_split, read_jsonl, split_path, write_jsonl
from druglink.labels import LABELS


def test_write_jsonl_round_trip(tmp_path: Path) -> None:
    records = pd.DataFrame({"pair_id": ["a/b", "c"], "e1": ["café", "x"], "e1_span": [(0, 4), (1, 2)]})
    path = tmp_path / "nested" / "pairs.jsonl"
    write_jsonl(records, path)
    loaded = read_jsonl(path)
    assert loaded["pair_id"].tolist() == ["a/b", "c"]
    assert loaded["e1_span"].tolist() == [[0, 4], [1, 2]]
    assert "café" in path.read_text(encoding="utf-8")


def test_split_path_names() -> None:
    assert split_path("dev").name == "dev.jsonl"
    assert split_path("sample").name == "sample_pairs.jsonl"
    with pytest.raises(ValueError):
        split_path("validation")


def test_load_split_sample() -> None:
    sample = load_split("sample")
    assert len(sample) == 30
    assert set(sample["label"]) == set(LABELS)


def test_label_maps_are_inverse_and_ordered() -> None:
    label2id, id2label = load_label_maps()
    assert list(label2id) == list(LABELS)
    assert all(id2label[i] == label for label, i in label2id.items())
    assert label2id["mechanism"] == 0 and label2id["none"] == 4
