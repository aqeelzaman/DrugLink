"""Tests for JSONL writing."""

from pathlib import Path

import pandas as pd

from druglink.data.loaders import write_jsonl


def test_write_jsonl_round_trip(tmp_path: Path) -> None:
    records = pd.DataFrame({"pair_id": ["a/b", "c"], "e1": ["café", "x"], "e1_span": [(0, 4), (1, 2)]})
    path = tmp_path / "nested" / "pairs.jsonl"
    write_jsonl(records, path)
    loaded = pd.read_json(path, lines=True)
    assert loaded["pair_id"].tolist() == ["a/b", "c"]
    assert loaded["e1_span"].tolist() == [[0, 4], [1, 2]]
    assert "café" in path.read_text(encoding="utf-8")
