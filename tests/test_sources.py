"""Tests for per-source scoring."""

from pathlib import Path

import pandas as pd
import pytest

from druglink.eval.aggregate import discover_predictions
from druglink.eval.predictions import write_predictions
from druglink.eval.sources import ALL_SOURCES, score_by_source, source_table

GOLD = pd.DataFrame({
    "pair_id": ["a", "b", "c", "d"],
    "source": ["DrugBank", "DrugBank", "MedLine", "MedLine"],
    "label": ["effect", "none", "mechanism", "none"],
})


def test_scores_each_source_and_averages_seeds(tmp_path: Path) -> None:
    # Seed 1 is perfect; seed 2 misses the MedLine positive.
    write_predictions(pd.DataFrame({"pair_id": GOLD["pair_id"],
                                    "pred": ["effect", "none", "mechanism", "none"]}),
                      tmp_path / "m_x_seed1.csv")
    write_predictions(pd.DataFrame({"pair_id": GOLD["pair_id"],
                                    "pred": ["effect", "none", "none", "none"]}),
                      tmp_path / "m_x_seed2.csv")
    rows = score_by_source(discover_predictions(tmp_path, "test"), GOLD)
    assert len(rows) == 6

    table = source_table(rows, GOLD)
    assert table["source"].tolist() == [ALL_SOURCES, "DrugBank", "MedLine"]
    by_source = table.set_index("source")
    assert by_source.loc["DrugBank", "micro_f1_mean"] == 1.0
    assert by_source.loc["MedLine", "micro_f1_mean"] == pytest.approx(0.5)
    assert by_source.loc["MedLine", "n_positive"] == 1
    assert by_source.loc[ALL_SOURCES, "n_seeds"] == 2
