"""Tests for formatting and building the comparison tables."""

import math
from pathlib import Path

import pandas as pd

from druglink.eval.tables import (
    display_table,
    format_mean_std,
    main_table,
    per_class_headers,
    write_tables,
)


def test_format_mean_std_shows_dash_for_missing_std() -> None:
    assert format_mean_std(0.5, 0.01234) == "0.5000 ± 0.0123"
    assert format_mean_std(0.5, math.nan) == "0.5000 ± -"


def test_display_table_merges_mean_std_and_formats() -> None:
    table = pd.DataFrame({
        "method": ["a"], "micro_f1_mean": [0.25], "micro_f1_std": [math.nan],
        "cost_usd": [math.nan], "p_holm": [1.23e-9], "n_seeds": [1],
    })
    shown = display_table(table, {"micro_f1": "F1"})
    assert list(shown.columns) == ["method", "F1", "cost_usd", "p_holm", "n_seeds"]
    assert shown.loc[0, "F1"] == "0.2500 ± -"
    assert shown.loc[0, "cost_usd"] == "-"
    assert shown.loc[0, "p_holm"] == "1.23e-09"


def test_main_table_keeps_methods_without_cost() -> None:
    seeds = pd.DataFrame({"method": ["a", "b"], "setting": ["x", "y"], "n_seeds": [3, 1],
                          **{f"{m}_{s}": [0.1, 0.2]
                             for m in ("micro_precision", "micro_recall", "micro_f1", "macro_f1", "mcc")
                             for s in ("mean", "std")}})
    cost = pd.DataFrame({"method": ["a"], "setting": ["x"], "gpu_hours": [1.0], "cost_usd": [2.0]})
    table = main_table(seeds, cost)
    assert len(table) == 2
    assert pd.isna(table.loc[1, "cost_usd"])
    empty_cost = cost.iloc[0:0].astype(object)
    assert display_table(main_table(seeds, empty_cost)).loc[0, "gpu_hours"] == "-"


def test_per_class_headers_show_support() -> None:
    gold = pd.DataFrame({"label": ["int", "int", "none", "effect"]})
    headers = per_class_headers(gold)
    assert headers["f1_int"] == "int (n=2)"
    assert headers["f1_advise"] == "advise (n=0)"


def test_write_tables_writes_csv_and_markdown(tmp_path: Path) -> None:
    table = pd.DataFrame({"method": ["a"], "gpu_hours": [0.0]})
    markdown = write_tables({"cost": table}, pd.DataFrame({"label": []}), tmp_path, "_dev")
    assert (tmp_path / "cost_dev.csv").exists()
    assert "0.0000" in (tmp_path / "cost_dev.md").read_text()
    assert "0.0000" in markdown["cost"]
