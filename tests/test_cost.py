"""Tests for loading run metadata and computing GPU hours, cost, and inference speed."""

import json
from pathlib import Path

import pandas as pd
import pytest

from druglink.eval.cost import add_cost, aggregate_cost, hourly_rate, load_runs

CONFIG = {"cost": {"gpu_hourly_usd": {"default": 1.0, "1x T4 16GB": 0.5}}}


def run(seed: int, train: float, infer: float, hardware: str = "1x T4 16GB", gpus: int = 1) -> dict:
    """Return a valid run metadata dict."""
    return {
        "method": "bert", "setting": "finetune", "seed": seed, "split": "test",
        "n_examples": 2000, "train_time_sec": train, "infer_time_sec": infer,
        "hardware": hardware, "gpu_count": gpus, "notes": "",
    }


def test_load_runs_skips_invalid(tmp_path: Path) -> None:
    (tmp_path / "bert_finetune_seed1.json").write_text(json.dumps(run(1, 3600, 60)))
    (tmp_path / "broken_x_seed0.json").write_text(json.dumps({**run(0, 1, 1), "gpu_count": -1}))
    (tmp_path / "notjson_x_seed0.json").write_text("{")
    runs = load_runs(tmp_path)
    assert runs["stem"].tolist() == ["bert_finetune_seed1"]
    assert runs.loc[0, "hardware"] == "1x T4 16GB"


def test_hourly_rate_falls_back_to_default() -> None:
    assert hourly_rate("1x T4 16GB", CONFIG) == 0.5
    assert hourly_rate("1x A100 40GB", CONFIG) == 1.0


def test_add_cost() -> None:
    runs = pd.DataFrame([run(1, 3540, 60), run(2, 1800, 0, hardware="2x A100", gpus=2),
                         run(3, 0, 0, hardware="cpu", gpus=0)])
    costed = add_cost(runs, CONFIG)
    assert costed["gpu_hours"].tolist() == pytest.approx([1.0, 1.0, 0.0])
    assert costed["cost_usd"].tolist() == pytest.approx([0.5, 1.0, 0.0])
    assert costed.loc[0, "infer_sec_per_1k"] == pytest.approx(30.0)


def test_aggregate_cost_means_over_seeds() -> None:
    costed = add_cost(pd.DataFrame([run(1, 3600, 60), run(2, 7200, 120)]), CONFIG)
    summary = aggregate_cost(costed)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_runs"] == 2
    assert row["gpu_hours"] == pytest.approx((3660 + 7320) / 2 / 3600)
    assert row["infer_sec_per_1k"] == pytest.approx(45.0)
