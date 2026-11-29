"""Load run metadata and compute GPU hours, dollar cost, and inference speed."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from druglink.logging_utils import get_logger
from druglink.schemas import RunMeta

logger = get_logger(__name__)

COST_COLUMNS: tuple[str, ...] = (
    "train_time_sec", "infer_time_sec", "gpu_hours", "cost_usd", "infer_sec_per_1k",
)


def load_runs(runs_dir: str | Path) -> pd.DataFrame:
    """Validate every run JSON in ``runs_dir`` with RunMeta and return one row per valid file.

    Invalid files are skipped with a warning, so one bad file does not block the tables.
    """
    rows = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        try:
            run = RunMeta.model_validate_json(path.read_text(encoding="utf-8"))
        except (ValidationError, json.JSONDecodeError) as err:
            logger.warning("Skipping %s: %s", path.name, err)
            continue
        rows.append({"stem": path.stem, **run.model_dump()})
    columns = ["stem", *RunMeta.model_fields]
    return pd.DataFrame(rows, columns=columns)


def hourly_rate(hardware: str, config: dict[str, Any]) -> float:
    """Return the GPU hourly price for a hardware name, or the default price."""
    rates = config["cost"]["gpu_hourly_usd"]
    return float(rates.get(hardware, rates["default"]))


def add_cost(runs: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Add gpu_hours, cost_usd, and infer_sec_per_1k columns to a run table."""
    runs = runs.copy()
    total_sec = runs["train_time_sec"] + runs["infer_time_sec"]
    runs["gpu_hours"] = total_sec / 3600 * runs["gpu_count"]
    runs["cost_usd"] = runs["gpu_hours"] * runs["hardware"].map(lambda h: hourly_rate(h, config))
    runs["infer_sec_per_1k"] = runs["infer_time_sec"] / runs["n_examples"] * 1000
    return runs


def aggregate_cost(runs: pd.DataFrame) -> pd.DataFrame:
    """Average the time and cost columns over seeds for each (method, setting)."""
    grouped = runs.groupby(["method", "setting"], sort=True)
    summary = grouped[list(COST_COLUMNS)].mean()
    summary["n_runs"] = grouped["seed"].nunique()
    summary["hardware"] = grouped["hardware"].agg(lambda h: ", ".join(sorted(set(h))))
    return summary.reset_index()
