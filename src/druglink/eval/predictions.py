"""Read and write prediction CSVs and run metadata, and find the folder for each split."""

from pathlib import Path

import pandas as pd

from druglink.config import load_config
from druglink.schemas import RunMeta

PRED_COLUMNS: tuple[str, ...] = ("pair_id", "pred")
EVAL_SPLITS: tuple[str, ...] = ("dev", "test")


def predictions_dir(split: str, config_path: str | Path | None = None) -> Path:
    """Return the folder that holds prediction files for ``split`` (dev or test)."""
    if split not in EVAL_SPLITS:
        raise ValueError(f"split must be one of {EVAL_SPLITS}, got {split!r}")
    paths = load_config(config_path)["paths"]
    return Path(paths["preds_dir"] if split == "test" else paths["dev_preds_dir"])


def read_predictions(path: str | Path) -> pd.DataFrame:
    """Read a prediction CSV with every value kept as a string."""
    # keep_default_na=False stops pandas from turning strings such as "NA" into NaN.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def write_predictions(preds: pd.DataFrame, path: str | Path) -> None:
    """Write the pair_id and pred columns to a CSV, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    preds.loc[:, list(PRED_COLUMNS)].to_csv(path, index=False)


def write_run_meta(run: RunMeta, path: str | Path) -> None:
    """Write run metadata as indented JSON, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(run.model_dump_json(indent=2) + "\n", encoding="utf-8")
