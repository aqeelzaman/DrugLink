"""Read and write pair files in the shared JSONL format, and the fixed label maps."""

from pathlib import Path

import pandas as pd

from druglink.config import load_config
from druglink.labels import LABELS

SPLIT_NAMES: tuple[str, ...] = ("train", "dev", "test", "sample")


def write_jsonl(records: pd.DataFrame, path: str | Path) -> None:
    """Write records as one JSON object per line, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # force_ascii=False keeps drug names with accents readable in the file.
    records.to_json(path, orient="records", lines=True, force_ascii=False)


def read_jsonl(path: str | Path) -> pd.DataFrame:
    """Read a JSONL pair file into a DataFrame."""
    return pd.read_json(path, lines=True)


def split_path(name: str, config_path: str | Path | None = None) -> Path:
    """Return the JSONL path for a split name: train, dev, test, or sample."""
    if name not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}, got {name!r}")
    paths = load_config(config_path)["paths"]
    if name == "sample":
        return Path(paths["sample_dir"]) / "sample_pairs.jsonl"
    return Path(paths["processed_dir"]) / f"{name}.jsonl"


def load_split(name: str, config_path: str | Path | None = None) -> pd.DataFrame:
    """Load the pairs of one split (train, dev, test, or sample) as a DataFrame."""
    return read_jsonl(split_path(name, config_path))


def load_label_maps() -> tuple[dict[str, int], dict[int, str]]:
    """Return (label2id, id2label) in the fixed LABELS order, so every model uses the same ids."""
    label2id = {label: i for i, label in enumerate(LABELS)}
    id2label = {i: label for label, i in label2id.items()}
    return label2id, id2label
