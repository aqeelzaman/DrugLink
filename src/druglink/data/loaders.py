"""Read and write pair files in the shared JSONL format."""

from pathlib import Path

import pandas as pd


def write_jsonl(records: pd.DataFrame, path: str | Path) -> None:
    """Write records as one JSON object per line, creating the folder if needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # force_ascii=False keeps drug names with accents readable in the file.
    records.to_json(path, orient="records", lines=True, force_ascii=False)
