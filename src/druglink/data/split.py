"""Subsets of the pair data: label-balanced samples (and, later, the dev split)."""

import pandas as pd


def sample_by_label(records: pd.DataFrame, n_rows: int, labels: list[str], seed: int) -> pd.DataFrame:
    """Draw the same number of rows from each label so rare classes like ``int`` appear.

    ``n_rows`` must be divisible by the number of labels.
    """
    if n_rows % len(labels):
        raise ValueError(f"n_rows={n_rows} is not divisible by {len(labels)} labels")
    per_label = n_rows // len(labels)
    parts = [records[records["label"] == label].sample(n=per_label, random_state=seed) for label in labels]
    return pd.concat(parts).sort_values("pair_id", ignore_index=True)
