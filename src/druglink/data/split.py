"""Train/dev splitting by document, leakage checks, and label-balanced samples."""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_dev_split(
    records: pd.DataFrame, n_folds: int, dev_fold: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split pairs into train and dev by document, stratified by label.

    Grouping by ``doc_id`` keeps every sentence of a document on one side, so
    the model cannot see near-duplicate sentences in both. Stratifying by label
    keeps rare classes such as ``int`` in both parts. Fold ``dev_fold`` of
    ``n_folds`` becomes dev.
    """
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    splits = folds.split(records, y=records["label"], groups=records["doc_id"])
    for fold, (train_idx, dev_idx) in enumerate(splits):
        if fold == dev_fold:
            train = records.iloc[train_idx].assign(split="train").reset_index(drop=True)
            dev = records.iloc[dev_idx].assign(split="dev").reset_index(drop=True)
            return train, dev
    raise ValueError(f"dev_fold={dev_fold} is out of range for n_folds={n_folds}")


def check_no_leakage(*splits: pd.DataFrame) -> None:
    """Raise if any doc_id or pair_id appears in more than one of the given splits."""
    for column in ("doc_id", "pair_id"):
        owners = pd.concat(
            [split[[column]].drop_duplicates().assign(part=i) for i, split in enumerate(splits)]
        )
        shared = owners.loc[owners[column].duplicated(), column].unique()
        if len(shared):
            raise ValueError(f"{len(shared)} {column} values appear in more than one split, e.g. {shared[:3].tolist()}")


def sample_by_label(records: pd.DataFrame, n_rows: int, labels: list[str], seed: int) -> pd.DataFrame:
    """Draw the same number of rows from each label so rare classes like ``int`` appear.

    ``n_rows`` must be divisible by the number of labels.
    """
    if n_rows % len(labels):
        raise ValueError(f"n_rows={n_rows} is not divisible by {len(labels)} labels")
    per_label = n_rows // len(labels)
    parts = [records[records["label"] == label].sample(n=per_label, random_state=seed) for label in labels]
    return pd.concat(parts).sort_values("pair_id", ignore_index=True)
