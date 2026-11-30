"""Simple sanity-check predictors used to make sure the evaluation behaves as expected."""

import numpy as np
import pandas as pd

from druglink.eval.aggregate import parse_pred_name
from druglink.labels import LABELS, NEGATIVE_LABEL, POSITIVE_LABELS
from druglink.schemas import RunMeta


def constant_predictions(pair_ids: pd.Series, label: str) -> pd.DataFrame:
    """Predict the same label for every pair."""
    return pd.DataFrame({"pair_id": pair_ids.to_numpy(), "pred": label})


def all_none(pair_ids: pd.Series) -> pd.DataFrame:
    """Predict no interaction for every pair. Its micro F1 must be 0."""
    return constant_predictions(pair_ids, NEGATIVE_LABEL)


def majority_positive_label(train_labels: pd.Series) -> str:
    """Return the most frequent positive label in the training labels."""
    return train_labels[train_labels.isin(POSITIVE_LABELS)].value_counts().idxmax()


def majority_positive(pair_ids: pd.Series, train_labels: pd.Series) -> pd.DataFrame:
    """Predict the most frequent positive training label for every pair."""
    return constant_predictions(pair_ids, majority_positive_label(train_labels))


def random_by_distribution(pair_ids: pd.Series, train_labels: pd.Series, seed: int) -> pd.DataFrame:
    """Sample each prediction at random, following the training label distribution."""
    probs = train_labels.value_counts(normalize=True).reindex(LABELS, fill_value=0.0)
    rng = np.random.default_rng(seed)
    preds = rng.choice(list(LABELS), size=len(pair_ids), p=probs.to_numpy())
    return pd.DataFrame({"pair_id": pair_ids.to_numpy(), "pred": preds})


def make_baselines(
    pair_ids: pd.Series, train_labels: pd.Series, seed: int
) -> dict[str, pd.DataFrame]:
    """Return all baseline predictions keyed by their file stem."""
    return {
        "baseline_allnone_seed0": all_none(pair_ids),
        "baseline_majoritypos_seed0": majority_positive(pair_ids, train_labels),
        f"baseline_random_seed{seed}": random_by_distribution(pair_ids, train_labels, seed),
    }


def baseline_run_meta(stem: str, split: str, n_examples: int) -> RunMeta:
    """Return run metadata for a baseline: no training, negligible time, CPU only."""
    parts = parse_pred_name(f"{stem}.csv")
    if parts is None:
        raise ValueError(f"baseline stem {stem!r} does not follow the file name contract")
    return RunMeta(
        **parts, split=split, n_examples=n_examples, train_time_sec=0.0, infer_time_sec=0.0,
        hardware="cpu", gpu_count=0, notes="sanity-check baseline",
    )
