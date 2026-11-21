"""Tests for label-balanced sampling."""

import pandas as pd
import pytest

from druglink.data.split import sample_by_label
from druglink.labels import LABELS


def make_records() -> pd.DataFrame:
    """Return 10 fake pairs per label."""
    return pd.DataFrame(
        {"pair_id": [f"p{i}" for i in range(50)], "label": [label for label in LABELS for _ in range(10)]}
    )


def test_sample_by_label_is_balanced_and_repeatable() -> None:
    first = sample_by_label(make_records(), 30, list(LABELS), seed=42)
    second = sample_by_label(make_records(), 30, list(LABELS), seed=42)
    assert first["label"].value_counts().to_dict() == {label: 6 for label in LABELS}
    pd.testing.assert_frame_equal(first, second)


def test_sample_by_label_rejects_uneven_size() -> None:
    with pytest.raises(ValueError):
        sample_by_label(make_records(), 31, list(LABELS), seed=42)
