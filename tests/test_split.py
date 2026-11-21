"""Tests for the document-level dev split, leakage checks, and label-balanced sampling."""

import pandas as pd
import pytest

from druglink.data.split import check_no_leakage, make_dev_split, sample_by_label
from druglink.labels import LABELS


def make_records() -> pd.DataFrame:
    """Return 10 fake pairs per label."""
    return pd.DataFrame(
        {"pair_id": [f"p{i}" for i in range(50)], "label": [label for label in LABELS for _ in range(10)]}
    )


def make_corpus(n_docs: int = 40) -> pd.DataFrame:
    """Return fake pairs where every document holds one pair of each label."""
    rows = [
        {"pair_id": f"d{d}.p{i}", "doc_id": f"d{d}", "label": label, "split": "train"}
        for d in range(n_docs)
        for i, label in enumerate(LABELS)
    ]
    return pd.DataFrame(rows)


def test_dev_split_has_no_document_overlap() -> None:
    corpus = make_corpus()
    train, dev = make_dev_split(corpus, n_folds=10, dev_fold=0, seed=42)
    assert set(train["doc_id"]).isdisjoint(dev["doc_id"])
    assert len(train) + len(dev) == len(corpus)
    assert set(train["split"]) == {"train"}
    assert set(dev["split"]) == {"dev"}


def test_dev_split_is_repeatable() -> None:
    first = make_dev_split(make_corpus(), n_folds=10, dev_fold=0, seed=42)
    second = make_dev_split(make_corpus(), n_folds=10, dev_fold=0, seed=42)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)


def test_dev_split_has_all_labels() -> None:
    _, dev = make_dev_split(make_corpus(), n_folds=10, dev_fold=0, seed=42)
    assert set(dev["label"]) == set(LABELS)


def test_dev_split_rejects_bad_fold() -> None:
    with pytest.raises(ValueError):
        make_dev_split(make_corpus(), n_folds=10, dev_fold=10, seed=42)


def test_check_no_leakage_passes_disjoint_splits() -> None:
    train, dev = make_dev_split(make_corpus(), n_folds=10, dev_fold=0, seed=42)
    check_no_leakage(train, dev)


@pytest.mark.parametrize(
    ("doc_id", "pair_id", "column"),
    [("d0", "new.p0", "doc_id"), ("new", "d0.p0", "pair_id")],
)
def test_check_no_leakage_catches_shared_ids(doc_id: str, pair_id: str, column: str) -> None:
    train = pd.DataFrame({"doc_id": ["d0"], "pair_id": ["d0.p0"]})
    test = pd.DataFrame({"doc_id": [doc_id], "pair_id": [pair_id]})
    with pytest.raises(ValueError, match=column):
        check_no_leakage(train, test)


def test_sample_by_label_is_balanced_and_repeatable() -> None:
    first = sample_by_label(make_records(), 30, list(LABELS), seed=42)
    second = sample_by_label(make_records(), 30, list(LABELS), seed=42)
    assert first["label"].value_counts().to_dict() == {label: 6 for label in LABELS}
    pd.testing.assert_frame_equal(first, second)


def test_sample_by_label_rejects_uneven_size() -> None:
    with pytest.raises(ValueError):
        sample_by_label(make_records(), 31, list(LABELS), seed=42)
