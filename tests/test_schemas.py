"""Tests for the PairRecord and RunMeta contract models."""

from typing import Any

import pytest
from pydantic import ValidationError

from druglink.schemas import PairRecord, RunMeta

SENTENCE = "Aspirin increases the effect of warfarin."


def valid_pair(**overrides: Any) -> dict[str, Any]:
    """Return a valid pair record dict, with optional field overrides."""
    record = {
        "pair_id": "DDI-DrugBank.d1.s0.p0",
        "doc_id": "DDI-DrugBank.d1",
        "sent_id": "DDI-DrugBank.d1.s0",
        "source": "DrugBank",
        "split": "train",
        "sentence": SENTENCE,
        "e1_id": "DDI-DrugBank.d1.s0.e0",
        "e1": "Aspirin",
        "e1_type": "drug",
        "e1_span": [0, 7],
        "e2_id": "DDI-DrugBank.d1.s0.e1",
        "e2": "warfarin",
        "e2_type": "drug",
        "e2_span": [32, 40],
        "e1_offset_raw": "0-6",
        "e2_offset_raw": "32-39",
        "label": "effect",
    }
    record.update(overrides)
    return record


def valid_run(**overrides: Any) -> dict[str, Any]:
    """Return a valid run metadata dict, with optional field overrides."""
    run = {
        "method": "pubmedbert",
        "setting": "finetune",
        "seed": 1,
        "split": "test",
        "n_examples": 5716,
        "train_time_sec": 1800.0,
        "infer_time_sec": 60.0,
        "hardware": "1x T4 16GB",
        "gpu_count": 1,
        "notes": "",
    }
    run.update(overrides)
    return run


def test_valid_pair_passes() -> None:
    record = PairRecord(**valid_pair())
    assert record.e1_span == (0, 7)
    assert SENTENCE[slice(*record.e2_span)] == record.e2


@pytest.mark.parametrize("label", ["Effect", "false", "interaction", ""])
def test_bad_label_fails(label: str) -> None:
    with pytest.raises(ValidationError):
        PairRecord(**valid_pair(label=label))


@pytest.mark.parametrize("span", [[7, 7], [7, 0], [-1, 5], [30, 99]])
def test_bad_span_fails(span: list[int]) -> None:
    with pytest.raises(ValidationError):
        PairRecord(**valid_pair(e1_span=span))


def test_bad_source_fails() -> None:
    with pytest.raises(ValidationError):
        PairRecord(**valid_pair(source="PubMed"))


def test_extra_field_fails() -> None:
    with pytest.raises(ValidationError):
        PairRecord(**valid_pair(confidence=0.9))


def test_valid_run_passes() -> None:
    assert RunMeta(**valid_run()).gpu_count == 1


@pytest.mark.parametrize("field", ["train_time_sec", "infer_time_sec"])
def test_negative_time_fails(field: str) -> None:
    with pytest.raises(ValidationError):
        RunMeta(**valid_run(**{field: -1.0}))
