"""Pydantic models for the shared record formats in docs/data_contract.md."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from druglink.labels import LABELS

Span = tuple[int, int]


class PairRecord(BaseModel):
    """One drug pair in one sentence, as stored in data/processed/{split}.jsonl."""

    # Extra fields are rejected so the contract cannot drift silently.
    model_config = ConfigDict(extra="forbid")

    pair_id: str
    doc_id: str
    sent_id: str
    source: Literal["DrugBank", "MedLine"]
    split: Literal["train", "dev", "test"]
    sentence: str
    e1_id: str
    e1: str
    e1_type: Literal["drug", "brand", "group", "drug_n"]
    e1_span: Span
    e2_id: str
    e2: str
    e2_type: Literal["drug", "brand", "group", "drug_n"]
    e2_span: Span
    e1_offset_raw: str
    e2_offset_raw: str
    label: str

    @field_validator("label")
    @classmethod
    def check_label(cls, value: str) -> str:
        """Reject anything that is not one of the five exact lowercase labels."""
        if value not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, got {value!r}")
        return value

    @field_validator("e1_span", "e2_span")
    @classmethod
    def check_span_order(cls, value: Span) -> Span:
        """Spans are [start, end) with 0 <= start < end."""
        start, end = value
        if not 0 <= start < end:
            raise ValueError(f"span must satisfy 0 <= start < end, got {value}")
        return value

    @model_validator(mode="after")
    def check_spans_in_sentence(self) -> "PairRecord":
        """Both spans must fall inside the sentence text."""
        for name in ("e1_span", "e2_span"):
            if getattr(self, name)[1] > len(self.sentence):
                raise ValueError(f"{name} {getattr(self, name)} ends past the sentence end")
        return self


class RunMeta(BaseModel):
    """Metadata for one prediction run, stored in runs/{method}_{setting}_seed{N}.json."""

    model_config = ConfigDict(extra="forbid")

    method: str
    setting: str
    seed: int = Field(ge=0)
    split: Literal["dev", "test"]
    n_examples: int = Field(gt=0)
    train_time_sec: float = Field(ge=0)
    infer_time_sec: float = Field(ge=0)
    hardware: str
    gpu_count: int = Field(ge=0)
    notes: str = ""
