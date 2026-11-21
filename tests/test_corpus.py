"""Tests for corpus inspection and XML-to-pair parsing."""

import shutil
from pathlib import Path

import pandas as pd
import pytest

from druglink.data.corpus import (
    SPLIT_FOLDERS,
    count_document,
    count_span_mismatches,
    find_xml_files,
    format_inspection,
    inspect_corpus,
    load_corpus,
    parse_document,
    parse_offset,
    validate_records,
)

FIXTURE = Path(__file__).parent / "fixtures" / "sample_doc.xml"
MINI = Path(__file__).parent / "fixtures" / "mini.xml"


@pytest.fixture
def fake_raw_dir(tmp_path: Path) -> Path:
    """Build a corpus tree with one fixture file per split/source, plus an ignored NER test.

    DrugBank and MedLine get different files so pair IDs stay unique within a split.
    """
    root = tmp_path / "DDICorpus" / "DDICorpus"
    for key, parts in SPLIT_FOLDERS.items():
        folder = root.joinpath(*parts)
        folder.mkdir(parents=True)
        shutil.copy(FIXTURE if key.endswith("DrugBank") else MINI, folder / "doc.xml")
    ner = root / "Test" / "Test for DrugNER task" / "DrugBank"
    ner.mkdir(parents=True)
    shutil.copy(FIXTURE, ner / "ner.xml")
    return tmp_path


def test_count_document() -> None:
    counts = count_document(FIXTURE)
    assert counts["documents"] == 1
    assert counts["sentences"] == 3
    assert counts["entities"] == 5
    assert counts["discontinuous_offsets"] == 1
    assert counts["pairs"] == 4
    assert counts["ddi_true"] == 3
    assert counts["ddi_false"] == 1
    assert counts["ddi_true_no_type"] == 1
    assert counts["pair_type:effect"] == 1
    assert counts["pair_type:int"] == 1
    assert counts["entity_type:group"] == 2


def test_find_xml_files_skips_ner_test(fake_raw_dir: Path) -> None:
    files = find_xml_files(fake_raw_dir)
    assert set(files) == set(SPLIT_FOLDERS)
    assert all(len(paths) == 1 for paths in files.values())
    assert not any("DrugNER" in str(p) for paths in files.values() for p in paths)


def test_find_xml_files_missing_corpus(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        find_xml_files(tmp_path)


def test_inspect_corpus_totals(fake_raw_dir: Path) -> None:
    table = inspect_corpus(find_xml_files(fake_raw_dir))
    totals = table[table["source"] == "all"].set_index("split")
    assert list(table["split"]) == ["train"] * 3 + ["test"] * 3
    assert totals.loc["train", "documents"] == 2
    assert totals.loc["test", "pairs"] == 6


def test_format_inspection_has_sections(fake_raw_dir: Path) -> None:
    report = format_inspection(inspect_corpus(find_xml_files(fake_raw_dir)))
    for heading in ("## Overview", "## Entity types", "## Positive pair types"):
        assert heading in report
    assert "| mechanism" not in report


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("10-16", (10, 17)), ("0-0", (0, 1)), ("12-20;30-35", (12, 21)), ("1-2;4-5;7-8", (1, 3))],
)
def test_parse_offset(raw: str, expected: tuple[int, int]) -> None:
    assert parse_offset(raw) == expected


def test_parse_document_mini() -> None:
    records = parse_document(MINI, "train", "MedLine")
    assert [r["pair_id"] for r in records] == ["DDI-MedLine.d9.s0.p0", "DDI-MedLine.d9.s1.p0"]
    positive, negative = records
    assert positive["label"] == "mechanism"
    assert negative["label"] == "none"
    assert positive["doc_id"] == "DDI-MedLine.d9"
    assert positive["e1"] == "Loop diuretics"
    assert positive["e1_span"] == (0, 4)
    assert positive["e1_offset_raw"] == "0-3;18-26"
    assert positive["sentence"][slice(*positive["e2_span"])] == "lithium"
    # The XML-escaped line break is kept so spans still line up with the raw text.
    assert negative["sentence"].endswith("\r\n")
    assert negative["sentence"][slice(*negative["e2_span"])] == "ibuprofen"


def test_parse_document_drops_untyped_positive(caplog: pytest.LogCaptureFixture) -> None:
    records = parse_document(FIXTURE, "train", "DrugBank")
    assert "DDI-DrugBank.d1.s1.p2" not in {r["pair_id"] for r in records}
    assert len(records) == 3
    assert "DDI-DrugBank.d1.s1.p2" in caplog.text


def test_validate_records_passes_mini() -> None:
    validate_records(pd.DataFrame(parse_document(MINI, "train", "MedLine")))


def test_validate_records_raises_on_bad_rows() -> None:
    records = parse_document(MINI, "train", "MedLine")
    records[0]["label"] = "Mechanism"
    records[1]["pair_id"] = records[0]["pair_id"]
    with pytest.raises(ValueError, match="2 pair records failed"):
        validate_records(pd.DataFrame(records))


def test_span_mismatch_skips_discontinuous() -> None:
    records = pd.DataFrame(parse_document(MINI, "train", "MedLine"))
    assert count_span_mismatches(records) == 0
    records.loc[1, "e1"] = "Aspirin"
    assert count_span_mismatches(records) == 1


def test_load_corpus_one_split(fake_raw_dir: Path) -> None:
    test = load_corpus(fake_raw_dir, "test")
    assert set(test["split"]) == {"test"}
    assert set(test["source"]) == {"DrugBank", "MedLine"}
    # 3 typed pairs from the DrugBank fixture (one untyped dropped) + 2 from mini.xml.
    assert len(test) == 5
