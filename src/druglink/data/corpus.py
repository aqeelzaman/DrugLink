"""Read-only access to the DDI 2013 corpus XML files."""

import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from druglink.labels import NEGATIVE_LABEL
from druglink.logging_utils import get_logger
from druglink.schemas import PairRecord

logger = get_logger(__name__)

# Folder names inside the corpus, keyed by "<split>/<source>".
# The test set is the DDI Extraction one; the DrugNER test folder is ignored on purpose.
SPLIT_FOLDERS: dict[str, tuple[str, ...]] = {
    "train/DrugBank": ("Train", "DrugBank"),
    "train/MedLine": ("Train", "MedLine"),
    "test/DrugBank": ("Test", "Test for DDI Extraction task", "DrugBank"),
    "test/MedLine": ("Test", "Test for DDI Extraction task", "MedLine"),
}

COUNT_COLUMNS: tuple[str, ...] = (
    "documents",
    "sentences",
    "entities",
    "discontinuous_offsets",
    "pairs",
    "ddi_true",
    "ddi_false",
    "ddi_true_no_type",
)


def find_corpus_root(raw_dir: str | Path) -> Path:
    """Return the folder under ``raw_dir`` that holds the ``Train`` and ``Test`` folders."""
    for train_dir in sorted(Path(raw_dir).rglob("Train")):
        root = train_dir.parent
        if (root / "Test" / "Test for DDI Extraction task").is_dir():
            return root
    raise FileNotFoundError(f"No DDI 2013 corpus found under {raw_dir}. Run scripts/get_corpus.sh.")


def find_xml_files(raw_dir: str | Path) -> dict[str, list[Path]]:
    """Map each ``split/source`` key to its sorted list of XML files."""
    root = find_corpus_root(raw_dir)
    files = {}
    for key, parts in SPLIT_FOLDERS.items():
        folder = root.joinpath(*parts)
        files[key] = sorted(folder.glob("*.xml"))
        if not files[key]:
            raise FileNotFoundError(f"No XML files in {folder}")
    return files


def count_document(path: Path) -> Counter:
    """Count sentences, entities, pairs, and label details in one corpus XML file."""
    counts: Counter = Counter(documents=1)
    document = ET.parse(path).getroot()
    for sentence in document.iter("sentence"):
        counts["sentences"] += 1
        for entity in sentence.iter("entity"):
            counts["entities"] += 1
            counts[f"entity_type:{entity.get('type')}"] += 1
            if ";" in entity.get("charOffset", ""):
                counts["discontinuous_offsets"] += 1
        for pair in sentence.iter("pair"):
            counts["pairs"] += 1
            ddi = pair.get("ddi")
            if ddi == "false":
                counts["ddi_false"] += 1
            elif ddi == "true":
                counts["ddi_true"] += 1
                pair_type = pair.get("type")
                if pair_type:
                    counts[f"pair_type:{pair_type}"] += 1
                else:
                    counts["ddi_true_no_type"] += 1
            else:
                # Anything other than true/false would break the label mapping, so surface it.
                counts[f"ddi_other:{ddi}"] += 1
    return counts


def inspect_corpus(files: dict[str, list[Path]]) -> pd.DataFrame:
    """Return one row of counts per ``split/source`` key, plus a total row per split."""
    rows = []
    for key, paths in files.items():
        split, source = key.split("/")
        counts = sum((count_document(path) for path in paths), Counter())
        rows.append({"split": split, "source": source, **counts})
    table = pd.DataFrame(rows).fillna(0)
    totals = table.groupby("split", sort=False).sum(numeric_only=True).reset_index()
    totals["source"] = "all"
    table = pd.concat([table, totals], ignore_index=True)
    table = table.sort_values(["split", "source"], key=_split_order, ignore_index=True)
    count_cols = [c for c in table.columns if c not in ("split", "source")]
    table[count_cols] = table[count_cols].astype(int)
    return table


def _split_order(column: pd.Series) -> pd.Series:
    """Sort key that puts train before test and the 'all' row last within a split."""
    order = {"train": 0, "test": 1, "DrugBank": 0, "MedLine": 1, "all": 2}
    return column.map(order)


def format_inspection(table: pd.DataFrame) -> str:
    """Render the inspection counts as markdown: overview, entity types, and pair types."""
    keys = ["split", "source"]
    sections = [
        ("Overview", [*keys, *[c for c in COUNT_COLUMNS if c in table.columns]]),
        ("Entity types", [*keys, *sorted(c for c in table.columns if c.startswith("entity_type:"))]),
        ("Positive pair types", [*keys, *sorted(c for c in table.columns if c.startswith("pair_type:"))]),
    ]
    other = sorted(c for c in table.columns if c.startswith("ddi_other:"))
    if other:
        sections.append(("Unexpected ddi values", [*keys, *other]))
    parts = ["# DDI 2013 corpus inspection"]
    for title, columns in sections:
        renamed = table[columns].rename(columns=lambda c: c.split(":", 1)[-1])
        parts.append(f"## {title}\n\n{renamed.to_markdown(index=False)}")
    return "\n\n".join(parts) + "\n"


def parse_offset(raw: str) -> tuple[int, int]:
    """Turn a corpus charOffset into a ``[start, end)`` span covering its first piece.

    The corpus end is inclusive, so ``"10-16"`` becomes ``(10, 17)``.
    Discontinuous offsets such as ``"12-20;30-35"`` keep only the first piece.
    """
    start, end = raw.split(";")[0].split("-")
    return int(start), int(end) + 1


def pair_label(pair: ET.Element) -> str | None:
    """Map a pair element to its label, or None if it is positive but has no type."""
    if pair.get("ddi") == "false":
        return NEGATIVE_LABEL
    pair_type = pair.get("type")
    return pair_type.lower() if pair_type else None


def entity_fields(prefix: str, entity: ET.Element) -> dict:
    """Return the pair-record fields for one entity, prefixed with ``e1`` or ``e2``."""
    raw = entity.get("charOffset")
    return {
        f"{prefix}_id": entity.get("id"),
        prefix: entity.get("text"),
        f"{prefix}_type": entity.get("type"),
        f"{prefix}_span": parse_offset(raw),
        f"{prefix}_offset_raw": raw,
    }


def parse_document(xml_path: str | Path, split: str, source: str) -> list[dict]:
    """Return one pair-record dict per <pair> in a corpus XML file.

    Positive pairs with no type match none of the five labels, so they are
    dropped and logged.
    """
    document = ET.parse(xml_path).getroot()
    records = []
    for sentence in document.iter("sentence"):
        entities = {entity.get("id"): entity for entity in sentence.iter("entity")}
        for pair in sentence.iter("pair"):
            label = pair_label(pair)
            if label is None:
                logger.warning("Dropping pair %s: ddi=true with no type", pair.get("id"))
                continue
            records.append(
                {
                    "pair_id": pair.get("id"),
                    "doc_id": document.get("id"),
                    "sent_id": sentence.get("id"),
                    "source": source,
                    "split": split,
                    "sentence": sentence.get("text"),
                    **entity_fields("e1", entities[pair.get("e1")]),
                    **entity_fields("e2", entities[pair.get("e2")]),
                    "label": label,
                }
            )
    return records


def validate_records(records: pd.DataFrame) -> None:
    """Check every row against PairRecord and pair_id uniqueness; raise if any fail.

    All failures are logged first so one run shows every problem, not just the first.
    """
    failures = 0
    for row in records.to_dict(orient="records"):
        try:
            PairRecord(**row)
        except ValidationError as error:
            failures += 1
            logger.error("Invalid pair %s: %s", row.get("pair_id"), error)
    duplicates = records.loc[records["pair_id"].duplicated(), "pair_id"]
    for pair_id in duplicates:
        failures += 1
        logger.error("Duplicate pair_id %s", pair_id)
    if failures:
        raise ValueError(f"{failures} pair records failed validation")


def count_span_mismatches(records: pd.DataFrame) -> int:
    """Log and count continuous entities whose span text differs from the entity text.

    Discontinuous entities are skipped because their span covers only the first piece.
    """
    mismatches = 0
    for row in records.itertuples(index=False):
        for prefix in ("e1", "e2"):
            if ";" in getattr(row, f"{prefix}_offset_raw"):
                continue
            start, end = getattr(row, f"{prefix}_span")
            if row.sentence[start:end] != getattr(row, prefix):
                mismatches += 1
                logger.warning(
                    "Span mismatch %s %s: %r != %r",
                    row.pair_id, getattr(row, f"{prefix}_id"),
                    row.sentence[start:end], getattr(row, prefix),
                )
    return mismatches


def load_corpus(raw_dir: str | Path, split: str) -> pd.DataFrame:
    """Parse, validate, and span-check every pair in one corpus split (both sources)."""
    files = find_xml_files(raw_dir)
    records = [
        record
        for key, paths in files.items()
        if key.split("/")[0] == split
        for path in paths
        for record in parse_document(path, split, key.split("/")[1])
    ]
    if not records:
        raise ValueError(f"No pairs found for split {split!r}")
    table = pd.DataFrame(records, columns=list(PairRecord.model_fields))
    validate_records(table)
    mismatches = count_span_mismatches(table)
    logger.info("Loaded %d %s pairs, %d span mismatches", len(table), split, mismatches)
    return table
