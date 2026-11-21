"""Label set for DDI classification, as frozen in docs/data_contract.md."""

POSITIVE_LABELS: tuple[str, ...] = ("mechanism", "effect", "advise", "int")
NEGATIVE_LABEL: str = "none"
LABELS: tuple[str, ...] = (*POSITIVE_LABELS, NEGATIVE_LABEL)


def is_valid_label(label: str) -> bool:
    """Return True if ``label`` is one of the five exact lowercase labels."""
    return label in LABELS
