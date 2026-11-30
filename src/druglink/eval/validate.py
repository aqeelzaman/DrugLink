"""Check prediction files and run metadata against the shared contract."""

from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from druglink.eval.predictions import PRED_COLUMNS, read_predictions
from druglink.labels import LABELS
from druglink.schemas import RunMeta

# Only the first few offending IDs are listed, so a broken file gives a readable report.
MAX_EXAMPLES = 5


def _examples(values: pd.Series | set[str]) -> str:
    """Format up to MAX_EXAMPLES values for an error message."""
    shown = sorted(set(values))[:MAX_EXAMPLES]
    return ", ".join(repr(v) for v in shown)


def check_predictions(preds: pd.DataFrame, gold: pd.DataFrame) -> list[str]:
    """Return every problem with a prediction table compared with the gold pairs."""
    if list(preds.columns) != list(PRED_COLUMNS):
        return [f"columns must be exactly {list(PRED_COLUMNS)}, got {list(preds.columns)}"]

    problems = []
    duplicated = preds.loc[preds["pair_id"].duplicated(), "pair_id"]
    if not duplicated.empty:
        problems.append(f"{duplicated.nunique()} duplicated pair_ids, e.g. {_examples(duplicated)}")

    pred_ids, gold_ids = set(preds["pair_id"]), set(gold["pair_id"])
    missing, extra = gold_ids - pred_ids, pred_ids - gold_ids
    if missing:
        problems.append(f"{len(missing)} gold pair_ids missing, e.g. {_examples(missing)}")
    if extra:
        problems.append(f"{len(extra)} pair_ids not in the gold split, e.g. {_examples(extra)}")

    invalid = preds.loc[~preds["pred"].isin(LABELS), "pred"]
    if not invalid.empty:
        problems.append(
            f"{len(invalid)} rows with invalid labels, e.g. {_examples(invalid)}; "
            f"allowed: {list(LABELS)}"
        )
    return problems


def validate_predictions(pred_path: str | Path, gold_df: pd.DataFrame) -> list[str]:
    """Read a prediction CSV and return every problem found; an empty list means it is valid."""
    return check_predictions(read_predictions(pred_path), gold_df)


def validate_run_meta(run_path: str | Path) -> list[str]:
    """Check a run metadata JSON with RunMeta and return every problem found."""
    try:
        RunMeta.model_validate_json(Path(run_path).read_text(encoding="utf-8"))
    except ValidationError as err:
        return [
            f"{'.'.join(str(part) for part in e['loc']) or 'file'}: {e['msg']}"
            for e in err.errors()
        ]
    return []
