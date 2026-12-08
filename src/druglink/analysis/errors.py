"""Compare two prediction files pair by pair and export their errors for manual analysis."""

from pathlib import Path

import numpy as np
import pandas as pd

from druglink.analysis.rare_class import RARE_LABEL
from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.data.marking import mark_entities
from druglink.eval.metrics import align
from druglink.eval.predictions import read_predictions
from druglink.eval.tables import to_markdown
from druglink.eval.validate import check_predictions
from druglink.labels import LABELS

GROUPS: tuple[str, ...] = ("both_correct", "only_a_correct", "only_b_correct", "both_wrong")
ERROR_COLUMNS: tuple[str, ...] = ("pair_id", "source", "sentence", "gold", "pred_a", "pred_b",
                                  "group")
ANNOTATION_COLUMNS: tuple[str, ...] = ("error_category", "notes")


def load_valid_predictions(path: str | Path, gold_df: pd.DataFrame) -> pd.DataFrame:
    """Read a prediction CSV, raising ValueError if it breaks the shared contract."""
    preds = read_predictions(path)
    problems = check_predictions(preds, gold_df)
    if problems:
        raise ValueError(f"{Path(path).name} failed validation: {'; '.join(problems)}")
    return preds


def assign_groups(gold: pd.Series, pred_a: pd.Series, pred_b: pd.Series) -> pd.Series:
    """Label each pair by which of the two methods got its 5-way label right."""
    correct_a = (pred_a == gold).to_numpy()
    correct_b = (pred_b == gold).to_numpy()
    group = np.select(
        [correct_a & correct_b, correct_a, correct_b], list(GROUPS[:3]), default=GROUPS[3]
    )
    return pd.Series(group, index=gold.index, name="group")


def join_errors(gold_df: pd.DataFrame, preds_a: pd.DataFrame, preds_b: pd.DataFrame) -> pd.DataFrame:
    """Return one row per gold pair with its marked sentence, both predictions, and group."""
    gold, pred_a = align(gold_df, preds_a)
    _, pred_b = align(gold_df, preds_b)
    marked = [
        mark_entities(row.sentence, row.e1_span, row.e2_span, style="tags")
        for row in gold_df.itertuples(index=False)
    ]
    table = pd.DataFrame({
        "pair_id": gold_df["pair_id"].to_numpy(),
        "source": gold_df["source"].to_numpy(),
        "sentence": marked,
        "gold": gold,
        "pred_a": pred_a,
        "pred_b": pred_b,
    })
    table["group"] = assign_groups(table["gold"], table["pred_a"], table["pred_b"])
    return table.loc[:, list(ERROR_COLUMNS)]


def group_counts(errors: pd.DataFrame) -> pd.DataFrame:
    """Count pairs in each group, broken down by gold label, with a total row."""
    counts = pd.crosstab(errors["gold"], errors["group"])
    counts = counts.reindex(index=list(LABELS), columns=list(GROUPS), fill_value=0)
    counts.loc["total"] = counts.sum()
    counts["total"] = counts.sum(axis=1)
    return counts.rename_axis(index="gold", columns=None).reset_index()


def sample_for_annotation(errors: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """Pick wrong cases for hand labeling: every rare-class error plus a stratified sample.

    A pair counts as wrong when at least one method got it wrong. The rest of the sheet,
    up to ``size`` rows, is sampled from the other wrong pairs in proportion to their gold
    label. Rows are shuffled so that splitting the sheet into equal parts gives each
    annotator a similar mix.
    """
    wrong = errors[errors["group"] != "both_correct"]
    rare = wrong[wrong["gold"] == RARE_LABEL]
    rest = wrong[wrong["gold"] != RARE_LABEL]
    n_rest = min(max(size - len(rare), 0), len(rest))
    sampled = rest.iloc[:0]
    if n_rest:
        sampled = rest.groupby("gold", group_keys=False).sample(
            frac=n_rest / len(rest), random_state=seed
        )
    sheet = pd.concat([rare, sampled]).sample(frac=1, random_state=seed)
    return sheet.assign(**{column: "" for column in ANNOTATION_COLUMNS}).reset_index(drop=True)


def counts_markdown(counts: pd.DataFrame, name_a: str, name_b: str) -> str:
    """Render the group counts as markdown, naming which file is A and which is B."""
    return f"# Error groups\n\n- A: `{name_a}`\n- B: `{name_b}`\n\n{to_markdown(counts)}\n"


def run_error_analysis(
    path_a: str | Path, path_b: str | Path, config_path: str | Path | None = None
) -> dict[str, Path]:
    """Compare two test prediction files and write the group counts, errors, and annotation sheet.

    Returns the path of every file written, keyed by a short name.
    """
    config = load_config(config_path)
    results_dir = Path(config["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    gold_df = load_split("test", config_path)
    name_a, name_b = Path(path_a).stem, Path(path_b).stem

    errors = join_errors(
        gold_df, load_valid_predictions(path_a, gold_df), load_valid_predictions(path_b, gold_df)
    )
    sheet = sample_for_annotation(errors, config["analysis"]["annotation_size"], config["seed"])

    paths = {
        "groups": results_dir / "error_groups.md",
        "errors": results_dir / f"errors_{name_a}_vs_{name_b}.csv",
        "annotation": results_dir / "annotation_sheet.csv",
    }
    paths["groups"].write_text(counts_markdown(group_counts(errors), name_a, name_b),
                               encoding="utf-8")
    errors.to_csv(paths["errors"], index=False)
    sheet.to_csv(paths["annotation"], index=False)
    return paths
