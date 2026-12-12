"""Rare-class analysis: per-class scores next to train frequency, and where int pairs go.

Every table is built for all test pairs and again for each source (DrugBank, MedLine),
because the two sources differ in style. Scores and counts are averaged over seeds.
"""

from pathlib import Path

import pandas as pd

from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.eval.aggregate import discover_predictions
from druglink.eval.metrics import align, confusion, per_class_scores
from druglink.eval.predictions import predictions_dir, read_predictions
from druglink.eval.tables import to_markdown
from druglink.eval.validate import check_predictions
from druglink.labels import LABELS
from druglink.logging_utils import get_logger

logger = get_logger(__name__)

RARE_LABEL = "int"
ALL_SOURCES = "all"
KEYS: list[str] = ["method", "setting"]
# Gold int row: what int pairs were predicted as. Predicted int column: where int predictions came from.
DIRECTIONS: tuple[str, ...] = ("gold_int", "pred_int")
COUNT_FORMATS: dict[str, str] = {label: ".1f" for label in (*LABELS, "total")}


def source_masks(gold_df: pd.DataFrame) -> dict[str, pd.Series]:
    """Return a positional boolean mask for all pairs and for each source, in that order."""
    source = gold_df["source"].reset_index(drop=True)
    masks = {ALL_SOURCES: pd.Series(True, index=source.index)}
    masks.update({name: source == name for name in sorted(source.unique())})
    return masks


def label_frequency(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Count each label for all pairs and per source, as <prefix>_n and <prefix>_pct columns."""
    frames = []
    for source, mask in source_masks(df).items():
        counts = df["label"].reset_index(drop=True)[mask].value_counts().reindex(LABELS, fill_value=0)
        frames.append(pd.DataFrame({
            "source": source,
            "label": list(LABELS),
            f"{prefix}_n": counts.to_numpy(),
            f"{prefix}_pct": 100 * counts.to_numpy() / max(int(mask.sum()), 1),
        }))
    return pd.concat(frames, ignore_index=True)


def score_file(gold_df: pd.DataFrame, preds: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Return per-class recall/F1 rows and int confusion rows for one file, per source."""
    gold, pred = align(gold_df, preds)
    class_rows, int_rows = [], []
    for source, mask in source_masks(gold_df).items():
        scores = per_class_scores(gold[mask], pred[mask])
        class_rows += [
            {"source": source, "label": label, "recall": float(scores.loc[label, "recall"]),
             "f1": float(scores.loc[label, "f1"])}
            for label in LABELS
        ]
        matrix = confusion(gold[mask], pred[mask])
        int_rows += [
            {"source": source, "direction": "gold_int", **matrix.loc[RARE_LABEL].to_dict()},
            {"source": source, "direction": "pred_int", **matrix[RARE_LABEL].to_dict()},
        ]
    return class_rows, int_rows


def collect_scores(
    predictions: pd.DataFrame, gold_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score every valid listed file; return per-class rows and int confusion rows.

    Files that fail validation are skipped with a warning.
    """
    class_rows, int_rows = [], []
    for file in predictions.itertuples(index=False):
        preds = read_predictions(file.path)
        problems = check_predictions(preds, gold_df)
        if problems:
            logger.warning("Skipping %s: %s", Path(file.path).name, "; ".join(problems))
            continue
        key = {"method": file.method, "setting": file.setting, "seed": file.seed}
        file_classes, file_ints = score_file(gold_df, preds)
        class_rows += [{**key, **row} for row in file_classes]
        int_rows += [{**key, **row} for row in file_ints]
    return pd.DataFrame(class_rows), pd.DataFrame(int_rows)


def class_table(
    class_rows: pd.DataFrame, train_df: pd.DataFrame, gold_df: pd.DataFrame
) -> pd.DataFrame:
    """Return recall and F1 (mean and std over seeds) next to train and test label counts.

    Rows are ordered by source, then label in LABELS order, then method, so the methods
    sit next to each other for each class.
    """
    grouped = class_rows.groupby(["source", "label", *KEYS], sort=False)
    summary = grouped[["recall", "f1"]].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_seeds"] = grouped["seed"].nunique()
    table = (
        label_frequency(train_df, "train")
        .merge(label_frequency(gold_df, "test")[["source", "label", "test_n"]], on=["source", "label"])
        .merge(summary.reset_index(), on=["source", "label"])
    )
    table["label"] = pd.Categorical(table["label"], categories=LABELS, ordered=True)
    return table.sort_values(["source", "label", *KEYS], key=_source_order, ignore_index=True)


def int_table(int_rows: pd.DataFrame) -> pd.DataFrame:
    """Return the int row and column of the confusion matrix, as mean counts over seeds."""
    grouped = int_rows.groupby(["source", "direction", *KEYS], sort=False)
    table = grouped[list(LABELS)].mean()
    table["total"] = table.sum(axis=1)
    table["n_seeds"] = grouped["seed"].nunique()
    return table.reset_index().sort_values(["source", "direction", *KEYS], key=_source_order,
                                           ignore_index=True)


def _source_order(column: pd.Series) -> pd.Series:
    """Sort key that puts the all-sources rows before the per-source rows."""
    if column.name == "source":
        return column.map(lambda s: f"{int(s != ALL_SOURCES)}{s}")
    return column


def build_rare_class(split: str = "test", config_path: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Score every prediction file for ``split`` and return the class and int tables."""
    gold_df = load_split(split, config_path)
    predictions = discover_predictions(predictions_dir(split, config_path), split)
    class_rows, int_rows = collect_scores(predictions, gold_df)
    if class_rows.empty:
        raise ValueError(f"No valid prediction files found for split {split!r}")
    return {
        "classes": class_table(class_rows, load_split("train", config_path), gold_df),
        "int": int_table(int_rows),
    }


def section_markdown(tables: dict[str, pd.DataFrame], source: str) -> str:
    """Render the three tables of one source as a markdown section."""
    classes = tables["classes"][tables["classes"]["source"] == source].drop(columns="source")
    ints = tables["int"][tables["int"]["source"] == source].drop(columns="source")
    gold_int = ints[ints["direction"] == "gold_int"].drop(columns="direction")
    pred_int = ints[ints["direction"] == "pred_int"].drop(columns="direction")
    n_int = int(classes.loc[classes["label"] == RARE_LABEL, "test_n"].iloc[0])
    title = "All sources" if source == ALL_SOURCES else source
    return "\n\n".join([
        f"## {title}",
        "### Per-class recall and F1 next to label frequency",
        to_markdown(classes, {"train_pct": "train %"}, {"train_pct": ".2f"}),
        f"### Gold int pairs (n={n_int}): predicted label, mean count over seeds",
        to_markdown(gold_int.drop(columns="total"), formats=COUNT_FORMATS),
        "### Pairs predicted as int: gold label, mean count over seeds",
        to_markdown(pred_int, formats=COUNT_FORMATS),
    ])


def headline_markdown(tables: dict[str, pd.DataFrame]) -> str:
    """Render int recall and F1 for every method and source in one table, the report's main answer."""
    classes = tables["classes"]
    rows = classes[classes["label"] == RARE_LABEL]
    columns = ["source", *KEYS, "test_n", "recall_mean", "recall_std", "f1_mean", "f1_std", "n_seeds"]
    return f"## int at a glance\n\n{to_markdown(rows[columns], {'test_n': 'test int n'})}"


def rare_class_markdown(tables: dict[str, pd.DataFrame], split: str) -> str:
    """Render the full rare-class report, all sources first, then each source."""
    sources = list(dict.fromkeys(tables["classes"]["source"]))
    intro = (
        f"# Rare-class analysis ({split})\n\n"
        "Recall and F1 are the mean ± std over seeds (`-` for a single seed). "
        "Train counts come from the train split. "
        "In the int tables, the diagonal cell (`int`) is the number of correct int predictions."
    )
    sections = [section_markdown(tables, source) for source in sources]
    return "\n\n".join([intro, headline_markdown(tables), *sections]) + "\n"


def run_rare_class(split: str = "test", config_path: str | Path | None = None) -> Path:
    """Build the rare-class tables and write results/rare_class.md; return its path.

    Dev results get a _dev suffix so they never overwrite the test report.
    """
    results_dir = Path(load_config(config_path)["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if split == "test" else f"_{split}"
    path = results_dir / f"rare_class{suffix}.md"
    path.write_text(rare_class_markdown(build_rare_class(split, config_path), split), encoding="utf-8")
    return path
