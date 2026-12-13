"""Build the final comparison tables: main scores, detection and typing, per-class and per-source
scores, micro-F1 confidence intervals, significance tests, and cost.

Each table is kept numeric for the CSV files and turned into readable strings for markdown.
A missing value, such as the std of a single-seed method, is shown as "-".
"""

from pathlib import Path
from typing import Any

import pandas as pd

from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.eval.aggregate import aggregate_seeds, discover_predictions, score_all
from druglink.eval.bootstrap import bootstrap_tables
from druglink.eval.cost import COST_COLUMNS, add_cost, aggregate_cost, load_runs
from druglink.eval.predictions import predictions_dir
from druglink.eval.significance import ALPHA, compare_all, summarize_comparisons
from druglink.eval.sources import score_by_source, source_table
from druglink.labels import POSITIVE_LABELS

MISSING = "-"
KEYS: list[str] = ["method", "setting"]
MAIN_METRICS: tuple[str, ...] = ("micro_precision", "micro_recall", "micro_f1", "macro_f1", "mcc")
# Detection asks "does the pair interact?"; type accuracy scores the type of pairs found by both.
DETECTION_METRICS: tuple[str, ...] = (
    "detection_precision", "detection_recall", "detection_f1", "type_accuracy", "micro_f1",
)
P_VALUE_COLUMNS: tuple[str, ...] = ("p_value", "p_holm", "max_p_holm")


def format_number(value: Any, fmt: str = ".4f") -> str:
    """Format a number, or return "-" when it is missing."""
    return MISSING if pd.isna(value) else format(value, fmt)


def format_mean_std(mean: float, std: float) -> str:
    """Return "mean ± std", with "-" for a missing std (a single seed)."""
    return f"{format_number(mean)} ± {format_number(std)}"


def display_table(
    table: pd.DataFrame, rename: dict[str, str] | None = None, formats: dict[str, str] | None = None
) -> pd.DataFrame:
    """Turn a numeric table into strings: merge X_mean and X_std into "X", format floats.

    P-value columns use 3 significant digits so very small values stay readable.
    ``formats`` maps a column name to its own float format, overriding the default.
    """
    formats = formats or {}
    shown = pd.DataFrame(index=table.index)
    for column in table.columns:
        if column.endswith("_std") and f"{column[:-4]}_mean" in table.columns:
            continue
        if column.endswith("_mean") and f"{column[:-5]}_std" in table.columns:
            base = column[:-5]
            shown[base] = [format_mean_std(m, s) for m, s in zip(table[column], table[f"{base}_std"])]
        elif pd.api.types.is_float_dtype(table[column]):
            fmt = formats.get(column, ".3g" if column in P_VALUE_COLUMNS else ".4f")
            shown[column] = table[column].map(lambda v, f=fmt: format_number(v, f))
        else:
            shown[column] = table[column].map(lambda v: MISSING if pd.isna(v) else v)
    return shown.rename(columns=rename or {})


def to_markdown(
    table: pd.DataFrame, rename: dict[str, str] | None = None, formats: dict[str, str] | None = None
) -> str:
    """Render a numeric table as markdown, with numbers right-aligned and text left-aligned."""
    align = tuple(
        "right" if pd.api.types.is_numeric_dtype(table[c]) and not c.endswith("_std") else "left"
        for c in table.columns
        if not (c.endswith("_std") and f"{c[:-4]}_mean" in table.columns)
    )
    # Number parsing is off so tabulate keeps the strings exactly as formatted.
    return display_table(table, rename, formats).to_markdown(
        index=False, disable_numparse=True, colalign=align
    )


def main_table(seed_summary: pd.DataFrame, cost_summary: pd.DataFrame) -> pd.DataFrame:
    """Return micro P/R/F1, macro F1, and MCC (mean and std over seeds) with GPU hours and cost."""
    stats = [f"{m}_{s}" for m in MAIN_METRICS for s in ("mean", "std")]
    table = seed_summary[[*KEYS, *stats, "n_seeds"]]
    cost = cost_summary[[*KEYS, "gpu_hours", "cost_usd"]]
    # A left join keeps methods whose run metadata is missing; their cost shows as "-".
    merged = table.merge(cost, on=KEYS, how="left")
    return merged.astype({"gpu_hours": float, "cost_usd": float})


def detection_table(seed_summary: pd.DataFrame) -> pd.DataFrame:
    """Return detection P/R/F1, type accuracy on detected pairs, and micro-F1 (mean and std)."""
    stats = [f"{m}_{s}" for m in DETECTION_METRICS for s in ("mean", "std")]
    return seed_summary[[*KEYS, *stats, "n_seeds"]]


def per_class_table(seed_summary: pd.DataFrame) -> pd.DataFrame:
    """Return the F1 of each positive label (mean and std over seeds)."""
    stats = [f"f1_{label}_{s}" for label in POSITIVE_LABELS for s in ("mean", "std")]
    return seed_summary[[*KEYS, *stats, "n_seeds"]]


def per_class_headers(gold_df: pd.DataFrame) -> dict[str, str]:
    """Map each f1_<label> column to a header with the label's gold support."""
    support = gold_df["label"].value_counts()
    return {f"f1_{label}": f"{label} (n={int(support.get(label, 0))})" for label in POSITIVE_LABELS}


def significance_table(results: pd.DataFrame) -> pd.DataFrame:
    """Return one row per comparison with a significance flag after Holm correction."""
    if results.empty:
        return results
    return results.assign(significant_holm=results["p_holm"] < ALPHA)


def cost_table(runs: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Return time, GPU hours, cost, and inference speed averaged over seeds."""
    if runs.empty:
        return pd.DataFrame(columns=[*KEYS, *COST_COLUMNS, "n_runs", "hardware"])
    return aggregate_cost(add_cost(runs, config))


def build_tables(split: str, config_path: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Score every prediction file for ``split`` and return all numeric tables by name."""
    config = load_config(config_path)
    gold_df = load_split(split, config_path)
    predictions = discover_predictions(predictions_dir(split, config_path), split)
    seed_summary = aggregate_seeds(score_all(predictions, gold_df))
    runs = load_runs(config["paths"]["runs_dir"])
    cost = cost_table(runs[runs["split"] == split], config)
    results = compare_all(predictions, gold_df)
    boot = bootstrap_tables(predictions, gold_df, config)
    f1_tests = boot["significance_f1"]
    return {
        "main_table": main_table(seed_summary, cost),
        "detection": detection_table(seed_summary),
        "per_class": per_class_table(seed_summary),
        "per_source": source_table(score_by_source(predictions, gold_df), gold_df),
        "f1_ci": boot["f1_ci"],
        "significance": significance_table(results),
        "significance_summary": summarize_comparisons(results) if not results.empty else results,
        "significance_f1": significance_table(f1_tests),
        "significance_f1_summary": summarize_comparisons(f1_tests) if not f1_tests.empty else f1_tests,
        "cost": cost,
    }


def write_tables(
    tables: dict[str, pd.DataFrame], gold_df: pd.DataFrame, out_dir: str | Path, suffix: str = ""
) -> dict[str, str]:
    """Write each table as CSV (numeric) and markdown (formatted); return the markdown by name."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {"per_class": per_class_headers(gold_df)}
    markdown = {}
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}{suffix}.csv", index=False)
        text = to_markdown(table, headers.get(name))
        (out_dir / f"{name}{suffix}.md").write_text(text + "\n", encoding="utf-8")
        markdown[name] = text
    return markdown
