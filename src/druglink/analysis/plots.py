"""Figures for the report: confusion matrices, per-class F1, F1 vs label frequency, F1 vs cost.

Figures are drawn on matplotlib Figure objects directly, without pyplot, so they render
the same way on a headless machine and leave no global state behind.
"""

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from sklearn.metrics import ConfusionMatrixDisplay

from druglink.analysis.rare_class import ALL_SOURCES, label_frequency
from druglink.config import load_config
from druglink.data.loaders import load_split
from druglink.eval.aggregate import aggregate_seeds, discover_predictions, score_all
from druglink.eval.cost import load_runs
from druglink.eval.metrics import align
from druglink.eval.predictions import predictions_dir, read_predictions
from druglink.eval.tables import cost_table, main_table
from druglink.labels import LABELS, POSITIVE_LABELS
from druglink.logging_utils import get_logger

logger = get_logger(__name__)

DPI = 200
BASELINE_METHOD = "baseline"
# Validated categorical palette, used in this fixed order. The first three pass the
# colorblind checks for every pair; each method also gets its own marker, so color
# is never the only cue.
METHOD_COLORS: tuple[str, ...] = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647",
)
# Baselines are reference points, so they get grays and stay visually behind the real methods.
BASELINE_COLORS: tuple[str, ...] = ("#4d4d4d", "#808080", "#b3b3b3")
LOG_TICKS: tuple[int, ...] = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
MARKERS: tuple[str, ...] = ("o", "s", "D", "^", "v", "P", "X", "*", "h", "<", ">")
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
STYLE: dict[str, Any] = {
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "text.color": TEXT_COLOR,
    "axes.labelcolor": TEXT_COLOR,
    "axes.edgecolor": MUTED_COLOR,
    "xtick.color": MUTED_COLOR,
    "ytick.color": MUTED_COLOR,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
}

Key = tuple[str, str]


def series_styles(keys: list[Key]) -> dict[Key, dict[str, str]]:
    """Give each (method, setting) a fixed color, marker, and legend label.

    Styles depend only on the sorted list of keys, so a method looks the same in every figure.
    """
    styles, n_methods, n_baselines = {}, 0, 0
    for index, (method, setting) in enumerate(sorted(keys)):
        if method == BASELINE_METHOD:
            color = BASELINE_COLORS[n_baselines % len(BASELINE_COLORS)]
            n_baselines += 1
        else:
            color = METHOD_COLORS[n_methods % len(METHOD_COLORS)]
            n_methods += 1
        styles[(method, setting)] = {
            "color": color, "marker": MARKERS[index % len(MARKERS)], "label": f"{method} {setting}",
        }
    return styles


def choose_seed(seeds: list[int], dev_f1: dict[int, float]) -> tuple[int, str]:
    """Pick the seed to show in a confusion matrix and say why it was picked.

    One seed: that seed. Several: the best dev micro-F1 among seeds with test files, or
    seed 1 when there are no dev scores (the lowest seed if seed 1 is missing).
    """
    if len(seeds) == 1:
        return seeds[0], "only seed"
    scored = {seed: f1 for seed, f1 in dev_f1.items() if seed in seeds}
    if scored:
        return max(sorted(scored), key=scored.get), "best dev micro-F1"
    return (1 if 1 in seeds else min(seeds)), "no dev predictions"


def plot_confusion(gold: pd.Series, pred: pd.Series, title: str) -> Figure:
    """Draw raw counts (left) and the row-normalized matrix (right), both in LABELS order.

    Counts use a log color scale because ``none`` dwarfs every other cell; the normalized
    panel uses a fixed 0-1 scale so the matrices of different methods are comparable.
    """
    fig = Figure(figsize=(12, 5), layout="constrained")
    count_ax, norm_ax = fig.subplots(1, 2)
    counts = ConfusionMatrixDisplay.from_predictions(
        gold, pred, labels=list(LABELS), values_format="d", cmap="Blues", ax=count_ax,
        colorbar=True, im_kw={"norm": LogNorm(vmin=1, vmax=max(len(gold), 2))},
    )
    readable_text(counts)
    normalized = ConfusionMatrixDisplay.from_predictions(
        gold, pred, labels=list(LABELS), normalize="true", values_format=".2f",
        cmap="Blues", ax=norm_ax, colorbar=True,
    )
    normalized.im_.set_clim(0, 1)
    readable_text(normalized)
    for ax, panel in ((count_ax, "Counts (log color scale)"), (norm_ax, "Share of each gold row")):
        ax.grid(False)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Gold label")
        ax.set_title(panel)
    fig.suptitle(title)
    return fig


def readable_text(display: ConfusionMatrixDisplay) -> None:
    """Color each cell's number white on dark cells and dark on light ones.

    sklearn picks text colors on a linear scale, which is wrong once the image uses a log norm.
    """
    image = display.im_
    for (row, col), text in np.ndenumerate(display.text_):
        shade = image.norm(display.confusion_matrix[row, col])
        text.set_color("white" if np.ma.filled(shade, 0) > 0.6 else TEXT_COLOR)


def plot_per_class_f1(seed_summary: pd.DataFrame, styles: dict[Key, dict[str, str]]) -> Figure:
    """Draw grouped bars of F1 per positive class, one bar per method, std over seeds as error bars."""
    fig = Figure(figsize=(9, 4.5), layout="constrained")
    ax = fig.add_subplot()
    rows = list(seed_summary.itertuples(index=False))
    width = 0.8 / max(len(rows), 1)
    positions = np.arange(len(POSITIVE_LABELS))
    for index, row in enumerate(rows):
        style = styles[(row.method, row.setting)]
        means = [getattr(row, f"f1_{label}_mean") for label in POSITIVE_LABELS]
        stds = [getattr(row, f"f1_{label}_std") for label in POSITIVE_LABELS]
        offset = (index - (len(rows) - 1) / 2) * width
        # A white edge leaves a thin gap between neighboring bars.
        ax.bar(positions + offset, means, width, color=style["color"], label=style["label"],
               edgecolor="white", linewidth=1)
        if not all(np.isnan(stds)):
            ax.errorbar(positions + offset, means, yerr=np.nan_to_num(stds), fmt="none",
                        ecolor=TEXT_COLOR, elinewidth=1, capsize=3)
    ax.set_xticks(positions, list(POSITIVE_LABELS))
    ax.set_xlabel("Interaction class")
    ax.set_ylabel("F1 (mean over seeds)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return fig


def plot_f1_vs_frequency(
    seed_summary: pd.DataFrame, train_counts: pd.Series, styles: dict[Key, dict[str, str]]
) -> Figure:
    """Draw per-class F1 against the class's train count on a log x axis, one marker per method."""
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.add_subplot()
    rows = list(seed_summary.itertuples(index=False))
    counts = np.array([train_counts[label] for label in POSITIVE_LABELS], dtype=float)
    for index, row in enumerate(rows):
        style = styles[(row.method, row.setting)]
        # A small multiplicative shift keeps methods at the same class from hiding each other.
        shift = 1 + 0.04 * (index - (len(rows) - 1) / 2)
        f1 = [getattr(row, f"f1_{label}_mean") for label in POSITIVE_LABELS]
        ax.scatter(counts * shift, f1, s=64, color=style["color"], marker=style["marker"],
                   label=style["label"], edgecolors="white", linewidths=1, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(counts.min() / 1.6, counts.max() * 1.6)
    # Plain numbers at round values read better than the default 10^n minor labels.
    ax.xaxis.set_major_locator(FixedLocator(LOG_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-0.02, 1.15)
    ax.set_yticks(np.linspace(0, 1, 6))
    # Class names run vertically along each class's train count; the counts are close
    # on a log axis, so horizontal tick labels would overlap.
    for label, count in zip(POSITIVE_LABELS, counts):
        ax.axvline(count, color="#d0d0d0", linewidth=0.8, zorder=1)
        ax.text(count, 1.13, f"{label} ({int(count)})", rotation=90, ha="right", va="top",
                fontsize=10, color=MUTED_COLOR)
    ax.set_xlabel("Train pairs per class (log scale)")
    ax.set_ylabel("Test F1 (mean over seeds)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return fig


def plot_f1_vs_cost(table: pd.DataFrame, styles: dict[Key, dict[str, str]]) -> Figure:
    """Draw micro-F1 against GPU hours, one point per method/setting with std over seeds."""
    fig = Figure(figsize=(8, 4.5), layout="constrained")
    ax = fig.add_subplot()
    for row in table.itertuples(index=False):
        style = styles[(row.method, row.setting)]
        if not np.isnan(row.micro_f1_std):
            ax.errorbar(row.gpu_hours, row.micro_f1_mean, yerr=row.micro_f1_std, fmt="none",
                        ecolor=TEXT_COLOR, elinewidth=1, capsize=3, zorder=2)
        ax.scatter(row.gpu_hours, row.micro_f1_mean, s=64, color=style["color"],
                   marker=style["marker"], edgecolors="white", linewidths=1,
                   label=style["label"], zorder=3)
    # Leave room left of zero so points with no GPU time are not cut by the axis.
    x_max = max(float(table["gpu_hours"].max()), 0.01)
    ax.set_xlim(-0.04 * x_max, 1.08 * x_max)
    ax.set_xlabel("GPU hours (train + inference, mean over seeds)")
    ax.set_ylabel("Test micro-F1")
    ax.set_ylim(-0.02, 1)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    return fig


def save_figure(fig: Figure, path: Path) -> Path:
    """Save a figure as a PNG at the report resolution and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, facecolor="white")
    return path


def dev_micro_f1(config_path: str | Path | None) -> pd.DataFrame:
    """Score every dev prediction file; return method, setting, seed, micro_f1 (empty if none)."""
    dev_files = discover_predictions(predictions_dir("dev", config_path), "dev")
    if dev_files.empty:
        return pd.DataFrame(columns=["method", "setting", "seed", "micro_f1"])
    return score_all(dev_files, load_split("dev", config_path))


def confusion_figures(
    predictions: pd.DataFrame, gold_df: pd.DataFrame, dev_scores: pd.DataFrame, out_dir: Path
) -> list[Path]:
    """Save one confusion matrix per (method, setting), using the seed picked by choose_seed."""
    paths = []
    for (method, setting), files in predictions.groupby(["method", "setting"], sort=True):
        dev = dev_scores[(dev_scores["method"] == method) & (dev_scores["setting"] == setting)]
        seed, reason = choose_seed(sorted(files["seed"]), dict(zip(dev["seed"], dev["micro_f1"])))
        path = files.loc[files["seed"] == seed, "path"].iloc[0]
        gold, pred = align(gold_df, read_predictions(path))
        fig = plot_confusion(gold, pred, f"{method} {setting}, seed {seed} ({reason})")
        paths.append(save_figure(fig, out_dir / f"confusion_{method}_{setting}.png"))
    return paths


def make_figures(config_path: str | Path | None = None) -> list[Path]:
    """Build every figure from the test predictions and write them to reports/figures/."""
    config = load_config(config_path)
    out_dir = Path(config["paths"]["figures_dir"])
    gold_df = load_split("test", config_path)
    predictions = discover_predictions(predictions_dir("test", config_path), "test")
    scores = score_all(predictions, gold_df)
    if scores.empty:
        raise ValueError("No valid test prediction files to plot")
    # Only files that passed validation are plotted.
    predictions = predictions.merge(scores[["method", "setting", "seed"]])
    seed_summary = aggregate_seeds(scores)
    runs = load_runs(config["paths"]["runs_dir"])
    table = main_table(seed_summary, cost_table(runs[runs["split"] == "test"], config))
    missing_cost = table["gpu_hours"].isna()
    if missing_cost.any():
        logger.warning("No run metadata, left out of f1_vs_cost: %s",
                       ", ".join(table.loc[missing_cost, "method"] + " " + table.loc[missing_cost, "setting"]))
    freq = label_frequency(load_split("train", config_path), "train")
    train_counts = freq[freq["source"] == ALL_SOURCES].set_index("label")["train_n"]
    styles = series_styles(list(zip(seed_summary["method"], seed_summary["setting"])))

    with matplotlib.rc_context(STYLE):
        paths = confusion_figures(predictions, gold_df, dev_micro_f1(config_path), out_dir)
        paths += [
            save_figure(plot_per_class_f1(seed_summary, styles), out_dir / "per_class_f1.png"),
            save_figure(plot_f1_vs_frequency(seed_summary, train_counts, styles),
                        out_dir / "f1_vs_frequency.png"),
            save_figure(plot_f1_vs_cost(table[~missing_cost], styles), out_dir / "f1_vs_cost.png"),
        ]
    return paths
