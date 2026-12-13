"""Tests for figure helpers: seed choice, fixed series styles, and that each figure renders."""

import numpy as np
import pandas as pd

from druglink.analysis.plots import (
    BASELINE_COLORS,
    METHOD_COLORS,
    choose_seed,
    plot_confusion,
    plot_f1_vs_cost,
    plot_f1_vs_frequency,
    plot_per_class_f1,
    save_figure,
    series_styles,
)
from druglink.labels import LABELS, POSITIVE_LABELS

KEYS = [("pubmedbert", "finetune"), ("baseline", "random"), ("llama3-8b", "zeroshot")]


def seed_summary() -> pd.DataFrame:
    """Build a two-method seed summary: one with three seeds (std known), one with a single seed."""
    rows = []
    for (method, setting), std in [(("pubmedbert", "finetune"), 0.02), (("llama3-8b", "zeroshot"), np.nan)]:
        row = {"method": method, "setting": setting, "n_seeds": 1 if np.isnan(std) else 3,
               "micro_f1_mean": 0.8, "micro_f1_std": std}
        for label in POSITIVE_LABELS:
            row[f"f1_{label}_mean"], row[f"f1_{label}_std"] = 0.5, std
        rows.append(row)
    return pd.DataFrame(rows)


def test_choose_seed_prefers_best_dev_score() -> None:
    assert choose_seed([1, 2, 3], {1: 0.80, 2: 0.85, 3: 0.82}) == (2, "best dev micro-F1")


def test_choose_seed_ignores_dev_seeds_without_test_files() -> None:
    assert choose_seed([1, 2], {2: 0.70, 9: 0.99})[0] == 2


def test_choose_seed_falls_back_to_seed_one_then_lowest() -> None:
    assert choose_seed([3, 1, 2], {}) == (1, "no dev predictions")
    assert choose_seed([4, 5], {})[0] == 4
    assert choose_seed([42], {42: 0.1}) == (42, "only seed")


def test_series_styles_are_stable_and_gray_for_baselines() -> None:
    styles = series_styles(KEYS)
    assert styles == series_styles(list(reversed(KEYS)))
    assert styles[("baseline", "random")]["color"] == BASELINE_COLORS[0]
    assert styles[("llama3-8b", "zeroshot")]["color"] == METHOD_COLORS[0]
    assert styles[("pubmedbert", "finetune")]["color"] == METHOD_COLORS[1]
    assert len({style["marker"] for style in styles.values()}) == len(KEYS)


def test_confusion_figure_uses_label_order_and_writes_png(tmp_path) -> None:
    gold = pd.Series(list(LABELS) * 2)
    fig = plot_confusion(gold, gold, "test title")
    count_ax, norm_ax = (ax for ax in fig.axes if ax.get_xlabel() == "Predicted label")
    for ax in (count_ax, norm_ax):
        assert [t.get_text() for t in ax.get_xticklabels()] == list(LABELS)
        assert ax.get_ylabel() == "Gold label"
    # Raw counts on the left, shares of each gold row on the right.
    assert count_ax.texts[0].get_text() == "2"
    assert norm_ax.texts[0].get_text() == "1.00"
    path = save_figure(fig, tmp_path / "figures" / "confusion.png")
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_summary_figures_label_every_axis() -> None:
    summary = seed_summary()
    styles = series_styles(list(zip(summary["method"], summary["setting"])))
    train_counts = pd.Series({"mechanism": 1187, "effect": 1518, "advise": 743, "int": 171})
    cost = summary.assign(gpu_hours=[0.5, 0.7])
    for fig in (plot_per_class_f1(summary, styles),
                plot_f1_vs_frequency(summary, train_counts, styles),
                plot_f1_vs_cost(cost, styles)):
        ax = fig.axes[0]
        assert ax.get_xlabel() and ax.get_ylabel()
        assert len(ax.get_legend().get_texts()) == 2
