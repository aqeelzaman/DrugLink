"""Descriptive statistics and the label-distribution figure for the pair data."""

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullLocator

from druglink.labels import LABELS

SPLIT_ORDER: tuple[str, ...] = ("train", "dev", "test")
# Categorical slots 1-3 of the validated default palette, in fixed order.
SPLIT_COLORS: dict[str, str] = {"train": "#2a78d6", "dev": "#eb6834", "test": "#1baf7a"}
TEXT_COLOR = "#52514e"
GRID_COLOR = "#e4e3df"


def label_distribution(records: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Count labels within each group of ``by`` columns, with percentages of the group.

    Returns one row per group and label, with columns ``n`` and ``pct``.
    """
    counts = records.groupby(by)["label"].value_counts().rename("n").reset_index()
    counts["pct"] = 100 * counts["n"] / counts.groupby(by)["n"].transform("sum")
    counts["label"] = pd.Categorical(counts["label"], categories=LABELS, ordered=True)
    return counts.sort_values([*by, "label"], key=_split_key, ignore_index=True)


def _split_key(column: pd.Series) -> pd.Series:
    """Sort key that orders splits as train, dev, test and leaves other columns alone."""
    if column.name == "split":
        return column.map({name: i for i, name in enumerate(SPLIT_ORDER)})
    return column


def wide_label_table(distribution: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Pivot a label distribution to one row per label and 'count (pct%)' cells per group."""
    cells = distribution.assign(
        cell=distribution["n"].map("{:,}".format) + " (" + distribution["pct"].map("{:.1f}".format) + "%)"
    )
    table = cells.pivot_table(index="label", columns=by, values="cell", aggfunc="first", observed=False)
    # pivot_table sorts columns alphabetically; restore train, dev, test order.
    table = table[sorted(table.columns, key=_split_column_rank)]
    # Keep every label as a row, even one that never occurs, so tables line up across reports.
    table = table.reindex(list(LABELS))
    table.columns = [" / ".join(col) if isinstance(col, tuple) else col for col in table.columns]
    totals = distribution.groupby(by, sort=False)["n"].sum()
    totals.index = [" / ".join(i) if isinstance(i, tuple) else i for i in totals.index]
    table.loc["total"] = totals.map("{:,}".format)
    return table.fillna("0 (0.0%)")


def _split_column_rank(column: str | tuple[str, ...]) -> tuple:
    """Rank a pivoted column by split order first, then by the remaining keys."""
    parts = column if isinstance(column, tuple) else (column,)
    return (SPLIT_ORDER.index(parts[0]), *parts[1:])


def pairs_per_sentence(records: pd.DataFrame) -> pd.DataFrame:
    """Summarize how many pairs each sentence contributes, per split.

    Only sentences with at least one pair appear in the pair files, so the minimum is 1.
    """
    per_sentence = records.groupby(["split", "sent_id"]).size().rename("pairs").reset_index()
    return _describe(per_sentence, "pairs", "sentences")


def sentence_length(records: pd.DataFrame) -> pd.DataFrame:
    """Summarize sentence length in whitespace tokens, counting each sentence once per split."""
    sentences = records.drop_duplicates(["split", "sent_id"])
    lengths = sentences.assign(tokens=sentences["sentence"].str.split().str.len())
    return _describe(lengths, "tokens", "sentences")


def _describe(table: pd.DataFrame, value: str, count_name: str) -> pd.DataFrame:
    """Return count, mean, median, 95th percentile, and max of ``value`` per split."""
    grouped = table.groupby("split")[value]
    summary = pd.DataFrame(
        {
            count_name: grouped.size(),
            "mean": grouped.mean().round(1),
            "median": grouped.median(),
            "p95": grouped.quantile(0.95),
            "max": grouped.max(),
        }
    )
    return summary.reindex([s for s in SPLIT_ORDER if s in summary.index])


def format_stats(records: pd.DataFrame) -> str:
    """Render all data statistics as one markdown report."""
    by_split = wide_label_table(label_distribution(records, ["split"]), ["split"])
    by_source = wide_label_table(label_distribution(records, ["split", "source"]), ["split", "source"])
    sections = [
        "# Data statistics",
        "Counts are pairs; percentages are within each column.",
        f"## Labels per split\n\n{by_split.to_markdown()}",
        f"## Labels per split and source\n\n{by_source.to_markdown()}",
        (
            "## Pairs per sentence\n\nOnly sentences with at least one pair are counted.\n\n"
            f"{pairs_per_sentence(records).to_markdown()}"
        ),
        f"## Sentence length (whitespace tokens)\n\n{sentence_length(records).to_markdown()}",
    ]
    return "\n\n".join(sections) + "\n"


def plot_label_distribution(records: pd.DataFrame, path: str | Path) -> None:
    """Save a grouped bar chart of label counts by split, on a log y-axis so ``int`` is visible."""
    counts = records.groupby(["label", "split"]).size().unstack("split")
    counts = counts.reindex(index=list(LABELS), columns=list(SPLIT_ORDER)).fillna(0)

    # Figure without pyplot needs no display backend and leaves no global state behind.
    fig = Figure(figsize=(8, 4.5), dpi=200)
    ax = fig.subplots()
    width = 0.24
    for i, split in enumerate(SPLIT_ORDER):
        positions = [x + (i - 1) * (width + 0.02) for x in range(len(LABELS))]
        bars = ax.bar(positions, counts[split], width=width, color=SPLIT_COLORS[split], label=split)
        # Label only the rare class so the point of the figure is readable without a lookup.
        int_bar = bars[list(LABELS).index("int")]
        ax.annotate(
            f"{int(int_bar.get_height())}",
            (int_bar.get_x() + int_bar.get_width() / 2, int_bar.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT_COLOR,
        )

    ax.set_yscale("log")
    # Start at 1 so bar heights compare from the same floor, and leave headroom for labels.
    ax.set_ylim(1, counts.to_numpy().max() * 2)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_ylabel("Pairs (log scale)", color=TEXT_COLOR)
    ax.set_title("Label distribution by split", loc="left", fontsize=12, pad=28)
    ax.tick_params(colors=TEXT_COLOR, length=0)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
