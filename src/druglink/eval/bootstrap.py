"""Bootstrap confidence intervals for micro-F1 and a paired bootstrap test on micro-F1 differences.

McNemar's test compares 5-way correctness, which is dominated by the many ``none`` pairs.
These tests work on micro-F1 over the interaction labels, the headline metric, instead.

Micro-F1 over the positive labels equals 2 * TP / (predicted positives + gold positives),
so each resample only needs three weighted sums. Every file is scored on the same resamples,
which makes the differences between files paired.
"""

from typing import Any

import numpy as np
import pandas as pd

from druglink.eval.metrics import align
from druglink.eval.significance import add_holm, file_pairs, load_valid_predictions, pair_keys
from druglink.labels import NEGATIVE_LABEL

# Resamples are drawn in chunks so the weight matrix stays small in memory.
CHUNK_SIZE = 500


def pair_counts(gold: pd.Series, pred: pd.Series) -> np.ndarray:
    """Return, per pair, whether it is a true positive and whether it is a predicted positive."""
    pred_pos = (pred != NEGATIVE_LABEL).to_numpy()
    true_pos = pred_pos & (gold == pred).to_numpy()
    return np.column_stack([true_pos, pred_pos]).astype(float)


def micro_f1_from_counts(true_pos: np.ndarray, pred_pos: np.ndarray, gold_pos: np.ndarray) -> np.ndarray:
    """Return micro-F1 from summed counts; 0 where there are no positives at all."""
    denominator = pred_pos + gold_pos
    return np.divide(2 * true_pos, denominator, out=np.zeros_like(denominator), where=denominator > 0)


def bootstrap_f1(
    gold: pd.Series, preds: dict[str, pd.Series], n_resamples: int, seed: int
) -> pd.DataFrame:
    """Return micro-F1 on each bootstrap resample, one column per prediction, shared resamples."""
    n = len(gold)
    gold_pos = (gold != NEGATIVE_LABEL).to_numpy(dtype=float)
    counts = np.hstack([pair_counts(gold, pred) for pred in preds.values()])
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, n_resamples, CHUNK_SIZE):
        size = min(CHUNK_SIZE, n_resamples - start)
        # Each row counts how often each pair is drawn in one resample of size n.
        weights = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)
        sums = weights @ counts
        samples.append(micro_f1_from_counts(sums[:, 0::2], sums[:, 1::2], (weights @ gold_pos)[:, None]))
    return pd.DataFrame(np.vstack(samples), columns=list(preds))


def percentile_interval(values: pd.Series, level: float) -> tuple[float, float]:
    """Return the two-sided percentile interval holding ``level`` of the values."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def paired_p_value(diffs: pd.Series, observed: float) -> float:
    """Return the two-sided paired bootstrap p-value for an observed difference.

    The resampled differences are centered on the observed one to approximate the null
    distribution, and the +1 terms keep the p-value above zero for a finite number of resamples.
    """
    extreme = int((np.abs(diffs - observed) >= abs(observed)).sum())
    return (extreme + 1) / (len(diffs) + 1)


def observed_f1(gold: pd.Series, pred: pd.Series) -> float:
    """Return micro-F1 on the full set, computed with the same formula as the resamples."""
    counts = pair_counts(gold, pred).sum(axis=0)
    gold_pos = float((gold != NEGATIVE_LABEL).sum())
    return float(micro_f1_from_counts(counts[:1], counts[1:], np.array([gold_pos]))[0])


def load_aligned(predictions: pd.DataFrame, gold_df: pd.DataFrame) -> tuple[pd.Series, dict[str, pd.Series]]:
    """Return the gold labels and every valid file's predictions, aligned by pair_id."""
    valid = load_valid_predictions(predictions, gold_df)
    preds = {path: align(gold_df, table)[1] for path, table in valid.items()}
    return gold_df["label"].reset_index(drop=True), preds


def bootstrap_settings(config: dict[str, Any]) -> tuple[int, float, int]:
    """Return the number of resamples, the confidence level, and the seed from the config."""
    settings = config["bootstrap"]
    return int(settings["n_resamples"]), float(settings["ci_level"]), int(config["seed"])


def bootstrap_tables(
    predictions: pd.DataFrame, gold_df: pd.DataFrame, config: dict[str, Any]
) -> dict[str, pd.DataFrame]:
    """Return the micro-F1 confidence interval of every file and the paired test for every pair.

    Pairs are formed as in McNemar's test (seed by seed), and Holm correction is applied
    across all pairs together.
    """
    n_resamples, level, seed = bootstrap_settings(config)
    gold, preds = load_aligned(predictions, gold_df)
    if not preds:
        return {"f1_ci": pd.DataFrame(), "significance_f1": pd.DataFrame()}
    samples = bootstrap_f1(gold, preds, n_resamples, seed)
    observed = {path: observed_f1(gold, pred) for path, pred in preds.items()}

    ci_rows = []
    for file in predictions[predictions["path"].isin(list(preds))].itertuples(index=False):
        low, high = percentile_interval(samples[file.path], level)
        ci_rows.append({"method": file.method, "setting": file.setting, "seed": file.seed,
                        "micro_f1": observed[file.path], "ci_low": low, "ci_high": high})

    test_rows = []
    for file_a, file_b in file_pairs(predictions, preds):
        diff = observed[file_a.path] - observed[file_b.path]
        diffs = samples[file_a.path] - samples[file_b.path]
        low, high = percentile_interval(diffs, level)
        test_rows.append({**pair_keys(file_a, file_b), "f1_a": observed[file_a.path],
                          "f1_b": observed[file_b.path], "f1_diff": diff, "diff_ci_low": low,
                          "diff_ci_high": high, "p_value": paired_p_value(diffs, diff)})
    return {"f1_ci": pd.DataFrame(ci_rows), "significance_f1": add_holm(pd.DataFrame(test_rows))}

