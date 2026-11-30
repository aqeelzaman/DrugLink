"""McNemar's test between prediction files, with Holm correction across all comparisons."""

from itertools import combinations, product

import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

from druglink.eval.metrics import align
from druglink.eval.predictions import read_predictions
from druglink.eval.validate import check_predictions
from druglink.logging_utils import get_logger

logger = get_logger(__name__)

# Below this many disagreements the chi-square approximation is poor, so the exact test is used.
EXACT_THRESHOLD = 25
ALPHA = 0.05


def correctness(gold_df: pd.DataFrame, preds: pd.DataFrame) -> pd.Series:
    """Return a boolean Series indexed by pair_id: True where the 5-way prediction is correct."""
    gold, pred = align(gold_df, preds)
    return pd.Series((gold == pred).to_numpy(), index=gold_df["pair_id"].to_numpy(), name="correct")


def mcnemar_test(
    gold_df: pd.DataFrame, preds_a: pd.DataFrame, preds_b: pd.DataFrame
) -> dict[str, float | int | str]:
    """Run McNemar's test on the correct/incorrect table of two prediction tables."""
    return mcnemar_from_correctness(correctness(gold_df, preds_a), correctness(gold_df, preds_b))


def mcnemar_from_correctness(
    correct_a: pd.Series, correct_b: pd.Series
) -> dict[str, float | int | str]:
    """Run McNemar's test on two correctness Series that share the same pair_id index."""
    correct_b = correct_b.reindex(correct_a.index)
    both = int((correct_a & correct_b).sum())
    a_only = int((correct_a & ~correct_b).sum())
    b_only = int((~correct_a & correct_b).sum())
    neither = int((~correct_a & ~correct_b).sum())
    exact = a_only + b_only < EXACT_THRESHOLD
    result = mcnemar([[both, a_only], [b_only, neither]], exact=exact, correction=True)
    return {
        "both_correct": both,
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "both_wrong": neither,
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "test": "exact" if exact else "chi2-corrected",
    }


def load_correctness(predictions: pd.DataFrame, gold_df: pd.DataFrame) -> dict[str, pd.Series]:
    """Read every listed prediction file and return its correctness, keyed by path.

    Files that fail validation are skipped with a warning.
    """
    correct = {}
    for path in predictions["path"]:
        preds = read_predictions(path)
        problems = check_predictions(preds, gold_df)
        if problems:
            logger.warning("Skipping %s: %s", path, "; ".join(problems))
            continue
        correct[path] = correctness(gold_df, preds)
    return correct


def compare_all(predictions: pd.DataFrame, gold_df: pd.DataFrame) -> pd.DataFrame:
    """Run McNemar's test for every pair of (method, setting), one row per pair of files.

    Multi-seed methods are compared seed by seed, so every seed combination gets its own row.
    Holm correction is applied across all rows together.
    """
    correct = load_correctness(predictions, gold_df)
    files = predictions[predictions["path"].isin(correct)]
    groups = {key: group for key, group in files.groupby(["method", "setting"], sort=True)}

    rows = []
    for key_a, key_b in combinations(groups, 2):
        for file_a, file_b in product(groups[key_a].itertuples(), groups[key_b].itertuples()):
            rows.append({
                "method_a": file_a.method, "setting_a": file_a.setting, "seed_a": file_a.seed,
                "method_b": file_b.method, "setting_b": file_b.setting, "seed_b": file_b.seed,
                **mcnemar_from_correctness(correct[file_a.path], correct[file_b.path]),
            })
    results = pd.DataFrame(rows)
    if results.empty:
        return results
    results["p_holm"] = multipletests(results["p_value"], alpha=ALPHA, method="holm")[1]
    return results


def summarize_comparisons(results: pd.DataFrame) -> pd.DataFrame:
    """Count, for each pair of (method, setting), how many seed comparisons are significant."""
    keys = ["method_a", "setting_a", "method_b", "setting_b"]
    flags = results.assign(
        significant=results["p_value"] < ALPHA, significant_holm=results["p_holm"] < ALPHA
    )
    return (
        flags.groupby(keys, sort=True)
        .agg(n_comparisons=("p_value", "size"), n_significant=("significant", "sum"),
             n_significant_holm=("significant_holm", "sum"), max_p_holm=("p_holm", "max"))
        .reset_index()
    )
