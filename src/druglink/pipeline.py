"""Rebuild every result in order by running the project scripts one after another.

Each step is the same script a person would run by hand, so the one-command rebuild and
the manual commands can never drift apart.
"""

import subprocess
import sys
from pathlib import Path

from druglink.config import REPO_ROOT, load_config
from druglink.eval.aggregate import discover_predictions
from druglink.eval.predictions import EVAL_SPLITS, predictions_dir
from druglink.logging_utils import get_logger

logger = get_logger(__name__)

SCRIPTS_DIR = REPO_ROOT / "scripts"
PROCESSED_SPLITS: tuple[str, ...] = ("train", "dev", "test")
# Steps after validation; every one reads the committed prediction files.
REPORT_STEPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("compare", ("--split", "test")),
    ("compare", ("--split", "dev")),
    ("analyze_rare_class", ("--split", "test")),
    ("analyze_rare_class", ("--split", "dev")),
    ("make_figures", ()),
)


def script_command(name: str, args: tuple[str, ...], config_path: str | Path | None) -> list[str]:
    """Return the command that runs scripts/<name>.py with the current Python interpreter."""
    command = [sys.executable, str(SCRIPTS_DIR / f"{name}.py"), *args]
    if config_path is not None:
        command += ["--config", str(config_path)]
    return command


def run_step(name: str, args: tuple[str, ...], config_path: str | Path | None) -> None:
    """Run one script, hiding its printed summary but keeping its log; raise if it fails."""
    logger.info("Running %s %s", name, " ".join(args))
    subprocess.run(script_command(name, args, config_path), check=True, stdout=subprocess.DEVNULL)


def processed_ready(config_path: str | Path | None) -> bool:
    """Return True if the train, dev, and test pair files already exist."""
    processed = Path(load_config(config_path)["paths"]["processed_dir"])
    return all((processed / f"{split}.jsonl").exists() for split in PROCESSED_SPLITS)


def prediction_files(config_path: str | Path | None) -> list[tuple[Path, str]]:
    """List every well-named prediction file with its split, test files first."""
    files = []
    for split in reversed(EVAL_SPLITS):
        listed = discover_predictions(predictions_dir(split, config_path), split)
        files += [(Path(path), split) for path in listed["path"]]
    return files


def validate_all(config_path: str | Path | None) -> list[Path]:
    """Validate every prediction file with validate_preds.py and return the invalid ones.

    Invalid files are logged with their problems but do not stop the rebuild, because the
    later steps skip them on their own.
    """
    invalid = []
    for path, split in prediction_files(config_path):
        command = script_command("validate_preds", (str(path), "--split", split), config_path)
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        if result.returncode != 0:
            logger.error("Invalid %s file %s:\n%s", split, path.name, result.stderr.strip())
            invalid.append(path)
    return invalid


def display_path(path: Path) -> str:
    """Show a path relative to the repo root when it is inside the repo, else as given."""
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def error_analysis_command(config_path: str | Path | None, skip: list[Path] | None = None) -> str:
    """Suggest the analyze_errors.py command for two different methods when possible.

    A takes the first non-baseline (method, setting) and B the first one with a different
    method, so the default compares, for example, PubMedBERT with an LLM. Files in ``skip``
    (the invalid ones) are never suggested.
    """
    listed = discover_predictions(predictions_dir("test", config_path), "test")
    listed = listed[(listed["method"] != "baseline") & ~listed["path"].isin([str(p) for p in skip or []])]
    firsts = listed.groupby(["method", "setting"], sort=True).head(1)
    a = firsts.head(1)
    b = firsts[~firsts["method"].isin(a["method"])].head(1)
    if b.empty:
        b = firsts.iloc[1:2]
    picked = [display_path(Path(path)) for path in [*a["path"], *b["path"]]]
    a_file, b_file = (picked + ["preds/<method_a_file>.csv", "preds/<method_b_file>.csv"][len(picked):])[:2]
    command = f"python scripts/analyze_errors.py --a {a_file} --b {b_file}"
    return command if config_path is None else f"{command} --config {config_path}"


def run_all(force: bool = False, config_path: str | Path | None = None) -> list[Path]:
    """Rebuild data, statistics, tables, rare-class report, and figures; return invalid files.

    The processed data is rebuilt only if it is missing or ``force`` is set, because it is
    committed and rebuilding needs the raw corpus.
    """
    if force or not processed_ready(config_path):
        run_step("prepare_data", (), config_path)
    else:
        logger.info("Processed data found, skipping prepare_data (use --force to rebuild)")
    run_step("data_stats", (), config_path)
    invalid = validate_all(config_path)
    for name, args in REPORT_STEPS:
        run_step(name, args, config_path)
    return invalid
