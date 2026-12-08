"""Tests for the one-command rebuild helpers, using a temporary config and prediction folder."""

import sys
from pathlib import Path

import pandas as pd
import yaml

from druglink.config import DEFAULT_CONFIG_PATH
from druglink.pipeline import (
    error_analysis_command,
    prediction_files,
    processed_ready,
    script_command,
)


def make_config(tmp_path: Path, stems: list[str], dev_stems: list[str] = ()) -> Path:
    """Write a config whose preds and processed folders live in tmp_path, with empty CSVs."""
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    config["paths"].update(
        preds_dir=str(tmp_path / "preds"), dev_preds_dir=str(tmp_path / "preds" / "dev"),
        processed_dir=str(tmp_path / "processed"),
    )
    (tmp_path / "preds" / "dev").mkdir(parents=True)
    for folder, names in ((tmp_path / "preds", stems), (tmp_path / "preds" / "dev", dev_stems)):
        for stem in names:
            pd.DataFrame(columns=["pair_id", "pred"]).to_csv(folder / f"{stem}.csv", index=False)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_script_command_uses_this_python_and_passes_config() -> None:
    command = script_command("compare", ("--split", "dev"), "cfg.yaml")
    assert command[0] == sys.executable
    assert command[1].endswith("scripts/compare.py")
    assert command[2:] == ["--split", "dev", "--config", "cfg.yaml"]
    assert "--config" not in script_command("compare", (), None)


def test_processed_ready_needs_all_three_splits(tmp_path) -> None:
    config = make_config(tmp_path, [])
    processed = tmp_path / "processed"
    processed.mkdir()
    for split in ("train", "dev"):
        (processed / f"{split}.jsonl").touch()
    assert not processed_ready(config)
    (processed / "test.jsonl").touch()
    assert processed_ready(config)


def test_prediction_files_lists_test_then_dev(tmp_path) -> None:
    config = make_config(tmp_path, ["a_x_seed0"], ["a_x_seed0"])
    files = prediction_files(config)
    assert [split for _, split in files] == ["test", "dev"]


def test_error_analysis_command_pairs_two_different_methods(tmp_path) -> None:
    stems = ["baseline_random_seed42", "llama3-8b_fewshot5_seed0", "llama3-8b_zeroshot_seed0",
             "pubmedbert_finetune_seed1", "pubmedbert_finetune_seed2"]
    config = make_config(tmp_path, stems)
    command = error_analysis_command(config)
    assert "llama3-8b_fewshot5_seed0.csv" in command
    assert "pubmedbert_finetune_seed1.csv" in command
    assert "baseline" not in command
    assert command.endswith(f"--config {config}")


def test_error_analysis_command_skips_invalid_and_falls_back_to_placeholders(tmp_path) -> None:
    config = make_config(tmp_path, ["baseline_random_seed42", "pubmedbert_finetune_seed1"])
    bad = tmp_path / "preds" / "pubmedbert_finetune_seed1.csv"
    command = error_analysis_command(config, skip=[bad])
    assert "<method_a_file>" in command and "<method_b_file>" in command
