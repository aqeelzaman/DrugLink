"""Tests for config loading and the label constants."""

from pathlib import Path

from druglink.config import load_config
from druglink.labels import LABELS, NEGATIVE_LABEL, POSITIVE_LABELS, is_valid_label


def test_config_loads_with_seed() -> None:
    config = load_config()
    assert config["seed"] == 42


def test_all_paths_are_absolute() -> None:
    config = load_config()
    assert config["paths"]
    for value in config["paths"].values():
        assert Path(value).is_absolute()


def test_config_labels_match_label_module() -> None:
    config = load_config()
    assert tuple(config["labels"]["positive"]) == POSITIVE_LABELS
    assert config["labels"]["negative"] == NEGATIVE_LABEL


def test_is_valid_label() -> None:
    assert all(is_valid_label(label) for label in LABELS)
    assert not is_valid_label("Effect")
    assert not is_valid_label("false")
