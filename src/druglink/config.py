"""Load the project config and resolve its paths against the repo root."""

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read a YAML config and return it as a dict with absolute paths.

    Every entry under ``paths`` is resolved relative to the repo root, so
    scripts behave the same no matter which folder they are run from.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["paths"] = {
        name: str((REPO_ROOT / value).resolve()) for name, value in config["paths"].items()
    }
    return config
