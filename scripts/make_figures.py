"""Draw the report figures from the test predictions into reports/figures/."""

import argparse

from druglink.analysis.plots import make_figures
from druglink.logging_utils import get_logger

logger = get_logger(__name__)


def main() -> None:
    """Write every figure as a PNG and list the files written."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    paths = make_figures(args.config)
    print("Figures written:\n" + "\n".join(f"  {path}" for path in paths))


if __name__ == "__main__":
    main()
