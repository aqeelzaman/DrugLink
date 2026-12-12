"""Rebuild every result with one command: data, statistics, validation, tables, rare-class report, figures."""

import argparse

from druglink.pipeline import error_analysis_command, run_all


def main() -> None:
    """Run the full pipeline and print a summary with the error-analysis command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Rebuild data/processed from the raw corpus even if it exists.")
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    args = parser.parse_args()

    invalid = run_all(args.force, args.config)
    status = "all prediction files valid" if not invalid else (
        f"{len(invalid)} invalid prediction file(s) skipped: " + ", ".join(p.name for p in invalid)
    )
    print(
        f"Done: {status}.\n"
        "Outputs are in results/ and reports/figures/.\n"
        "Error analysis needs two files, so run it yourself:\n"
        f"  {error_analysis_command(args.config, invalid)}"
    )


if __name__ == "__main__":
    main()
