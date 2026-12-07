"""List gasoline models per body class, to choose pairing candidates from real rows.

Usage:
    python -m ev_tco.list_gas_models                 # all analysis classes
    python -m ev_tco.list_gas_models --body-class Sedan
"""
from __future__ import annotations

import argparse

import pandas as pd

from ev_tco import config
from ev_tco.clean_vehicles import DEFAULT_YEAR

ANALYSIS_CLASSES = ["Compact car", "Sedan", "Small SUV", "Standard SUV", "Pickup"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--body-class", choices=ANALYSIS_CLASSES, help="show only one class")
    args = parser.parse_args()

    models = pd.read_csv(config.DATA_CLEAN / f"vehicles_models_{args.year}.csv")
    gas = models[models["powertrain"] == "Gas"]
    classes = [args.body_class] if args.body_class else ANALYSIS_CLASSES

    for body_class in classes:
        subset = gas[gas["body_class"] == body_class].sort_values(["make", "baseModel"])
        print(f"\n=== {body_class} ({len(subset)} gas models, {args.year}) ===")
        for make, group in subset.groupby("make"):
            entries = ", ".join(
                f"{row.baseModel} ({row.mpg_or_mpge:.0f})" for row in group.itertuples()
            )
            print(f"{make}: {entries}")
    print("\nNumbers in parentheses are median combined MPG.")


if __name__ == "__main__":
    main()