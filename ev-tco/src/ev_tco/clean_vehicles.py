"""Build a model-level vehicles table for one model year.

Keeps pure EVs and pure gasoline cars (plug-in hybrids excluded), merges
2WD/4WD into one body class, and collapses trims to one row per model using
median efficiency.

Usage:
    python -m ev_tco.clean_vehicles              # model year 2026
    python -m ev_tco.clean_vehicles --year 2025
"""
from __future__ import annotations

import argparse
import logging
import re

import pandas as pd

from ev_tco import config
from ev_tco.explore_vehicles import EV_FUEL_TYPE, GAS_FUEL_TYPES
from ev_tco.fetch_vehicles import ZIP_NAME, load_vehicles

logger = logging.getLogger(__name__)

DEFAULT_YEAR = 2026

# Normalized VClass (typo fixed, drivetrain removed) -> body class used for pairing.
BODY_CLASS_MAP = {
    "Minicompact Cars": "Compact car",
    "Subcompact Cars": "Compact car",
    "Compact Cars": "Compact car",
    "Midsize Cars": "Sedan",
    "Large Cars": "Sedan",
    "Small Station Wagons": "Wagon",
    "Midsize Station Wagons": "Wagon",
    "Large Station Wagons": "Wagon",
    "Small Sport Utility Vehicle": "Small SUV",
    "Standard Sport Utility Vehicle": "Standard SUV",
    "Small Pickup Trucks": "Pickup",
    "Standard Pickup Trucks": "Pickup",
    "Minivan": "Minivan",
    "Two Seaters": "Two-seater",
    "Special Purpose Vehicle": "Other",
}


def normalize_vclass(vclass: str) -> str:
    """Fix known typos and strip drivetrain suffixes such as ' 4WD' or ' - 2WD'."""
    vclass = vclass.replace("Midsizel", "Midsize")
    return re.sub(r"\s*-?\s*(2WD|4WD|AWD)$", "", vclass).strip()


def clean_vehicles(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Return one row per (make, baseModel, body class, powertrain) for the given year."""
    df = df[df["year"] == year].copy()
    df["powertrain"] = None
    df.loc[df["fuelType"] == EV_FUEL_TYPE, "powertrain"] = "EV"
    df.loc[df["fuelType"].isin(GAS_FUEL_TYPES), "powertrain"] = "Gas"
    df = df.dropna(subset=["powertrain"])

    df = df[df["atvType"] != "Hybrid"]            # drop conventional hybrids (NaN = plain gas)
    df["make"] = df["make"].replace({"Mini": "MINI"})   # unify make spelling

    df["body_class"] = df["VClass"].map(normalize_vclass).map(BODY_CLASS_MAP)
    unmapped = df[df["body_class"].isna()]["VClass"].unique()
    if len(unmapped):
        logger.warning("Unmapped vehicle classes (dropped): %s", list(unmapped))
    df = df.dropna(subset=["body_class"])

    return (
        df.groupby(["make", "baseModel", "body_class", "powertrain"], as_index=False)
        .agg(
            year=("year", "first"),
            n_configs=("id", "count"),
            mpg_or_mpge=("comb08", "median"),
            kwh_per_100mi=("combE", "median"),
            ev_range_mi=("range", "median"),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="model year to keep")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    models = clean_vehicles(load_vehicles(config.DATA_RAW / ZIP_NAME), args.year)

    config.DATA_CLEAN.mkdir(parents=True, exist_ok=True)
    out = config.DATA_CLEAN / f"vehicles_models_{args.year}.csv"
    models.to_csv(out, index=False)
    logger.info("Saved %s", out)

    print(f"Models in {args.year}: {len(models)} rows")
    print(models.pivot_table(index="body_class", columns="powertrain",
                             values="baseModel", aggfunc="count", fill_value=0).to_string())
    print("\nEV models:")
    ev = models[models["powertrain"] == "EV"].sort_values(["body_class", "make"])
    print(ev[["make", "baseModel", "body_class", "mpg_or_mpge", "kwh_per_100mi",
              "ev_range_mi"]].to_string(index=False))


if __name__ == "__main__":
    main()