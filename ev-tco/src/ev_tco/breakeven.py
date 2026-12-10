"""Calculate purchase-price and fuel-only break-even years for priced pairs.

Usage:
    python -m ev_tco.breakeven --miles 12000
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from ev_tco import config
from ev_tco.check_inputs import MANUAL, MSRP_COLUMNS
from ev_tco.manual_inputs import filter_analysis_pairs, read_manual_csv
from ev_tco.fuel_cost import DEFAULT_MILES

logger = logging.getLogger(__name__)
KEY = ["make", "baseModel", "body_class", "powertrain"]
FUEL_COLUMNS = [
    "pair_id", "ev_make", "ev_baseModel", "ev_body_class",
    "gas_make", "gas_baseModel", "gas_body_class",
    "state", "low_confidence", "annual_fuel_savings",
]


def calculate_break_even(fuel_costs: pd.DataFrame, msrp: pd.DataFrame) -> pd.DataFrame:
    """Return state-level fuel-only break-even years for pairs with sourced prices."""
    missing_columns = [column for column in FUEL_COLUMNS if column not in fuel_costs.columns]
    if missing_columns:
        raise ValueError(f"Fuel-cost input is missing columns: {', '.join(missing_columns)}")
    fuel_costs = filter_analysis_pairs(fuel_costs)
    if fuel_costs.empty:
        raise ValueError("No included pairs are present in the fuel-cost input")
    if msrp.duplicated(KEY, keep=False).any():
        raise ValueError("MSRP input has duplicate vehicle keys")

    prices = msrp.copy()
    prices["base_msrp"] = pd.to_numeric(prices["base_msrp"], errors="coerce")
    invalid_prices = prices["base_msrp"].notna() & (prices["base_msrp"] <= 0)
    if invalid_prices.any():
        raise ValueError("Every entered MSRP must be a positive number")

    priced = prices[prices["base_msrp"].notna()].copy()
    for column in ("trim", "source_url", "date_accessed"):
        if priced[column].isna().any() or (priced[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Every priced vehicle must have {column}")
    if not priced["source_url"].astype(str).str.startswith(("http://", "https://")).all():
        raise ValueError("Every priced vehicle must have a valid source_url")

    result = fuel_costs.copy()
    for prefix, powertrain in (("ev", "EV"), ("gas", "Gas")):
        side_prices = priced[priced["powertrain"] == powertrain][
            ["make", "baseModel", "body_class", "base_msrp", "source_url"]
        ].rename(
            columns={
                "make": f"{prefix}_make",
                "baseModel": f"{prefix}_baseModel",
                "body_class": f"{prefix}_body_class",
                "base_msrp": f"{prefix}_msrp",
                "source_url": f"{prefix}_msrp_source_url",
            }
        )
        keys = [f"{prefix}_make", f"{prefix}_baseModel", f"{prefix}_body_class"]
        result = result.merge(side_prices, on=keys, how="left", validate="many_to_one")

    result = result.dropna(subset=["ev_msrp", "gas_msrp"]).copy()
    result["price_premium"] = result["ev_msrp"] - result["gas_msrp"]
    savings = pd.to_numeric(result["annual_fuel_savings"], errors="coerce")
    if savings.isna().any():
        raise ValueError("Fuel-cost input contains missing or nonnumeric annual fuel savings")
    result["annual_fuel_savings"] = savings

    break_even = pd.Series(float("nan"), index=result.index, dtype="float64")
    already_cheaper = result["price_premium"] <= 0
    break_even.loc[already_cheaper] = 0.0
    can_break_even = (~already_cheaper) & (savings > 0)
    break_even.loc[can_break_even] = (
        result.loc[can_break_even, "price_premium"] / savings.loc[can_break_even]
    )
    result["break_even_years_price_fuel_only"] = break_even
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miles", type=int, default=DEFAULT_MILES, help="miles driven per year")
    args = parser.parse_args()
    if args.miles <= 0:
        parser.error("--miles must be a positive integer")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    fuel_path = config.DATA_CLEAN / f"fuel_cost_pairs_states_{args.miles}mi.csv"
    output_path = config.DATA_CLEAN / f"breakeven_price_fuel_only_pairs_states_{args.miles}mi.csv"
    try:
        fuel_costs = pd.read_csv(fuel_path)
        pairs = read_manual_csv(
            MANUAL / "pairs_interim.csv",
            ["pair_id", "include_in_analysis"],
        )
        included_pair_ids = set(filter_analysis_pairs(pairs)["pair_id"])
        fuel_costs = fuel_costs[fuel_costs["pair_id"].isin(included_pair_ids)].copy()
        msrp = read_manual_csv(MANUAL / "msrp_manual.csv", MSRP_COLUMNS)
        result = calculate_break_even(fuel_costs, msrp)
        if result.empty:
            raise ValueError("No EV/gas pairs have sourced prices for both vehicles")
    except (OSError, ValueError, KeyError) as exc:
        print(f"Break-even input error: {exc}", file=sys.stderr)
        return 1

    result.to_csv(output_path, index=False)
    logger.info("Saved %s", output_path)

    core = result[~result["low_confidence"]]
    pair_count = fuel_costs["pair_id"].nunique()
    priced_pair_count = result["pair_id"].nunique()
    print(
        f"\nPrice-and-fuel-only break-even, {args.miles:,} miles/year: "
        f"{priced_pair_count} of {pair_count} pairs have both prices."
    )
    summary = core.groupby(
        ["pair_id", "ev_make", "ev_baseModel", "gas_make", "gas_baseModel"],
        as_index=False,
    ).agg(
        ev_price_premium=("price_premium", "median"),
        median_annual_fuel_savings=("annual_fuel_savings", "median"),
        median_break_even_years=("break_even_years_price_fuel_only", "median"),
        min_break_even_years=("break_even_years_price_fuel_only", "min"),
        max_break_even_years=("break_even_years_price_fuel_only", "max"),
        states_with_fuel_savings=("annual_fuel_savings", lambda values: int((values > 0).sum())),
    )
    print(summary.round(1).to_string(index=False))
    print("\nExcludes maintenance, insurance, resale, financing, incentives, taxes, and discounting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
