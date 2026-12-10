"""Annual fuel cost per matched EV/gas pair and state (energy only, no purchase price).

For each pair in data/manual/pairs_interim.csv and each state, computes
    EV  annual cost = miles x (kWh per 100 mi / 100) x (cents per kWh / 100)
    Gas annual cost = miles x ($ per gal / mpg)
using the trailing-window state prices from state_energy. Home charging at the
residential rate is assumed, and charging losses are not modeled.

Usage:
    python -m ev_tco.fuel_cost
    python -m ev_tco.fuel_cost --miles 15000
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from ev_tco import config
from ev_tco.clean_vehicles import DEFAULT_YEAR
from ev_tco.manual_inputs import filter_analysis_pairs
from ev_tco.state_energy import DEFAULT_END, DEFAULT_START

logger = logging.getLogger(__name__)

PAIRS = config.REPO_ROOT / "data" / "manual" / "pairs_interim.csv"
DEFAULT_MILES = 12_000


def attach_efficiency(pairs: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    """Add kWh/100mi for the EV and mpg for the gas car of each pair."""
    pairs = filter_analysis_pairs(pairs)
    ev = models[models["powertrain"] == "EV"][["make", "baseModel", "body_class", "kwh_per_100mi"]]
    gas = models[models["powertrain"] == "Gas"][["make", "baseModel", "body_class", "mpg_or_mpge"]]

    out = pairs.merge(
        ev.rename(columns={"make": "ev_make", "baseModel": "ev_baseModel", "body_class": "ev_body_class"}),
        on=["ev_make", "ev_baseModel", "ev_body_class"], how="left",
    ).merge(
        gas.rename(columns={"make": "gas_make", "baseModel": "gas_baseModel",
                            "body_class": "gas_body_class", "mpg_or_mpge": "gas_mpg"}),
        on=["gas_make", "gas_baseModel", "gas_body_class"], how="left",
    )
    missing = out[out[["kwh_per_100mi", "gas_mpg"]].isna().any(axis=1)]
    if not missing.empty:
        raise SystemExit(f"Pairs with no matching vehicle row: {missing['pair_id'].tolist()}")
    return out


def fuel_costs(pairs: pd.DataFrame, energy: pd.DataFrame, miles: int) -> pd.DataFrame:
    """Cross every pair with every state and compute annual fuel costs."""
    df = pairs.merge(energy, how="cross")
    df["miles_per_year"] = miles
    df["ev_fuel_cost"] = miles * df["kwh_per_100mi"] / 100 * df["elec_cents_per_kwh"] / 100
    df["gas_fuel_cost"] = miles * df["gas_usd_per_gal"] / df["gas_mpg"]
    df["annual_fuel_savings"] = df["gas_fuel_cost"] - df["ev_fuel_cost"]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miles", type=int, default=DEFAULT_MILES, help="miles per year")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    models = pd.read_csv(config.DATA_CLEAN / f"vehicles_models_{DEFAULT_YEAR}.csv")
    energy = pd.read_csv(config.DATA_CLEAN / f"state_energy_{DEFAULT_START}_{DEFAULT_END}.csv")
    energy = energy[["state", "elec_cents_per_kwh", "gas_usd_per_gal", "low_confidence"]]

    pairs = attach_efficiency(
        pd.read_csv(PAIRS, dtype={"include_in_analysis": "string"}), models
    )
    result = fuel_costs(pairs, energy, args.miles)

    out_path = config.DATA_CLEAN / f"fuel_cost_pairs_states_{args.miles}mi.csv"
    result.to_csv(out_path, index=False)
    logger.info("Saved %s", out_path)

    core = result[~result["low_confidence"]]  # exclude AK and HI from headline numbers
    per_pair = core.groupby(["pair_id", "ev_make", "ev_baseModel", "gas_make", "gas_baseModel"]).agg(
        median_savings=("annual_fuel_savings", "median"),
        states_ev_cheaper=("annual_fuel_savings", lambda s: int((s > 0).sum())),
    ).reset_index()
    print(f"\nAnnual fuel savings (gas minus EV), {args.miles:,} miles/year, 49 states excl. AK/HI:")
    print(per_pair.round(0).to_string(index=False))
    share = (core["annual_fuel_savings"] > 0).mean()
    print(f"\nPair-state combinations where the EV has lower fuel cost: {share:.1%} "
          f"of {len(core):,}")


if __name__ == "__main__":
    main()