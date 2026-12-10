"""Compare five- and eight-year total ownership costs for matched vehicles.

The estimate holds energy prices, annual mileage, maintenance, and insurance
constant over the ownership period. It excludes taxes, incentives, financing,
charging losses, and discounting; see the README for assumptions.

Usage:
    python -m ev_tco.tco
    python -m ev_tco.tco --miles 15000
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from ev_tco import config
from ev_tco.check_inputs import (
    ASSUMPTION_COLUMNS,
    MANUAL,
    MSRP_COLUMNS,
    check_assumptions,
    check_msrp,
    pair_status,
)
from ev_tco.clean_vehicles import DEFAULT_YEAR
from ev_tco.fuel_cost import attach_efficiency
from ev_tco.manual_inputs import read_manual_csv
from ev_tco.state_energy import DEFAULT_END, DEFAULT_START

logger = logging.getLogger(__name__)

PAIRS_PATH = MANUAL / "pairs_interim.csv"
ENERGY_PATH = config.DATA_CLEAN / f"state_energy_{DEFAULT_START}_{DEFAULT_END}.csv"
MILES_PER_YEAR = 12_000
OWNERSHIP_YEARS = (5, 8)
RESALE_SCENARIOS = {
    5: (("sourced_5yr", "resale_fraction_5yr"),),
    8: (
        ("optimistic_gap", "resale_fraction_8yr_optimistic"),
        ("pessimistic_gap", "resale_fraction_8yr_pessimistic"),
    ),
}
ENERGY_COLUMNS = ["state", "elec_cents_per_kwh", "gas_usd_per_gal", "low_confidence"]


def calculate_tco(
    pairs: pd.DataFrame,
    models: pd.DataFrame,
    energy: pd.DataFrame,
    msrp: pd.DataFrame,
    assumptions: pd.DataFrame,
    miles_per_year: int = MILES_PER_YEAR,
    ownership_years: tuple[int, ...] = OWNERSHIP_YEARS,
) -> pd.DataFrame:
    """Return one TCO comparison per pair, state, and requested ownership horizon."""
    if miles_per_year <= 0:
        raise ValueError("miles_per_year must be a positive integer")
    if not ownership_years or any(year not in {5, 8} for year in ownership_years):
        raise ValueError("ownership_years must contain 5 and/or 8, matching the resale assumptions")
    missing_energy_columns = [column for column in ENERGY_COLUMNS if column not in energy.columns]
    if missing_energy_columns:
        raise ValueError(f"State energy input is missing columns: {', '.join(missing_energy_columns)}")
    if energy.empty:
        raise ValueError("No state energy prices were provided")
    if energy["state"].duplicated().any():
        raise ValueError("State energy input must contain one row per state")
    if energy[ENERGY_COLUMNS].isna().any().any():
        raise ValueError("State energy input contains missing values")
    if (energy[["elec_cents_per_kwh", "gas_usd_per_gal"]] <= 0).any().any():
        raise ValueError("State energy prices must be positive")

    prices = msrp.copy()
    blank_prices = prices["base_msrp"].isna() | prices["base_msrp"].astype(str).str.strip().eq("")
    prices["base_msrp"] = pd.to_numeric(prices["base_msrp"], errors="coerce")
    if prices[["make", "baseModel", "body_class", "powertrain"]].isna().any().any():
        raise ValueError("MSRP input has missing vehicle keys")
    if (prices["base_msrp"].isna() & ~blank_prices).any():
        raise ValueError("Every entered MSRP must be a positive number")
    prices = prices.loc[~blank_prices].copy()
    if (prices["base_msrp"] <= 0).any():
        raise ValueError("Every MSRP must be a positive number")
    if prices.duplicated(["make", "baseModel", "body_class", "powertrain"]).any():
        raise ValueError("MSRP input has duplicate vehicle keys")

    values = assumptions.copy()
    values["value"] = pd.to_numeric(values["value"], errors="coerce")
    if values["value"].isna().any() or values.duplicated(["parameter", "powertrain"]).any():
        raise ValueError("Cost assumptions must have one numeric value per parameter and powertrain")
    assumption_values = values.set_index(["parameter", "powertrain"])["value"].to_dict()
    resale_parameters = {
        parameter
        for year in ownership_years
        for _, parameter in RESALE_SCENARIOS[year]
    }
    required_assumptions = {
        (parameter, powertrain)
        for parameter in {"maintenance_cost", "insurance_cost", *resale_parameters}
        for powertrain in ("EV", "Gas")
    }
    missing_assumptions = required_assumptions - assumption_values.keys()
    if missing_assumptions:
        raise ValueError(f"Missing required cost assumptions: {sorted(missing_assumptions)}")
    for (parameter, _), value in assumption_values.items():
        if parameter in {"maintenance_cost", "insurance_cost"} and value < 0:
            raise ValueError(f"{parameter} assumptions cannot be negative")
        if parameter.startswith("resale_fraction_") and not 0 <= value <= 1:
            raise ValueError("Resale fractions must be between 0 and 1")

    result = attach_efficiency(pairs, models)
    if (result[["kwh_per_100mi", "gas_mpg"]] <= 0).any().any():
        raise ValueError("Vehicle energy-efficiency values must be positive")
    for prefix, powertrain in (("ev", "EV"), ("gas", "Gas")):
        side_prices = prices[prices["powertrain"] == powertrain][
            ["make", "baseModel", "body_class", "base_msrp", "source_url", "date_accessed"]
        ].rename(
            columns={
                "make": f"{prefix}_make",
                "baseModel": f"{prefix}_baseModel",
                "body_class": f"{prefix}_body_class",
                "base_msrp": f"{prefix}_msrp",
                "source_url": f"{prefix}_msrp_source_url",
                "date_accessed": f"{prefix}_msrp_date_accessed",
            }
        )
        keys = [f"{prefix}_make", f"{prefix}_baseModel", f"{prefix}_body_class"]
        result = result.merge(side_prices, on=keys, how="left", validate="many_to_one")
        missing = result[result[f"{prefix}_msrp"].isna()]
        if not missing.empty:
            raise ValueError(
                f"Missing sourced MSRP for {powertrain} vehicle(s) in pair(s): "
                f"{missing['pair_id'].tolist()}"
            )

    result = result.merge(energy[ENERGY_COLUMNS], how="cross")
    result["miles_per_year"] = miles_per_year
    result["ev_annual_energy_cost"] = (
        miles_per_year * result["kwh_per_100mi"] / 100
        * result["elec_cents_per_kwh"] / 100
    )
    result["gas_annual_energy_cost"] = (
        miles_per_year * result["gas_usd_per_gal"] / result["gas_mpg"]
    )

    horizon_results = []
    for years in ownership_years:
        for scenario, resale_parameter in RESALE_SCENARIOS[years]:
            horizon = result.copy()
            horizon["ownership_years"] = years
            horizon["resale_scenario"] = scenario
            for prefix, powertrain, energy_cost in (
                ("ev", "EV", "ev_annual_energy_cost"),
                ("gas", "Gas", "gas_annual_energy_cost"),
            ):
                maintenance = assumption_values[("maintenance_cost", powertrain)]
                insurance = assumption_values[("insurance_cost", powertrain)]
                resale_fraction = assumption_values[(resale_parameter, powertrain)]
                horizon[f"{prefix}_maintenance_cost_per_mile"] = maintenance
                horizon[f"{prefix}_annual_maintenance_cost"] = maintenance * miles_per_year
                horizon[f"{prefix}_annual_insurance_cost"] = insurance
                horizon[f"{prefix}_resale_fraction"] = resale_fraction
                horizon[f"{prefix}_resale_value"] = horizon[f"{prefix}_msrp"] * resale_fraction
                horizon[f"{prefix}_total_tco"] = (
                    horizon[f"{prefix}_msrp"]
                    + years * (
                        horizon[energy_cost]
                        + horizon[f"{prefix}_annual_maintenance_cost"]
                        + horizon[f"{prefix}_annual_insurance_cost"]
                    )
                    - horizon[f"{prefix}_resale_value"]
                )
            horizon["tco_savings_gas_minus_ev"] = horizon["gas_total_tco"] - horizon["ev_total_tco"]
            horizon["ev_lower_tco"] = horizon["tco_savings_gas_minus_ev"] > 0
            horizon_results.append(horizon)

    return pd.concat(horizon_results, ignore_index=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miles", type=int, default=MILES_PER_YEAR, help="miles driven per year")
    args = parser.parse_args()
    if args.miles <= 0:
        parser.error("--miles must be a positive integer")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        msrp = read_manual_csv(MANUAL / "msrp_manual.csv", MSRP_COLUMNS)
        assumptions = read_manual_csv(MANUAL / "cost_assumptions.csv", ASSUMPTION_COLUMNS)
        pairs = read_manual_csv(
            PAIRS_PATH,
            ["pair_id", "ev_make", "ev_baseModel", "ev_body_class",
             "gas_make", "gas_baseModel", "gas_body_class", "include_in_analysis"],
        )
        problems = check_msrp(msrp) + check_assumptions(assumptions)
        pair_prices = pair_status(pairs, msrp)
        if not pair_prices["complete"].all():
            missing_pairs = pair_prices.loc[~pair_prices["complete"], "pair_id"].tolist()
            problems.append(f"Missing sourced MSRP for one or more vehicles in pair(s): {missing_pairs}")
        if problems:
            raise ValueError("Complete the manual cost inputs before TCO calculation:\n- "
                             + "\n- ".join(problems))

        models = pd.read_csv(config.DATA_CLEAN / f"vehicles_models_{DEFAULT_YEAR}.csv")
        energy = pd.read_csv(ENERGY_PATH)
        result = calculate_tco(pairs, models, energy, msrp, assumptions, args.miles)
    except (OSError, ValueError, KeyError) as exc:
        print(f"TCO input error: {exc}", file=sys.stderr)
        return 1

    out_path = config.DATA_CLEAN / f"tco_pairs_states_{args.miles}mi.csv"
    result.to_csv(out_path, index=False)
    logger.info("Saved %s", out_path)

    core = result[~result["low_confidence"]]
    pair_columns = ["pair_id", "ev_make", "ev_baseModel", "gas_make", "gas_baseModel"]
    headline = core[core["ownership_years"] == 5].groupby(
        pair_columns,
        as_index=False,
    ).agg(
        median_tco_savings=("tco_savings_gas_minus_ev", "median"),
        states_ev_lower_tco=("ev_lower_tco", "sum"),
    )
    print(f"\nHeadline 5-year TCO, {args.miles:,} miles/year, 49 states excluding AK/HI:")
    print(headline.round(0).to_string(index=False))

    sensitivity = core[core["ownership_years"] == 8].pivot_table(
        index=pair_columns,
        columns="resale_scenario",
        values="tco_savings_gas_minus_ev",
        aggfunc="median",
    ).reset_index()
    sensitivity["median_savings_low"] = sensitivity[
        ["optimistic_gap", "pessimistic_gap"]
    ].min(axis=1)
    sensitivity["median_savings_high"] = sensitivity[
        ["optimistic_gap", "pessimistic_gap"]
    ].max(axis=1)
    sensitivity["conclusion"] = sensitivity.apply(
        lambda row: (
            "EV cheaper under both"
            if row["median_savings_low"] > 0
            else "Gas cheaper under both"
            if row["median_savings_high"] < 0
            else "Depends on resale bracket"
        ),
        axis=1,
    )
    print("\n8-year resale sensitivity: median TCO-savings range across two scenarios")
    print(sensitivity[
        [*pair_columns, "median_savings_low", "median_savings_high", "conclusion"]
    ].round(0).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
