"""Build one row per state with trailing-window average energy prices.

Electricity: residential price (cents per kWh), mean over the monthly values
in the window. Gasoline: regular retail price (dollars per gallon), mean over
the weekly values in the window, taken from the state's own EIA series where
one exists and otherwise from its PADD region (see data/manual/state_gas_area.csv).

Usage:
    python -m ev_tco.state_energy
    python -m ev_tco.state_energy --start 2025-10 --end 2026-09
"""
from __future__ import annotations

import argparse
import logging

import pandas as pd

from ev_tco import config
from ev_tco.fetch_electricity import CSV_NAME as ELECTRICITY_CSV
from ev_tco.fetch_gasoline import CSV_NAME as GASOLINE_CSV

logger = logging.getLogger(__name__)

STATE_MAP = config.REPO_ROOT / "data" / "manual" / "state_gas_area.csv"
DEFAULT_START = "2025-10"  # both price series cover this window
DEFAULT_END = "2026-09"    # last month of electricity data available
LOW_CONFIDENCE_STATES = ["AK", "HI"]  # regional gas price and electricity do not describe them


def build_state_energy(
    elec: pd.DataFrame, gas: pd.DataFrame, state_map: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    """Return average electricity and gasoline prices per state for [start, end] (YYYY-MM)."""
    e = elec[(elec["period"] >= start) & (elec["period"] <= end)]
    elec_avg = e.groupby("stateid")["price"].mean().rename("elec_cents_per_kwh")

    start_date = pd.Timestamp(f"{start}-01")
    end_date = pd.Period(end, freq="M").end_time.normalize()
    g = gas.assign(date=pd.to_datetime(gas["period"]))
    g = g[(g["date"] >= start_date) & (g["date"] <= end_date)]
    gas_avg = g.groupby("duoarea")["value"].mean().rename("gas_usd_per_gal")

    out = (
        state_map.rename(columns={"gas_duoarea": "gas_area", "level": "gas_level"})
        .merge(elec_avg, left_on="state", right_index=True, how="left")
        .merge(gas_avg, left_on="gas_area", right_index=True, how="left")
    )
    out["low_confidence"] = out["state"].isin(LOW_CONFIDENCE_STATES)
    out["window_start"], out["window_end"] = start, end

    missing = out[out[["elec_cents_per_kwh", "gas_usd_per_gal"]].isna().any(axis=1)]
    if not missing.empty:
        raise SystemExit(f"Missing prices for states: {missing['state'].tolist()}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START, help="first month, YYYY-MM")
    parser.add_argument("--end", default=DEFAULT_END, help="last month, YYYY-MM")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    elec = pd.read_csv(config.DATA_RAW / ELECTRICITY_CSV)
    gas = pd.read_csv(config.DATA_RAW / GASOLINE_CSV)
    result = build_state_energy(elec, gas, pd.read_csv(STATE_MAP), args.start, args.end)

    months = elec[(elec["period"] >= args.start) & (elec["period"] <= args.end)]["period"].nunique()
    config.DATA_CLEAN.mkdir(parents=True, exist_ok=True)
    out_path = config.DATA_CLEAN / f"state_energy_{args.start}_{args.end}.csv"
    result.to_csv(out_path, index=False)
    logger.info("Saved %s", out_path)

    print(f"Window {args.start} to {args.end}: {months} electricity months, {len(result)} states")
    for col, label in [("elec_cents_per_kwh", "Electricity (cents/kWh)"),
                       ("gas_usd_per_gal", "Gasoline ($/gal)")]:
        s = result.sort_values(col)
        print(f"{label}: min {s.iloc[0]['state']} {s.iloc[0][col]:.2f}, "
              f"median {result[col].median():.2f}, max {s.iloc[-1]['state']} {s.iloc[-1][col]:.2f}")
    print(f"States using their own gas series: {(result['gas_level'] == 'state').sum()}, "
          f"regional: {(result['gas_level'] != 'state').sum()}")


if __name__ == "__main__":
    main()