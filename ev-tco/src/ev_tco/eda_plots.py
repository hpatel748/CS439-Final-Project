"""Exploratory plots for the interim report, plus the key numbers behind them.

Reads the raw and cleaned files produced by the earlier steps and writes PNGs
to figures/. Run the fetch and clean modules first.

Usage:
    python -m ev_tco.eda_plots
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ev_tco import config
from ev_tco.clean_vehicles import DEFAULT_YEAR
from ev_tco.explore_vehicles import EV_FUEL_TYPE, GAS_FUEL_TYPES
from ev_tco.fetch_electricity import CSV_NAME as ELECTRICITY_CSV
from ev_tco.fetch_gasoline import CSV_NAME as GASOLINE_CSV
from ev_tco.fetch_vehicles import ZIP_NAME, load_vehicles
from ev_tco.list_gas_models import ANALYSIS_CLASSES

logger = logging.getLogger(__name__)

FIGURES_DIR = config.REPO_ROOT / "figures"
STATE_MAP = config.REPO_ROOT / "data" / "manual" / "state_gas_area.csv"
FIRST_YEAR = 2015
TREND_STATES = {"CA": "SCA", "TX": "STX"}  # electricity stateid -> gasoline duoarea


def _save(fig: plt.Figure, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved %s", path)


def plot_models_per_year(vehicles: pd.DataFrame) -> pd.DataFrame:
    """Distinct pure-EV and pure-gasoline models per model year."""
    df = vehicles[vehicles["year"].between(FIRST_YEAR, DEFAULT_YEAR)].copy()
    df["model_key"] = df["make"] + " " + df["baseModel"]
    ev = df[df["fuelType"] == EV_FUEL_TYPE]
    gas = df[df["fuelType"].isin(GAS_FUEL_TYPES) & (df["atvType"] != "Hybrid")]
    counts = pd.DataFrame({
        "EV": ev.groupby("year")["model_key"].nunique(),
        "Gas": gas.groupby("year")["model_key"].nunique(),
    })
    ax = counts.plot(kind="bar", figsize=(9, 5))
    ax.set_xlabel("Model year")
    ax.set_ylabel("Distinct models")
    ax.set_title("Distinct pure-EV and pure-gasoline models per model year")
    _save(ax.figure, "01_models_per_year.png")
    return counts


def plot_ev_efficiency(models: pd.DataFrame) -> None:
    """EV electricity use per 100 miles by body class (model-level medians)."""
    ev = models[(models["powertrain"] == "EV") & models["body_class"].isin(ANALYSIS_CLASSES)]
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=ev, x="body_class", y="kwh_per_100mi", order=ANALYSIS_CLASSES,
                color="lightgray", ax=ax)
    sns.stripplot(data=ev, x="body_class", y="kwh_per_100mi", order=ANALYSIS_CLASSES,
                  color="black", size=4, ax=ax)
    ax.set_xlabel("Body class")
    ax.set_ylabel("kWh per 100 miles")
    ax.set_title(f"EV electricity use by body class ({DEFAULT_YEAR} models)")
    _save(fig, "02_ev_efficiency_by_class.png")


def plot_electricity_by_state(elec: pd.DataFrame, states: list[str]) -> pd.DataFrame:
    """Residential electricity price by state in the latest month."""
    latest = elec["period"].max()
    sub = elec[(elec["period"] == latest) & elec["stateid"].isin(states)].sort_values("price")
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(sub["stateid"], sub["price"])
    ax.set_xlabel("Residential electricity price (cents per kWh)")
    ax.set_title(f"Residential electricity price by state, {latest}")
    _save(fig, "03_electricity_by_state.png")
    return sub


def plot_price_trends(elec: pd.DataFrame, gas: pd.DataFrame) -> None:
    """US and selected-state energy price trends over time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7))
    elec = elec.assign(date=pd.to_datetime(elec["period"]))
    gas = gas.assign(date=pd.to_datetime(gas["period"]))

    for sid in ["US", *TREND_STATES]:
        s = elec[elec["stateid"] == sid]
        ax1.plot(s["date"], s["price"], label=sid)
    ax1.set_ylabel("Cents per kWh")
    ax1.set_title("Residential electricity price (monthly)")
    ax1.legend()

    for area, label in [("NUS", "US"), *[(a, s) for s, a in TREND_STATES.items()]]:
        g = gas[gas["duoarea"] == area]
        ax2.plot(g["date"], g["value"], label=label)
    ax2.set_ylabel("Dollars per gallon")
    ax2.set_title("Regular gasoline retail price (weekly)")
    ax2.legend()
    _save(fig, "04_price_trends.png")


def rough_fuel_cost_per_mile(models: pd.DataFrame, elec: pd.DataFrame, gas: pd.DataFrame) -> None:
    """Back-of-envelope energy cost per mile at US average prices (not a TCO)."""
    pool = models[models["body_class"].isin(ANALYSIS_CLASSES)]
    ev_kwh = pool[pool["powertrain"] == "EV"]["kwh_per_100mi"].median()
    gas_mpg = pool[pool["powertrain"] == "Gas"]["mpg_or_mpge"].median()

    elec_us = elec[elec["stateid"] == "US"].sort_values("period").iloc[-1]
    gas_us = gas[gas["duoarea"] == "NUS"].sort_values("period").iloc[-1]
    ev_cpm = ev_kwh / 100 * elec_us["price"] / 100
    gas_cpm = gas_us["value"] / gas_mpg

    print("\nRough energy cost per mile at US average prices (home charging, no losses):")
    print(f"  EV:  median {ev_kwh:.1f} kWh/100mi x {elec_us['price']:.1f} c/kWh "
          f"({elec_us['period']}) = ${ev_cpm:.3f}/mile")
    print(f"  Gas: ${gas_us['value']:.2f}/gal ({gas_us['period']}) / median {gas_mpg:.0f} mpg "
          f"= ${gas_cpm:.3f}/mile")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    vehicles = load_vehicles(config.DATA_RAW / ZIP_NAME)
    models = pd.read_csv(config.DATA_CLEAN / f"vehicles_models_{DEFAULT_YEAR}.csv")
    elec = pd.read_csv(config.DATA_RAW / ELECTRICITY_CSV)
    gas = pd.read_csv(config.DATA_RAW / GASOLINE_CSV)
    states = pd.read_csv(STATE_MAP)["state"].tolist()

    counts = plot_models_per_year(vehicles)
    print("Distinct models per year:")
    print(counts.to_string())

    plot_ev_efficiency(models)

    by_state = plot_electricity_by_state(elec, states)
    print(f"\nElectricity price by state, {by_state['period'].iloc[0]} (cents/kWh):")
    print(f"  lowest:  {by_state.iloc[0]['stateid']} {by_state.iloc[0]['price']:.1f}")
    print(f"  median:  {by_state['price'].median():.1f}")
    print(f"  highest: {by_state.iloc[-1]['stateid']} {by_state.iloc[-1]['price']:.1f}")

    plot_price_trends(elec, gas)
    rough_fuel_cost_per_mile(models, elec, gas)


if __name__ == "__main__":
    main()