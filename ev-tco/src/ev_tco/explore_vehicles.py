"""First look at the vehicles data: EV vs gas counts per year and data quality.

Usage:
    python -m ev_tco.explore_vehicles
"""
from __future__ import annotations

import pandas as pd

from ev_tco import config
from ev_tco.fetch_vehicles import ZIP_NAME, load_vehicles

GAS_FUEL_TYPES = ["Regular", "Premium", "Midgrade"]
EV_FUEL_TYPE = "Electricity"
FIRST_YEAR = 2015
KEY_COLUMNS = ["comb08", "combE", "VClass", "make", "model", "year"]


def main() -> None:
    df = load_vehicles(config.DATA_RAW / ZIP_NAME)
    ev = df[df["fuelType"] == EV_FUEL_TYPE]
    gas = df[df["fuelType"].isin(GAS_FUEL_TYPES)]
    recent = lambda d: d[d["year"] >= FIRST_YEAR]

    print("Configurations per model year (pure EV vs pure gasoline):")
    counts = pd.DataFrame({
        "ev": recent(ev).groupby("year").size(),
        "gas": recent(gas).groupby("year").size(),
    })
    print(counts.to_string())

    print(f"\nDistinct EV make/model pairs, {FIRST_YEAR}+: "
          f"{recent(ev)[['make', 'model']].drop_duplicates().shape[0]}")

    print("\nMissing share in key columns (EV rows):")
    print(ev[KEY_COLUMNS].isna().mean().round(3).to_string())

    print("\nDuplicate make/model/year rows (multiple trims or transmissions):")
    print(f"  EV: {ev.duplicated(['make', 'model', 'year']).sum()}, "
          f"gas: {gas.duplicated(['make', 'model', 'year']).sum()}")

    print(f"\nVehicle classes, EVs {FIRST_YEAR}+:")
    print(recent(ev)["VClass"].value_counts().to_string())
    print(f"\nVehicle classes, gas {FIRST_YEAR}+ (top 15):")
    print(recent(gas)["VClass"].value_counts().head(15).to_string())

    print("\nEV efficiency summary (comb08 = MPGe, combE = kWh/100 mi):")
    print(recent(ev)[["comb08", "combE"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()