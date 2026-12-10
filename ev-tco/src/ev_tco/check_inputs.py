"""Validate hand-entered prices and assumptions before the TCO analysis.

Usage:
    python -m ev_tco.check_inputs --pairs 18
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from ev_tco import config
from ev_tco.manual_inputs import filter_analysis_pairs, read_manual_csv

MANUAL = config.REPO_ROOT / "data" / "manual"
KEY = ["make", "baseModel", "body_class", "powertrain"]
MSRP_COLUMNS = [*KEY, "trim", "base_msrp", "source_url", "date_accessed"]
ASSUMPTION_COLUMNS = ["parameter", "powertrain", "value", "unit", "source_url", "date_accessed"]
POWERTRAINS = ("EV", "Gas")
PARAMETERS = (
    "maintenance_cost",
    "insurance_cost",
    "resale_fraction_5yr",
    "resale_fraction_8yr_optimistic",
    "resale_fraction_8yr_pessimistic",
)
ASSUMPTION_UNITS = {
    "maintenance_cost": "dollars_per_mile",
    "insurance_cost": "dollars_per_year",
    "resale_fraction_5yr": "fraction_of_msrp",
    "resale_fraction_8yr_optimistic": "fraction_of_msrp",
    "resale_fraction_8yr_pessimistic": "fraction_of_msrp",
}


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def check_msrp(msrp: pd.DataFrame) -> list[str]:
    """Return a list of problems with the MSRP file (empty if it is fine)."""
    problems: list[str] = []
    if msrp.empty:
        return ["No MSRP rows found; add sourced prices for the vehicles in the selected pairs."]

    duplicates = msrp.duplicated(KEY, keep=False)
    if duplicates.any():
        problems.append(f"Duplicate vehicle price rows: {msrp.loc[duplicates, KEY].to_dict('records')}")

    for row in msrp.itertuples():
        name = f"{row.make} {row.baseModel} ({row.powertrain})"
        for column in KEY:
            if _blank(pd.Series([getattr(row, column)])).iloc[0]:
                problems.append(f"{name}: {column} is blank")
        if row.powertrain not in POWERTRAINS:
            problems.append(f"{name}: powertrain must be EV or Gas")
        if _blank(pd.Series([row.base_msrp])).iloc[0]:
            continue
        price = pd.to_numeric(row.base_msrp, errors="coerce")
        if pd.isna(price) or price <= 0:
            problems.append(f"{name}: base_msrp must be a positive number")
            continue
        if _blank(pd.Series([row.trim])).iloc[0]:
            problems.append(f"{name}: price entered but trim is blank")
        if not str(row.source_url).startswith(("http://", "https://")):
            problems.append(f"{name}: source_url missing or not a link")
        if _blank(pd.Series([row.date_accessed])).iloc[0]:
            problems.append(f"{name}: date_accessed is blank")
    return problems


def check_assumptions(assumptions: pd.DataFrame) -> list[str]:
    problems: list[str] = []
    if assumptions.empty:
        return ["No cost assumptions found."]

    duplicates = assumptions.duplicated(["parameter", "powertrain"], keep=False)
    if duplicates.any():
        problems.append(
            "Duplicate assumptions: "
            f"{assumptions.loc[duplicates, ['parameter', 'powertrain']].to_dict('records')}"
        )

    expected = {(parameter, powertrain) for parameter in PARAMETERS for powertrain in POWERTRAINS}
    actual = set(zip(assumptions["parameter"], assumptions["powertrain"]))
    for parameter, powertrain in sorted(expected - actual):
        problems.append(f"{parameter} ({powertrain}): assumption row missing")
    for parameter, powertrain in sorted(actual - expected, key=str):
        problems.append(f"{parameter} ({powertrain}): unexpected assumption")

    for row in assumptions.itertuples():
        name = f"{row.parameter} ({row.powertrain})"
        value = pd.to_numeric(row.value, errors="coerce")
        if pd.isna(value):
            problems.append(f"{name}: value missing or not a number")
        elif row.parameter in {"maintenance_cost", "insurance_cost"} and value < 0:
            problems.append(f"{name}: value cannot be negative")
        elif row.parameter.startswith("resale_fraction_") and not 0 <= value <= 1:
            problems.append(f"{name}: resale fraction must be between 0 and 1")
        if row.parameter in ASSUMPTION_UNITS and row.unit != ASSUMPTION_UNITS[row.parameter]:
            problems.append(f"{name}: unit must be {ASSUMPTION_UNITS[row.parameter]}")
        if not str(row.source_url).startswith(("http://", "https://")):
            problems.append(f"{name}: source_url missing or not a link")
        if _blank(pd.Series([row.date_accessed])).iloc[0]:
            problems.append(f"{name}: date_accessed is blank")
    return problems


def pair_status(pairs: pd.DataFrame, msrp: pd.DataFrame) -> pd.DataFrame:
    """For each pair, whether both its EV and gas vehicle have a price."""
    pairs = filter_analysis_pairs(pairs)
    priced = msrp.assign(price=pd.to_numeric(msrp["base_msrp"], errors="coerce"))
    priced = priced[priced["price"] > 0][KEY].drop_duplicates().assign(has_price=True)

    def has(prefix: str, powertrain: str) -> pd.Series:
        left = pairs.rename(columns={f"{prefix}_make": "make", f"{prefix}_baseModel": "baseModel",
                                     f"{prefix}_body_class": "body_class"}).assign(powertrain=powertrain)
        return left.merge(priced, on=KEY, how="left")["has_price"].fillna(False).astype(bool).values

    out = pairs[["pair_id", "ev_make", "ev_baseModel", "gas_make", "gas_baseModel"]].copy()
    out["ev_priced"], out["gas_priced"] = has("ev", "EV"), has("gas", "Gas")
    out["complete"] = out["ev_priced"] & out["gas_priced"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs", type=int, default=18,
        help="check pair_id values up to N; excluded pairs are ignored",
    )
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be at least 1")

    try:
        msrp = read_manual_csv(MANUAL / "msrp_manual.csv", MSRP_COLUMNS)
        assumptions = read_manual_csv(MANUAL / "cost_assumptions.csv", ASSUMPTION_COLUMNS)
        pairs = read_manual_csv(
            MANUAL / "pairs_interim.csv",
            ["pair_id", "ev_make", "ev_baseModel", "ev_body_class",
             "gas_make", "gas_baseModel", "gas_body_class", "include_in_analysis"],
        )
    except ValueError as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1
    pairs = pairs[pairs["pair_id"] <= args.pairs]

    problems = check_msrp(msrp) + check_assumptions(assumptions)
    status = pair_status(pairs, msrp)
    for row in status[~status["complete"]].itertuples():
        missing = []
        if not row.ev_priced:
            missing.append(f"EV {row.ev_make} {row.ev_baseModel}")
        if not row.gas_priced:
            missing.append(f"gas {row.gas_make} {row.gas_baseModel}")
        problems.append(f"Pair {row.pair_id}: missing sourced MSRP for {', '.join(missing)}")

    print("=== CHECK ===")
    print(f"Pairs fully priced: {int(status['complete'].sum())} of {len(status)}")
    print(status.to_string(index=False))
    print(f"\nProblems found: {len(problems)}")
    for p in problems:
        print(f"  - {p}")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())