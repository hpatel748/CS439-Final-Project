"""Validate the hand-entered input files and print them for sharing.

Checks data/manual/msrp_manual.csv and data/manual/cost_assumptions.csv:
every price and value is numeric, and every row has a trim, a source URL and
an access date. Then reports which pairs are fully priced, and prints both
files so they can be pasted into a chat or an email.

Usage:
    python -m ev_tco.check_inputs              # check pairs 1 to 10
    python -m ev_tco.check_inputs --pairs 18   # check all pairs
"""
from __future__ import annotations

import argparse

import pandas as pd

from ev_tco import config

MANUAL = config.REPO_ROOT / "data" / "manual"
KEY = ["make", "baseModel", "body_class", "powertrain"]


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def check_msrp(msrp: pd.DataFrame) -> list[str]:
    """Return a list of problems with the MSRP file (empty if it is fine)."""
    problems = []
    for row in msrp.itertuples():
        name = f"{row.make} {row.baseModel} ({row.powertrain})"
        price = pd.to_numeric(row.base_msrp, errors="coerce")
        if pd.isna(price) or price <= 0:
            continue  # unpriced rows are reported separately, not as errors
        if pd.isna(row.trim) or str(row.trim).strip() == "":
            problems.append(f"{name}: price entered but trim is blank")
        if not str(row.source_url).startswith("http"):
            problems.append(f"{name}: source_url missing or not a link")
        if pd.isna(row.date_accessed) or str(row.date_accessed).strip() == "":
            problems.append(f"{name}: date_accessed is blank")
    return problems


def check_assumptions(assumptions: pd.DataFrame) -> list[str]:
    problems = []
    for row in assumptions.itertuples():
        name = f"{row.parameter} ({row.powertrain})"
        if pd.isna(pd.to_numeric(row.value, errors="coerce")):
            problems.append(f"{name}: value missing or not a number")
        elif not str(row.source_url).startswith("http"):
            problems.append(f"{name}: source_url missing or not a link")
        elif pd.isna(row.date_accessed) or str(row.date_accessed).strip() == "":
            problems.append(f"{name}: date_accessed is blank")
    return problems


def pair_status(pairs: pd.DataFrame, msrp: pd.DataFrame) -> pd.DataFrame:
    """For each pair, whether both its EV and gas vehicle have a price."""
    priced = msrp.assign(price=pd.to_numeric(msrp["base_msrp"], errors="coerce"))
    priced = priced[priced["price"] > 0][KEY].assign(has_price=True)

    def has(prefix: str, powertrain: str) -> pd.Series:
        left = pairs.rename(columns={f"{prefix}_make": "make", f"{prefix}_baseModel": "baseModel",
                                     f"{prefix}_body_class": "body_class"}).assign(powertrain=powertrain)
        return left.merge(priced, on=KEY, how="left")["has_price"].fillna(False).astype(bool).values

    out = pairs[["pair_id", "ev_make", "ev_baseModel", "gas_make", "gas_baseModel"]].copy()
    out["ev_priced"], out["gas_priced"] = has("ev", "EV"), has("gas", "Gas")
    out["complete"] = out["ev_priced"] & out["gas_priced"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=10, help="check pair_id 1..N")
    args = parser.parse_args()

    msrp = pd.read_csv(MANUAL / "msrp_manual.csv")
    assumptions = pd.read_csv(MANUAL / "cost_assumptions.csv")
    pairs = pd.read_csv(MANUAL / "pairs_interim.csv")
    pairs = pairs[pairs["pair_id"] <= args.pairs]

    problems = check_msrp(msrp) + check_assumptions(assumptions)
    status = pair_status(pairs, msrp)

    print("=== CHECK ===")
    print(f"Pairs fully priced: {int(status['complete'].sum())} of {len(status)}")
    print(status.to_string(index=False))
    print(f"\nProblems found: {len(problems)}")
    for p in problems:
        print(f"  - {p}")

    print("\n=== msrp_manual.csv ===")
    print(msrp.to_csv(index=False))
    print("=== cost_assumptions.csv ===")
    print(assumptions.to_csv(index=False))


if __name__ == "__main__":
    main()