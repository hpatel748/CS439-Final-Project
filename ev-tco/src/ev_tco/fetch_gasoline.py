"""Download weekly retail regular gasoline prices from the EIA API.

Prices are dollars per gallon, reported for the US, regional (PADD) areas and
a few states and cities. The API key is read from the EIA_API_KEY variable
(.env file at the repo root, or the environment).

Usage:
    python -m ev_tco.fetch_gasoline
    python -m ev_tco.fetch_gasoline --start 2020-01-01 --force
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from ev_tco import config
from ev_tco.eia import fetch_all
from ev_tco.fetch_electricity import get_api_key

logger = logging.getLogger(__name__)

CSV_NAME = "gasoline_prices.csv"
ROUTE = "petroleum/pri/gnd/data"
DEFAULT_START = "2022-01-01"
PRODUCT = "EPMR"  # regular gasoline
PROCESS = "PTE"   # retail price, all sellers


def fetch_gasoline_prices(api_key: str, start: str) -> pd.DataFrame:
    """Fetch weekly retail regular gasoline prices for every area EIA reports."""
    params = {
        "frequency": "weekly",
        "data[0]": "value",
        "facets[product][]": [PRODUCT],
        "facets[process][]": [PROCESS],
        "start": start,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "sort[1][column]": "duoarea",
        "sort[1][direction]": "asc",
    }
    df = fetch_all(ROUTE, params, api_key)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    dupes = df.duplicated(["period", "duoarea"]).sum()
    if dupes:
        raise SystemExit(f"{dupes} duplicate (period, duoarea) rows: pagination order is unstable.")
    return df


def load_or_fetch(start: str, force: bool = False, dest_dir: Path = config.DATA_RAW) -> pd.DataFrame:
    """Return the gasoline price table, using the cached CSV unless force=True."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / CSV_NAME

    if dest.exists() and not force:
        logger.info("Using cached file %s (use --force to re-download)", dest)
        return pd.read_csv(dest)

    df = fetch_gasoline_prices(get_api_key(), start)
    df.to_csv(dest, index=False)
    logger.info("Saved %s", dest)
    return df


def summarize(df: pd.DataFrame) -> None:
    """Print the facts needed for the report's data and data-quality sections."""
    print(f"Rows x columns: {df.shape[0]:,} x {df.shape[1]}")
    print(f"Columns: {list(df.columns)}")
    print(f"Periods: {df['period'].min()} to {df['period'].max()}")
    print(f"Missing values: {df['value'].isna().sum()}")
    if "duoarea" in df.columns:
        print(f"Duplicate (period, duoarea) rows: {df.duplicated(['period', 'duoarea']).sum()}")
        name_col = "area-name" if "area-name" in df.columns else "duoarea"
        print("\nAreas reported:")
        print(df[["duoarea", name_col]].drop_duplicates().to_string(index=False))
    if "units" in df.columns:
        print(f"\nUnits: {df['units'].unique().tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START, help="first week, YYYY-MM-DD")
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summarize(load_or_fetch(args.start, force=args.force))


if __name__ == "__main__":
    main()