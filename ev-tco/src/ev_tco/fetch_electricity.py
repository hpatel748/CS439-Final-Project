"""Download monthly residential electricity prices by state from the EIA API.

Prices are in cents per kWh. The API key is read from the EIA_API_KEY
variable (set in a .env file at the repo root, or in the environment) and is
never logged or written to disk.

Usage:
    echo 'EIA_API_KEY=your_key_here' > .env
    python -m ev_tco.fetch_electricity
    python -m ev_tco.fetch_electricity --start 2020-01 --force
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import pandas as pd
import requests

from ev_tco import config

logger = logging.getLogger(__name__)

CSV_NAME = "electricity_prices.csv"
ENDPOINT = f"{config.EIA_BASE_URL}/electricity/retail-sales/data/"


def get_api_key() -> str:
    """Return the EIA API key from the environment or exit with instructions."""
    key = os.environ.get(config.EIA_API_KEY_ENV)
    if not key:
        raise SystemExit(
            f"Missing API key. Request one at https://www.eia.gov/opendata/ "
            f"and add {config.EIA_API_KEY_ENV}=your_key to a .env file in the repo root."
        )
    return key


def fetch_electricity_prices(api_key: str, start: str, sector: str = "RES") -> pd.DataFrame:
    """Fetch monthly average retail electricity prices, following pagination.

    sector: EIA sector id ("RES" residential, "COM" commercial, "IND" industrial).
    """
    rows: list[dict] = []
    offset = 0
    while True:
        params = {
            "api_key": api_key,
            "frequency": "monthly",
            "data[0]": "price",
            "facets[sectorid][]": [sector],
            "start": start,
            "sort[0][column]": "period",
            "sort[0][direction]": "asc",
            "offset": offset,
            "length": config.EIA_PAGE_SIZE,
        }
        response = requests.get(ENDPOINT, params=params, timeout=config.REQUEST_TIMEOUT_SECONDS)
        try:
            response.raise_for_status()
        except requests.HTTPError:
            # Re-raise without the original message, which contains the URL and API key.
            raise SystemExit(f"EIA API request failed with HTTP {response.status_code}.") from None

        payload = response.json()["response"]
        batch = payload["data"]
        rows.extend(batch)
        total = int(payload["total"])
        offset += len(batch)
        logger.info("Fetched %d of %d rows", offset, total)
        if not batch or offset >= total:
            break

    return pd.DataFrame(rows)


def load_or_fetch(start: str, force: bool = False, dest_dir: Path = config.DATA_RAW) -> pd.DataFrame:
    """Return the electricity price table, using the cached CSV unless force=True."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / CSV_NAME

    if dest.exists() and not force:
        logger.info("Using cached file %s (use --force to re-download)", dest)
        return pd.read_csv(dest)

    df = fetch_electricity_prices(get_api_key(), start)
    df.to_csv(dest, index=False)
    logger.info("Saved %s", dest)
    return df


def summarize(df: pd.DataFrame) -> None:
    """Print the facts needed for the report's data and data-quality sections."""
    print(f"Rows x columns: {df.shape[0]:,} x {df.shape[1]}")
    print(f"Columns: {list(df.columns)}")
    print(f"Periods: {df['period'].min()} to {df['period'].max()}")
    print(f"Distinct state/region ids: {df['stateid'].nunique()}")
    print(f"Missing price values: {df['price'].isna().sum()}")
    print(f"Duplicate (period, stateid) rows: {df.duplicated(['period', 'stateid']).sum()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=config.ELECTRICITY_START, help="first month, YYYY-MM")
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    summarize(load_or_fetch(args.start, force=args.force))


if __name__ == "__main__":
    main()