"""Download the FuelEconomy.gov vehicles dataset and print a quick summary.

Usage:
    python -m ev_tco.fetch_vehicles           # download if not already cached
    python -m ev_tco.fetch_vehicles --force   # re-download
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import requests

from ev_tco import config

logger = logging.getLogger(__name__)

ZIP_NAME = "vehicles.csv.zip"


def download_vehicles(dest_dir: Path = config.DATA_RAW, force: bool = False) -> Path:
    """Download the zipped vehicles CSV into dest_dir and return its path.

    The file is cached: an existing download is reused unless force=True.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / ZIP_NAME

    if dest.exists() and not force:
        logger.info("Using cached file %s (use --force to re-download)", dest)
        return dest

    logger.info("Downloading %s", config.VEHICLES_URL)
    response = requests.get(config.VEHICLES_URL, timeout=config.REQUEST_TIMEOUT_SECONDS)
    response.raise_for_status()
    dest.write_bytes(response.content)
    logger.info("Saved %s (%.1f MB)", dest, len(response.content) / 1e6)
    return dest


def load_vehicles(path: Path) -> pd.DataFrame:
    """Read the zipped vehicles CSV into a DataFrame."""
    return pd.read_csv(path, low_memory=False)


def summarize(df: pd.DataFrame) -> None:
    """Print the basic facts needed for the report's 'size and structure' section."""
    print(f"Rows x columns: {df.shape[0]:,} x {df.shape[1]}")
    print(f"Model years: {df['year'].min()} to {df['year'].max()}")
    print("\nFuel type counts (top 10):")
    print(df["fuelType"].value_counts().head(10).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    path = download_vehicles(force=args.force)
    summarize(load_vehicles(path))


if __name__ == "__main__":
    main()
