"""Shared paths and constants. Import from here instead of hardcoding paths."""
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]

# Load secrets such as the EIA key from <repo root>/.env (git-ignored).
# Real environment variables take precedence over the file.
load_dotenv(REPO_ROOT / ".env")
DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_CLEAN = REPO_ROOT / "data" / "clean"

# FuelEconomy.gov (DOE/EPA). If this URL moves, copy the current link from
# https://www.fueleconomy.gov/feg/download.shtml
VEHICLES_URL = "https://www.fueleconomy.gov/feg/epadata/vehicles.csv.zip"

REQUEST_TIMEOUT_SECONDS = 60

# EIA Open Data API v2 (free key: https://www.eia.gov/opendata/)
EIA_BASE_URL = "https://api.eia.gov/v2"
EIA_API_KEY_ENV = "EIA_API_KEY"
EIA_PAGE_SIZE = 5000  # API maximum rows per request
ELECTRICITY_START = "2022-01"  # first month to download