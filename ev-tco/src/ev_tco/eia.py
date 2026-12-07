"""Small helper for paginated requests to the EIA Open Data API v2."""
from __future__ import annotations

import logging

import pandas as pd
import requests

from ev_tco import config

logger = logging.getLogger(__name__)


def fetch_all(route: str, params: dict, api_key: str) -> pd.DataFrame:
    """Fetch every row of an EIA v2 data route, following pagination.

    route: path under the API root, e.g. "petroleum/pri/gnd/data".
    params: query parameters (frequency, data[0], facets, start, ...).
    The API key is never logged, and is removed from error messages.
    """
    url = f"{config.EIA_BASE_URL}/{route.strip('/')}/"
    rows: list[dict] = []
    offset = 0
    while True:
        query = {
            **params,
            "api_key": api_key,
            "offset": offset,
            "length": config.EIA_PAGE_SIZE,
        }
        response = requests.get(url, params=query, timeout=config.REQUEST_TIMEOUT_SECONDS)
        try:
            response.raise_for_status()
        except requests.HTTPError:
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