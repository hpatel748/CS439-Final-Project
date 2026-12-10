"""Helpers for reading the project’s manually curated CSV inputs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def read_manual_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Read a manual CSV and report missing files, empty files, or missing columns."""
    if not path.is_file():
        raise ValueError(f"Required input file not found: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        columns = ", ".join(required_columns)
        raise ValueError(f"{path} is empty; add a CSV header with these columns: {columns}") from exc

    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    return df


def filter_analysis_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Keep only pair rows explicitly included in the analysis, when flagged."""
    if "include_in_analysis" not in pairs.columns:
        return pairs.copy()

    include = pairs["include_in_analysis"]
    if include.isna().any():
        raise ValueError("include_in_analysis must contain only true or false")
    normalized = include.astype(str).str.strip().str.lower()
    invalid = ~normalized.isin({"true", "false"})
    if invalid.any():
        raise ValueError("include_in_analysis must contain only true or false")
    return pairs.loc[normalized == "true"].copy()
