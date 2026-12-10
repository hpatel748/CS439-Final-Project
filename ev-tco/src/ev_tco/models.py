"""Compare TCO-gap prediction models with pair- and state-grouped CV."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ev_tco import config
from ev_tco.sensitivity import build_regression_observations, load_inputs

logger = logging.getLogger(__name__)

TARGET = "ev_minus_gas_tco"
NUMERIC_FEATURES = [
    "elec_cents_per_kwh",
    "gas_usd_per_gal",
    "miles_per_year",
    "ev_purchase_premium",
    "ev_kwh_per_100mi",
    "gas_mpg",
]
CATEGORICAL_FEATURES = ["vehicle_class"]
MODEL_NAMES = (
    "Intercept-only",
    "Mileage-only OLS",
    "OLS",
    "Ridge",
    "Random forest",
)
CV_GROUPS = ("pair", "state")
PAIR_LABEL_COLUMNS = ("ev_make", "ev_baseModel", "gas_make", "gas_baseModel")
RESULTS_PATH = config.DATA_CLEAN / "tco_model_comparison_results.csv"
PAIR_ERRORS_PATH = config.DATA_CLEAN / "tco_model_errors_by_pair.csv"
FIGURE_PATH = config.REPO_ROOT / "figures" / "06_tco_model_comparison.png"


def build_model_observations() -> pd.DataFrame:
    """Build five-year baseline rows with the requested model features."""
    pairs, models, energy, msrp, assumptions = load_inputs()
    observations = build_regression_observations(
        pairs, models, energy, msrp, assumptions
    )
    return observations.rename(
        columns={
            "ev_body_class": "vehicle_class",
            "kwh_per_100mi": "ev_kwh_per_100mi",
        }
    )


def _validate_observations(observations: pd.DataFrame, n_splits: int) -> pd.DataFrame:
    required = {
        "pair_id", "state", TARGET, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES,
    }
    missing = sorted(required - set(observations.columns))
    if missing:
        raise ValueError(f"Model observations are missing required columns: {missing}")
    if observations.empty:
        raise ValueError("Model observations must not be empty")

    data = observations.copy()
    value_columns = [TARGET, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, "pair_id", "state"]
    if data[value_columns].isna().any().any():
        raise ValueError("Model observations contain missing values")
    numeric = data[[TARGET, *NUMERIC_FEATURES]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Model observations contain non-finite numeric values")
    data["vehicle_class"] = data["vehicle_class"].astype(str)

    for group_column in ("pair_id", "state"):
        group_count = data[group_column].nunique()
        if group_count < n_splits:
            raise ValueError(
                f"At least {n_splits} distinct {group_column} groups are required; "
                f"found {group_count}"
            )
    return data


def _full_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "vehicle_class",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def _model_estimators() -> dict[str, BaseEstimator]:
    full_features = _full_preprocessor()
    return {
        "Intercept-only": DummyRegressor(strategy="mean"),
        "Mileage-only OLS": Pipeline([
            (
                "mileage",
                ColumnTransformer([
                    ("numeric", StandardScaler(), ["miles_per_year"]),
                ]),
            ),
            ("model", LinearRegression()),
        ]),
        "OLS": Pipeline([
            ("preprocess", full_features),
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline([
            ("preprocess", _full_preprocessor()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random forest": Pipeline([
            ("preprocess", _full_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=150,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]),
    }


def evaluate_models(
    observations: pd.DataFrame, n_splits: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return OOF metrics and pair-level errors for both grouped CV schemes."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    data = _validate_observations(observations, n_splits)
    features = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    target = data[TARGET].to_numpy(dtype=float)
    estimators = _model_estimators()
    result_rows = []
    pair_error_rows = []

    for cv_group in CV_GROUPS:
        group_column = "pair_id" if cv_group == "pair" else "state"
        groups = data[group_column].to_numpy()
        splitter = GroupKFold(n_splits=n_splits)
        for model_name, estimator in estimators.items():
            predictions = cross_val_predict(
                estimator,
                features,
                target,
                groups=groups,
                cv=splitter,
                n_jobs=1,
            )
            result_rows.append({
                "cv_group": cv_group,
                "model": model_name,
                "n_splits": n_splits,
                "n_observations": len(data),
                "rmse": float(np.sqrt(mean_squared_error(target, predictions))),
                "mae": float(mean_absolute_error(target, predictions)),
                "r2": float(r2_score(target, predictions)),
            })

            error_data = data[["pair_id", TARGET]].copy()
            error_data["prediction"] = predictions
            for pair_id, pair_rows in error_data.groupby("pair_id", sort=True):
                row = {
                    "cv_group": cv_group,
                    "model": model_name,
                    "pair_id": pair_id,
                    "n_observations": len(pair_rows),
                    "mae": float(mean_absolute_error(
                        pair_rows[TARGET], pair_rows["prediction"]
                    )),
                    "rmse": float(np.sqrt(mean_squared_error(
                        pair_rows[TARGET], pair_rows["prediction"]
                    ))),
                    "mean_error": float(
                        (pair_rows["prediction"] - pair_rows[TARGET]).mean()
                    ),
                }
                for column in PAIR_LABEL_COLUMNS:
                    if column in data.columns:
                        row[column] = data.loc[
                            data["pair_id"] == pair_id, column
                        ].iloc[0]
                pair_error_rows.append(row)

    return pd.DataFrame(result_rows), pd.DataFrame(pair_error_rows)


def plot_model_comparison(results: pd.DataFrame, output_path: Path) -> None:
    """Save RMSE and MAE comparisons for the two cross-validation schemes."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    model_positions = np.arange(len(MODEL_NAMES))
    width = 0.36
    colors = {"pair": "#4477AA", "state": "#EE7733"}

    for axis, metric, title in (
        (axes[0], "rmse", "Root mean squared error"),
        (axes[1], "mae", "Mean absolute error"),
    ):
        for index, cv_group in enumerate(CV_GROUPS):
            values = (
                results.loc[results["cv_group"] == cv_group]
                .set_index("model")
                .reindex(MODEL_NAMES)[metric]
            )
            axis.bar(
                model_positions + (index - 0.5) * width,
                values,
                width,
                label=f"Grouped by {cv_group}",
                color=colors[cv_group],
            )
        axis.set_title(title)
        axis.set_ylabel("TCO gap error ($)")
        axis.set_xticks(model_positions, MODEL_NAMES, rotation=20, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False)

    figure.suptitle("Five-year TCO-gap model comparison")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare five-year TCO-gap models with grouped cross-validation"
    )
    parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    observations = build_model_observations()
    results, pair_errors = evaluate_models(observations)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    pair_errors.to_csv(PAIR_ERRORS_PATH, index=False)
    plot_model_comparison(results, FIGURE_PATH)

    logger.info("Saved model metrics to %s", RESULTS_PATH)
    logger.info("Saved per-pair errors to %s", PAIR_ERRORS_PATH)
    logger.info("Saved comparison figure to %s", FIGURE_PATH)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
