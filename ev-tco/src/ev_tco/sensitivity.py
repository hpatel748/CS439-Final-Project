"""Run five-year TCO sensitivities, a signed-rank test, and descriptive OLS."""
from __future__ import annotations

import argparse
import logging
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import probplot, wilcoxon

from ev_tco import config
from ev_tco.check_inputs import (
    ASSUMPTION_COLUMNS,
    MANUAL,
    MSRP_COLUMNS,
    check_assumptions,
    check_msrp,
    pair_status,
)
from ev_tco.clean_vehicles import DEFAULT_YEAR
from ev_tco.manual_inputs import filter_analysis_pairs, read_manual_csv
from ev_tco.tco import ENERGY_PATH, PAIRS_PATH, calculate_tco

logger = logging.getLogger(__name__)

MILES_PER_YEAR = 12_000
REGRESSION_MILE_LEVELS = (6_000, 9_000, 12_000, 15_000, 18_000)
BASELINE_SCENARIO = "baseline_credit_0"
SENSITIVITY_SCENARIOS = (
    BASELINE_SCENARIO,
    "insurance_gap_zero",
    "resale_equal_50_50",
    "maintenance_gap_zero",
    "gas_price_3_00",
    "gas_price_4_50",
    "federal_credit_7500_hypothetical",
)
PAIR_COLUMNS = ["pair_id", "ev_make", "ev_baseModel", "gas_make", "gas_baseModel"]
REGRESSION_FEATURES = [
    "ev_purchase_premium",
    "elec_cents_per_kwh",
    "gas_usd_per_gal",
    "miles_per_year",
]


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and validate the manual and generated inputs needed for TCO."""
    msrp = read_manual_csv(MANUAL / "msrp_manual.csv", MSRP_COLUMNS)
    assumptions = read_manual_csv(MANUAL / "cost_assumptions.csv", ASSUMPTION_COLUMNS)
    pairs = read_manual_csv(
        PAIRS_PATH,
        ["pair_id", "ev_make", "ev_baseModel", "ev_body_class",
         "gas_make", "gas_baseModel", "gas_body_class", "include_in_analysis"],
    )
    problems = check_msrp(msrp) + check_assumptions(assumptions)
    status = pair_status(pairs, msrp)
    if not status["complete"].all():
        missing_ids = status.loc[~status["complete"], "pair_id"].tolist()
        problems.append(f"Missing sourced MSRP for one or more pairs: {missing_ids}")
    if problems:
        raise ValueError("Invalid TCO inputs:\n- " + "\n- ".join(problems))

    models = pd.read_csv(config.DATA_CLEAN / f"vehicles_models_{DEFAULT_YEAR}.csv")
    energy = pd.read_csv(ENERGY_PATH)
    return filter_analysis_pairs(pairs), models, energy, msrp, assumptions


def scenario_inputs(
    assumptions: pd.DataFrame, energy: pd.DataFrame, scenario: str
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Return one-at-a-time inputs and the EV purchase-credit adjustment."""
    scenario_assumptions = assumptions.copy()
    scenario_energy = energy.copy()
    credit = 0.0

    if scenario == "insurance_gap_zero":
        gas_rate = scenario_assumptions.loc[
            (scenario_assumptions["parameter"] == "insurance_cost")
            & (scenario_assumptions["powertrain"] == "Gas"),
            "value",
        ].iloc[0]
        scenario_assumptions.loc[
            (scenario_assumptions["parameter"] == "insurance_cost")
            & (scenario_assumptions["powertrain"] == "EV"),
            "value",
        ] = gas_rate
    elif scenario == "resale_equal_50_50":
        mask = scenario_assumptions["parameter"] == "resale_fraction_5yr"
        scenario_assumptions.loc[mask, "value"] = 0.50
    elif scenario == "maintenance_gap_zero":
        gas_rate = scenario_assumptions.loc[
            (scenario_assumptions["parameter"] == "maintenance_cost")
            & (scenario_assumptions["powertrain"] == "Gas"),
            "value",
        ].iloc[0]
        scenario_assumptions.loc[
            (scenario_assumptions["parameter"] == "maintenance_cost")
            & (scenario_assumptions["powertrain"] == "EV"),
            "value",
        ] = gas_rate
    elif scenario == "gas_price_3_00":
        scenario_energy["gas_usd_per_gal"] = 3.00
    elif scenario == "gas_price_4_50":
        scenario_energy["gas_usd_per_gal"] = 4.50
    elif scenario == "federal_credit_7500_hypothetical":
        credit = 7_500.0
    elif scenario != BASELINE_SCENARIO:
        raise ValueError(f"Unknown sensitivity scenario: {scenario}")

    return scenario_assumptions, scenario_energy, credit


def calculate_sensitivity_scenario(
    pairs: pd.DataFrame,
    models: pd.DataFrame,
    energy: pd.DataFrame,
    msrp: pd.DataFrame,
    assumptions: pd.DataFrame,
    miles_per_year: int,
    scenario: str,
) -> pd.DataFrame:
    """Calculate five-year state TCO gaps for one sensitivity scenario."""
    scenario_assumptions, scenario_energy, credit = scenario_inputs(
        assumptions, energy, scenario
    )
    result = calculate_tco(
        pairs,
        models,
        scenario_energy,
        msrp,
        scenario_assumptions,
        miles_per_year=miles_per_year,
        ownership_years=(5,),
    )
    if credit:
        result["ev_total_tco"] -= credit
        result["tco_savings_gas_minus_ev"] = (
            result["gas_total_tco"] - result["ev_total_tco"]
        )
        result["ev_lower_tco"] = result["tco_savings_gas_minus_ev"] > 0
    result["sensitivity_scenario"] = scenario
    result["ev_minus_gas_tco"] = result["ev_total_tco"] - result["gas_total_tco"]
    return result


def summarize_pair_sensitivities(results: pd.DataFrame) -> pd.DataFrame:
    """Summarize each scenario and pair over the 49 headline states."""
    core = results.loc[~results["low_confidence"]].copy()
    summary = core.groupby(
        ["sensitivity_scenario", *PAIR_COLUMNS],
        as_index=False,
    ).agg(
        states_in_summary=("state", "nunique"),
        median_ev_minus_gas_tco=("ev_minus_gas_tco", "median"),
        min_state_ev_minus_gas_tco=("ev_minus_gas_tco", "min"),
        max_state_ev_minus_gas_tco=("ev_minus_gas_tco", "max"),
        states_ev_cheaper=("ev_minus_gas_tco", lambda values: int((values < 0).sum())),
    )
    baseline = summary.loc[
        summary["sensitivity_scenario"] == BASELINE_SCENARIO,
        ["pair_id", "median_ev_minus_gas_tco"],
    ].rename(columns={"median_ev_minus_gas_tco": "baseline_median_ev_minus_gas_tco"})
    summary = summary.merge(baseline, on="pair_id", validate="many_to_one")
    summary["pair_sign_flipped_vs_baseline"] = (
        np.sign(summary["median_ev_minus_gas_tco"])
        != np.sign(summary["baseline_median_ev_minus_gas_tco"])
    )
    return summary


def summarize_scenarios(pair_summary: pd.DataFrame) -> pd.DataFrame:
    """Compare scenario medians across the 17 pair-level state medians."""
    summary = pair_summary.groupby("sensitivity_scenario", as_index=False).agg(
        median_of_pair_medians=("median_ev_minus_gas_tco", "median"),
        min_pair_median=("median_ev_minus_gas_tco", "min"),
        max_pair_median=("median_ev_minus_gas_tco", "max"),
        pairs_ev_cheaper_at_median=("median_ev_minus_gas_tco", lambda values: int((values < 0).sum())),
        pairs_gas_cheaper_at_median=("median_ev_minus_gas_tco", lambda values: int((values > 0).sum())),
        pairs_flipped_vs_baseline=("pair_sign_flipped_vs_baseline", "sum"),
    )
    baseline_median = summary.loc[
        summary["sensitivity_scenario"] == BASELINE_SCENARIO,
        "median_of_pair_medians",
    ].iloc[0]
    summary["overall_median_sign_flipped"] = (
        np.sign(summary["median_of_pair_medians"]) != np.sign(baseline_median)
    )
    return summary


def run_wilcoxon(pair_summary: pd.DataFrame) -> dict[str, float | int | str]:
    """Run an exact two-sided signed-rank test on the 17 baseline pair medians."""
    medians = pair_summary.loc[
        pair_summary["sensitivity_scenario"] == BASELINE_SCENARIO,
        "median_ev_minus_gas_tco",
    ]
    if medians.empty or medians.eq(0).any():
        raise ValueError("Wilcoxon test requires nonempty, nonzero pair-level medians")
    test = wilcoxon(medians, alternative="two-sided", method="exact")
    return {
        "n_pairs": int(medians.size),
        "wilcoxon_statistic": float(test.statistic),
        "p_value_two_sided_exact": float(test.pvalue),
        "alternative": "two-sided test of pair-level differences centered at zero",
        "scope": "Conditions on the sourced baseline assumptions; pair observations are dependent.",
    }


def build_regression_observations(
    pairs: pd.DataFrame,
    models: pd.DataFrame,
    energy: pd.DataFrame,
    msrp: pd.DataFrame,
    assumptions: pd.DataFrame,
) -> pd.DataFrame:
    """Build baseline 5-year observations across states and mileage levels."""
    observations = []
    for miles in REGRESSION_MILE_LEVELS:
        result = calculate_tco(
            pairs,
            models,
            energy,
            msrp,
            assumptions,
            miles_per_year=miles,
            ownership_years=(5,),
        )
        result = result.loc[~result["low_confidence"]].copy()
        result["ev_purchase_premium"] = result["ev_msrp"] - result["gas_msrp"]
        result["ev_minus_gas_tco"] = result["ev_total_tco"] - result["gas_total_tco"]
        observations.append(result[[
            "pair_id", "state", "ev_make", "ev_baseModel", "gas_make",
            "gas_baseModel", "ev_body_class", "miles_per_year",
            "ev_purchase_premium", "elec_cents_per_kwh", "gas_usd_per_gal",
            "kwh_per_100mi", "gas_mpg", "ev_minus_gas_tco",
        ]])
    return pd.concat(observations, ignore_index=True)


def fit_descriptive_ols(observations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """Fit OLS with an intercept and return coefficients, residuals, and fit stats."""
    x = observations[REGRESSION_FEATURES].astype(float)
    y = observations["ev_minus_gas_tco"].astype(float)
    design = np.column_stack([np.ones(len(x)), x.to_numpy()])
    coefficients, _, rank, _ = np.linalg.lstsq(design, y.to_numpy(), rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Regression design matrix is rank deficient")

    fitted = design @ coefficients
    residuals = y.to_numpy() - fitted
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y.to_numpy() - y.mean()) ** 2))
    r_squared = 1 - ss_res / ss_tot if ss_tot else float("nan")
    n_observations, n_parameters = design.shape
    adjusted_r_squared = (
        1 - (1 - r_squared) * (n_observations - 1) / (n_observations - n_parameters)
    )

    observations = observations.copy()
    observations["fitted_ev_minus_gas_tco"] = fitted
    observations["residual_ev_minus_gas_tco"] = residuals
    terms = ["intercept", *REGRESSION_FEATURES]
    units = [
        "dollars",
        "dollars_per_dollar_of_ev_purchase_premium",
        "dollars_per_cent_per_kwh",
        "dollars_per_dollar_per_gallon",
        "dollars_per_annual_mile",
    ]
    coefficients_table = pd.DataFrame({
        "term": terms,
        "coefficient": coefficients,
        "unit": units,
    })
    fit_stats = {
        "n_observations": int(n_observations),
        "n_pairs": int(observations["pair_id"].nunique()),
        "n_states": int(observations["state"].nunique()),
        "n_mileage_levels": int(observations["miles_per_year"].nunique()),
        "r_squared": float(r_squared),
        "adjusted_r_squared": float(adjusted_r_squared),
    }
    return coefficients_table, observations, fit_stats


def save_residual_plot(observations: pd.DataFrame, path) -> None:
    """Save residual-versus-fitted and normal Q-Q diagnostic plots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    residuals = observations["residual_ev_minus_gas_tco"]
    fitted = observations["fitted_ev_minus_gas_tco"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(fitted, residuals, alpha=0.18, s=12)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set(title="Residuals vs. fitted", xlabel="Fitted EV minus gas TCO ($)",
                ylabel="Residual ($)")

    probplot(residuals, dist="norm", plot=axes[1])
    axes[1].set_title("Residual normal Q-Q plot")
    figure.suptitle("Descriptive 5-year TCO regression diagnostics")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--miles", type=int, default=MILES_PER_YEAR, help="headline miles per year")
    args = parser.parse_args()
    if args.miles <= 0:
        parser.error("--miles must be a positive integer")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        pairs, models, energy, msrp, assumptions = load_inputs()
        results = pd.concat(
            [
                calculate_sensitivity_scenario(
                    pairs, models, energy, msrp, assumptions, args.miles, scenario
                )
                for scenario in SENSITIVITY_SCENARIOS
            ],
            ignore_index=True,
        )
        pair_summary = summarize_pair_sensitivities(results)
        scenario_summary = summarize_scenarios(pair_summary)
        wilcoxon_result = run_wilcoxon(pair_summary)

        observations = build_regression_observations(
            pairs, models, energy, msrp, assumptions
        )
        coefficients, observations, fit_stats = fit_descriptive_ols(observations)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Sensitivity input error: {exc}", file=sys.stderr)
        return 1

    config.DATA_CLEAN.mkdir(parents=True, exist_ok=True)
    pair_output = config.DATA_CLEAN / f"tco_5yr_sensitivity_pairs_{args.miles}mi.csv"
    scenario_output = config.DATA_CLEAN / f"tco_5yr_sensitivity_summary_{args.miles}mi.csv"
    wilcoxon_output = config.DATA_CLEAN / f"tco_wilcoxon_5yr_{args.miles}mi.csv"
    regression_output = config.DATA_CLEAN / f"tco_regression_coefficients_{args.miles}mi.csv"
    observations_output = config.DATA_CLEAN / f"tco_regression_observations_{args.miles}mi.csv"
    residual_plot = config.REPO_ROOT / "figures" / "05_tco_regression_residuals.png"

    pair_summary.to_csv(pair_output, index=False)
    scenario_summary.to_csv(scenario_output, index=False)
    pd.DataFrame([wilcoxon_result]).to_csv(wilcoxon_output, index=False)
    coefficients.assign(**fit_stats).to_csv(regression_output, index=False)
    observations.to_csv(observations_output, index=False)
    save_residual_plot(observations, residual_plot)
    logger.info("Saved %s", pair_output)
    logger.info("Saved %s", scenario_output)
    logger.info("Saved %s", wilcoxon_output)
    logger.info("Saved %s", regression_output)
    logger.info("Saved %s", observations_output)
    logger.info("Saved %s", residual_plot)

    baseline_table = pair_summary.loc[
        pair_summary["sensitivity_scenario"] == BASELINE_SCENARIO,
        [*PAIR_COLUMNS, "median_ev_minus_gas_tco", "min_state_ev_minus_gas_tco",
         "max_state_ev_minus_gas_tco"],
    ]
    print(f"\nBaseline five-year EV-minus-gas TCO by pair, {args.miles:,} miles/year")
    print(baseline_table.round(0).to_string(index=False))
    print("\nOne-at-a-time sensitivity summary (gap = EV TCO minus gas TCO):")
    print(scenario_summary.round(2).to_string(index=False))
    print(
        f"\nWilcoxon signed-rank on 17 baseline pair medians: "
        f"W={wilcoxon_result['wilcoxon_statistic']:.1f}, "
        f"two-sided exact p={wilcoxon_result['p_value_two_sided_exact']:.8g}. "
        "This test conditions on the shared assumptions and does not resolve pair dependence."
    )
    print(
        f"\nDescriptive OLS: n={fit_stats['n_observations']}, "
        f"R-squared={fit_stats['r_squared']:.4f}, "
        f"adjusted R-squared={fit_stats['adjusted_r_squared']:.4f}"
    )
    print(coefficients.round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
