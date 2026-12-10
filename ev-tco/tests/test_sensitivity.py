from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from ev_tco.sensitivity import (
    BASELINE_SCENARIO,
    fit_descriptive_ols,
    run_wilcoxon,
    scenario_inputs,
    summarize_pair_sensitivities,
)


class SensitivityTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = []
        for powertrain in ("EV", "Gas"):
            rows.extend([
                {"parameter": "maintenance_cost", "powertrain": powertrain,
                 "value": 0.031 if powertrain == "EV" else 0.061},
                {"parameter": "insurance_cost", "powertrain": powertrain,
                 "value": 3_159 if powertrain == "EV" else 2_218},
                {"parameter": "resale_fraction_5yr", "powertrain": powertrain,
                 "value": 0.40 if powertrain == "EV" else 0.60},
            ])
        self.assumptions = pd.DataFrame(rows)
        self.energy = pd.DataFrame([
            {"state": "AA", "gas_usd_per_gal": 3.25},
            {"state": "BB", "gas_usd_per_gal": 3.50},
        ])

    def test_scenarios_change_only_the_selected_assumption(self) -> None:
        insurance, unchanged_energy, no_credit = scenario_inputs(
            self.assumptions, self.energy, "insurance_gap_zero"
        )
        self.assertEqual(no_credit, 0)
        self.assertEqual(
            insurance.loc[
                (insurance.parameter == "insurance_cost")
                & (insurance.powertrain == "EV"), "value"
            ].item(),
            2_218,
        )
        self.assertTrue(unchanged_energy.equals(self.energy))

        credit_assumptions, credit_energy, credit = scenario_inputs(
            self.assumptions, self.energy, "federal_credit_7500_hypothetical"
        )
        self.assertEqual(credit, 7_500)
        self.assertTrue(credit_assumptions.equals(self.assumptions))
        self.assertTrue(credit_energy.equals(self.energy))

    def test_pair_summary_reports_state_range_and_baseline_sign_flip(self) -> None:
        rows = []
        for scenario, gaps in (
            (BASELINE_SCENARIO, [100, 300]),
            ("insurance_gap_zero", [-200, 0]),
        ):
            for state, gap in zip(("AA", "BB"), gaps):
                rows.append({
                    "sensitivity_scenario": scenario,
                    "pair_id": 1,
                    "ev_make": "EV",
                    "ev_baseModel": "Model",
                    "gas_make": "Gas",
                    "gas_baseModel": "Car",
                    "state": state,
                    "low_confidence": False,
                    "ev_minus_gas_tco": gap,
                })
        summary = summarize_pair_sensitivities(pd.DataFrame(rows))
        changed = summary[summary.sensitivity_scenario == "insurance_gap_zero"].iloc[0]

        self.assertEqual(changed["median_ev_minus_gas_tco"], -100)
        self.assertEqual(changed["min_state_ev_minus_gas_tco"], -200)
        self.assertEqual(changed["max_state_ev_minus_gas_tco"], 0)
        self.assertTrue(changed["pair_sign_flipped_vs_baseline"])

    def test_exact_wilcoxon_uses_all_nonzero_pair_medians(self) -> None:
        pair_summary = pd.DataFrame({
            "sensitivity_scenario": [BASELINE_SCENARIO] * 17,
            "median_ev_minus_gas_tco": np.arange(1, 18, dtype=float),
        })

        result = run_wilcoxon(pair_summary)

        self.assertEqual(result["n_pairs"], 17)
        self.assertEqual(result["wilcoxon_statistic"], 0)
        self.assertAlmostEqual(result["p_value_two_sided_exact"], 2 / (2**17))

    def test_ols_recovers_known_linear_relationship(self) -> None:
        rng = np.random.default_rng(42)
        observations = pd.DataFrame({
            "pair_id": np.tile(np.arange(1, 6), 4),
            "state": np.tile(["AA", "BB", "CC", "DD"], 5),
            "ev_purchase_premium": rng.uniform(5_000, 15_000, 20),
            "elec_cents_per_kwh": rng.uniform(10, 30, 20),
            "gas_usd_per_gal": rng.uniform(2, 5, 20),
            "miles_per_year": rng.choice([6_000, 9_000, 12_000, 15_000], 20),
        })
        observations["ev_minus_gas_tco"] = (
            100
            + 2 * observations["ev_purchase_premium"]
            - 3 * observations["elec_cents_per_kwh"]
            + 4 * observations["gas_usd_per_gal"]
            + 0.5 * observations["miles_per_year"]
        )

        coefficients, fitted, stats = fit_descriptive_ols(observations)

        np.testing.assert_allclose(
            coefficients["coefficient"], [100, 2, -3, 4, 0.5], atol=1e-8
        )
        self.assertAlmostEqual(stats["r_squared"], 1)
        self.assertTrue(fitted["residual_ev_minus_gas_tco"].abs().max() < 1e-8)


if __name__ == "__main__":
    unittest.main()
