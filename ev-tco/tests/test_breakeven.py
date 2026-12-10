from __future__ import annotations

import unittest

import pandas as pd

from ev_tco.breakeven import calculate_break_even


class BreakEvenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fuel_costs = pd.DataFrame([
            {
                "pair_id": 1,
                "ev_make": "EV Make",
                "ev_baseModel": "EV Model",
                "ev_body_class": "Sedan",
                "gas_make": "Gas Make",
                "gas_baseModel": "Gas Model",
                "gas_body_class": "Sedan",
                "state": state,
                "low_confidence": False,
                "annual_fuel_savings": savings,
            }
            for state, savings in (("AA", 1_000), ("BB", 0), ("CC", -100))
        ])
        self.msrp = pd.DataFrame([
            {
                "make": "EV Make",
                "baseModel": "EV Model",
                "body_class": "Sedan",
                "powertrain": "EV",
                "trim": "Base",
                "base_msrp": 40_000,
                "source_url": "https://example.test/ev",
                "date_accessed": "2026-12-10",
            },
            {
                "make": "Gas Make",
                "baseModel": "Gas Model",
                "body_class": "Sedan",
                "powertrain": "Gas",
                "trim": "Base",
                "base_msrp": 30_000,
                "source_url": "https://example.test/gas",
                "date_accessed": "2026-12-10",
            },
        ])

    def test_computes_price_premium_divided_by_positive_fuel_savings(self) -> None:
        result = calculate_break_even(self.fuel_costs, self.msrp).set_index("state")

        self.assertAlmostEqual(result.loc["AA", "price_premium"], 10_000)
        self.assertAlmostEqual(result.loc["AA", "break_even_years_price_fuel_only"], 10)
        self.assertTrue(pd.isna(result.loc["BB", "break_even_years_price_fuel_only"]))
        self.assertTrue(pd.isna(result.loc["CC", "break_even_years_price_fuel_only"]))

    def test_upfront_cheaper_ev_has_zero_break_even_years(self) -> None:
        cheaper_msrp = self.msrp.copy()
        cheaper_msrp.loc[cheaper_msrp["powertrain"] == "EV", "base_msrp"] = 29_000

        result = calculate_break_even(self.fuel_costs, cheaper_msrp)

        self.assertTrue((result["break_even_years_price_fuel_only"] == 0).all())

    def test_excluded_pair_is_not_used_for_break_even(self) -> None:
        included = self.fuel_costs.assign(include_in_analysis=True)
        excluded = self.fuel_costs.iloc[[0]].copy()
        excluded["pair_id"] = 9
        excluded["include_in_analysis"] = False
        fuel_costs = pd.concat([included, excluded], ignore_index=True)

        result = calculate_break_even(fuel_costs, self.msrp)

        self.assertEqual(result["pair_id"].unique().tolist(), [1])


if __name__ == "__main__":
    unittest.main()
