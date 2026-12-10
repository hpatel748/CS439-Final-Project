from __future__ import annotations

import unittest

import pandas as pd

from ev_tco.tco import calculate_tco


class CalculateTcoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pairs = pd.DataFrame([{
            "pair_id": 1,
            "ev_make": "EV Make",
            "ev_baseModel": "EV Model",
            "ev_body_class": "Sedan",
            "gas_make": "Gas Make",
            "gas_baseModel": "Gas Model",
            "gas_body_class": "Sedan",
            "rationale": "test",
        }])
        self.models = pd.DataFrame([
            {"make": "EV Make", "baseModel": "EV Model", "body_class": "Sedan",
             "powertrain": "EV", "kwh_per_100mi": 30, "mpg_or_mpge": 100},
            {"make": "Gas Make", "baseModel": "Gas Model", "body_class": "Sedan",
             "powertrain": "Gas", "kwh_per_100mi": 0, "mpg_or_mpge": 30},
        ])
        self.energy = pd.DataFrame([{
            "state": "AA", "elec_cents_per_kwh": 20,
            "gas_usd_per_gal": 3, "low_confidence": False,
        }])
        self.msrp = pd.DataFrame([
            {"make": "EV Make", "baseModel": "EV Model", "body_class": "Sedan",
             "powertrain": "EV", "base_msrp": 40_000,
             "source_url": "https://example.test/ev", "date_accessed": "2026-12-10"},
            {"make": "Gas Make", "baseModel": "Gas Model", "body_class": "Sedan",
             "powertrain": "Gas", "base_msrp": 30_000,
             "source_url": "https://example.test/gas", "date_accessed": "2026-12-10"},
        ])
        rows = []
        for powertrain in ("EV", "Gas"):
            rows.extend([
                {"parameter": "maintenance_cost", "powertrain": powertrain,
                 "value": 0.02 if powertrain == "EV" else 0.05,
                 "unit": "dollars_per_mile"},
                {"parameter": "insurance_cost", "powertrain": powertrain,
                 "value": 1_000 if powertrain == "EV" else 800,
                 "unit": "dollars_per_year"},
                {"parameter": "resale_fraction_5yr", "powertrain": powertrain,
                 "value": 0.5 if powertrain == "EV" else 0.4,
                 "unit": "fraction_of_msrp"},
                {"parameter": "resale_fraction_8yr_optimistic", "powertrain": powertrain,
                 "value": 0.31 if powertrain == "EV" else 0.51,
                 "unit": "fraction_of_msrp"},
                {"parameter": "resale_fraction_8yr_pessimistic", "powertrain": powertrain,
                 "value": 0.21 if powertrain == "EV" else 0.51,
                 "unit": "fraction_of_msrp"},
            ])
        for row in rows:
            row["source_url"] = "https://example.test/assumption"
            row["date_accessed"] = "2026-12-10"
        self.assumptions = pd.DataFrame(rows)

    def test_calculates_total_cost_for_both_horizons(self) -> None:
        result = calculate_tco(
            self.pairs, self.models, self.energy, self.msrp, self.assumptions,
            miles_per_year=10_000,
        ).set_index(["ownership_years", "resale_scenario"])

        five_year = result.loc[(5, "sourced_5yr")]
        optimistic = result.loc[(8, "optimistic_gap")]
        pessimistic = result.loc[(8, "pessimistic_gap")]
        self.assertAlmostEqual(five_year["ev_annual_energy_cost"], 600)
        self.assertAlmostEqual(five_year["gas_annual_energy_cost"], 1_000)
        self.assertAlmostEqual(five_year["ev_total_tco"], 29_000)
        self.assertAlmostEqual(five_year["gas_total_tco"], 29_500)
        self.assertAlmostEqual(five_year["tco_savings_gas_minus_ev"], 500)
        self.assertAlmostEqual(optimistic["ev_resale_fraction"], 0.31)
        self.assertAlmostEqual(optimistic["gas_resale_fraction"], 0.51)
        self.assertAlmostEqual(pessimistic["ev_resale_fraction"], 0.21)
        self.assertAlmostEqual(pessimistic["gas_resale_fraction"], 0.51)
        self.assertAlmostEqual(optimistic["tco_savings_gas_minus_ev"], -8_900)
        self.assertAlmostEqual(pessimistic["tco_savings_gas_minus_ev"], -12_900)

    def test_five_year_headline_does_not_require_eight_year_scenarios(self) -> None:
        assumptions = self.assumptions[
            ~self.assumptions["parameter"].str.startswith("resale_fraction_8yr")
        ]

        result = calculate_tco(
            self.pairs, self.models, self.energy, self.msrp, assumptions,
            miles_per_year=10_000, ownership_years=(5,),
        )

        self.assertEqual(result["ownership_years"].unique().tolist(), [5])
        self.assertEqual(result["resale_scenario"].unique().tolist(), ["sourced_5yr"])

    def test_missing_vehicle_price_fails_instead_of_returning_partial_tco(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing sourced MSRP for EV"):
            calculate_tco(
                self.pairs, self.models, self.energy, self.msrp.iloc[0:0],
                self.assumptions, miles_per_year=10_000,
            )

    def test_excluded_pair_is_not_used_for_tco(self) -> None:
        included = self.pairs.assign(include_in_analysis=True)
        excluded = self.pairs.iloc[0:1].copy()
        excluded["pair_id"] = 9
        excluded["ev_make"] = "Unpriced Make"
        excluded["ev_baseModel"] = "Unpriced Model"
        excluded["include_in_analysis"] = False
        pairs = pd.concat([included, excluded], ignore_index=True)
        unpriced_template = pd.DataFrame([{
            "make": "Genesis",
            "baseModel": "G80",
            "body_class": "Sedan",
            "powertrain": "EV",
            "base_msrp": "",
            "source_url": "https://example.test/discontinued",
            "date_accessed": "2026-12-10",
        }])
        msrp = pd.concat([self.msrp, unpriced_template], ignore_index=True)

        result = calculate_tco(
            pairs, self.models, self.energy, msrp, self.assumptions,
            miles_per_year=10_000,
        )

        self.assertEqual(result["pair_id"].unique().tolist(), [1])

    def test_rejects_nonpositive_mileage(self) -> None:
        with self.assertRaisesRegex(ValueError, "miles_per_year must be a positive integer"):
            calculate_tco(
                self.pairs, self.models, self.energy, self.msrp, self.assumptions,
                miles_per_year=0,
            )


if __name__ == "__main__":
    unittest.main()
