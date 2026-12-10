from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from ev_tco.models import CV_GROUPS, MODEL_NAMES, evaluate_models


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        rows = []
        states = ("CA", "TX", "NY", "FL", "WA")
        classes = ("SUV", "Sedan", "Truck")
        for pair_id in range(1, 7):
            for state_index, state in enumerate(states):
                for miles in (6_000, 12_000, 18_000):
                    premium = pair_id * 1_000 + state_index * 100
                    electricity = 12 + state_index * 2
                    gas = 2.5 + state_index * 0.25
                    vehicle_class = (
                        "Unique" if pair_id == 6 else classes[pair_id % len(classes)]
                    )
                    ev_efficiency = 25 + pair_id
                    gas_mpg = 22 + pair_id
                    target = (
                        500 + premium * 0.4 + miles * 0.2
                        - electricity * 25 + gas * 100
                        + ev_efficiency * 30 - gas_mpg * 15
                    )
                    rows.append({
                        "pair_id": pair_id,
                        "state": state,
                        "ev_make": "EV make",
                        "ev_baseModel": f"EV {pair_id}",
                        "gas_make": "Gas make",
                        "gas_baseModel": f"Gas {pair_id}",
                        "vehicle_class": vehicle_class,
                        "miles_per_year": miles,
                        "ev_purchase_premium": premium,
                        "elec_cents_per_kwh": electricity,
                        "gas_usd_per_gal": gas,
                        "ev_kwh_per_100mi": ev_efficiency,
                        "gas_mpg": gas_mpg,
                        "ev_minus_gas_tco": target,
                    })
        self.observations = pd.DataFrame(rows)

    def test_grouped_cv_reports_metrics_and_errors_for_each_pair(self) -> None:
        results, pair_errors = evaluate_models(self.observations)

        self.assertEqual(set(results["cv_group"]), set(CV_GROUPS))
        self.assertEqual(set(results["model"]), set(MODEL_NAMES))
        self.assertEqual(len(results), len(CV_GROUPS) * len(MODEL_NAMES))
        self.assertEqual(
            set(pair_errors["cv_group"]),
            set(CV_GROUPS),
        )
        self.assertEqual(
            set(pair_errors["model"]),
            set(MODEL_NAMES),
        )
        self.assertEqual(
            len(pair_errors),
            len(CV_GROUPS) * len(MODEL_NAMES) * self.observations["pair_id"].nunique(),
        )
        self.assertTrue(np.isfinite(results[["rmse", "mae", "r2"]]).all().all())
        self.assertTrue(np.isfinite(pair_errors[["rmse", "mae", "mean_error"]]).all().all())

    def test_grouped_cv_requires_enough_groups(self) -> None:
        too_few_pairs = self.observations[
            self.observations["pair_id"] <= 4
        ]

        with self.assertRaisesRegex(ValueError, "distinct pair_id groups"):
            evaluate_models(too_few_pairs)


if __name__ == "__main__":
    unittest.main()
