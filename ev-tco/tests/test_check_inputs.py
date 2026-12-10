from __future__ import annotations

import unittest

import pandas as pd

from ev_tco.check_inputs import check_msrp, pair_status


class CheckMsrpTests(unittest.TestCase):
    def test_unpriced_template_row_is_reported_by_pair_completeness_only(self) -> None:
        row = pd.DataFrame([{
            "make": "EV Make",
            "baseModel": "EV Model",
            "body_class": "Sedan",
            "powertrain": "EV",
            "trim": "",
            "base_msrp": "",
            "source_url": "",
            "date_accessed": "",
        }])

        self.assertEqual(check_msrp(row), [])

    def test_pair_status_ignores_excluded_pair_rows(self) -> None:
        pairs = pd.DataFrame([
            {
                "pair_id": 8,
                "ev_make": "EV Make",
                "ev_baseModel": "EV Model",
                "ev_body_class": "Sedan",
                "gas_make": "Gas Make",
                "gas_baseModel": "Gas Model",
                "gas_body_class": "Sedan",
                "include_in_analysis": True,
            },
            {
                "pair_id": 9,
                "ev_make": "EV Make",
                "ev_baseModel": "EV Model",
                "ev_body_class": "Sedan",
                "gas_make": "Gas Make",
                "gas_baseModel": "Gas Model",
                "gas_body_class": "Sedan",
                "include_in_analysis": False,
            },
        ])
        msrp = pd.DataFrame([
            {"make": "EV Make", "baseModel": "EV Model", "body_class": "Sedan",
             "powertrain": "EV", "base_msrp": 40_000},
            {"make": "Gas Make", "baseModel": "Gas Model", "body_class": "Sedan",
             "powertrain": "Gas", "base_msrp": 30_000},
        ])

        result = pair_status(pairs, msrp)

        self.assertEqual(result["pair_id"].tolist(), [8])


if __name__ == "__main__":
    unittest.main()
