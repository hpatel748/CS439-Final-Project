from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ev_tco.manual_inputs import read_manual_csv


class ReadManualCsvTests(unittest.TestCase):
    def test_empty_file_reports_required_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.csv"
            path.touch()

            with self.assertRaisesRegex(ValueError, "is empty; add a CSV header"):
                read_manual_csv(path, ["make", "base_msrp"])

    def test_missing_columns_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.csv"
            path.write_text("make\nFord\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "missing required columns: base_msrp"):
                read_manual_csv(path, ["make", "base_msrp"])


if __name__ == "__main__":
    unittest.main()
