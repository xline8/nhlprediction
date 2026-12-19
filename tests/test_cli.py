"""Tests for the non-technical CLI helpers. No network."""

import pathlib
import sys
import unittest
from datetime import date
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import nhl  # noqa: E402


class TestCli(unittest.TestCase):
    def test_fixtures_parse(self):
        payload = {
            "gameWeek": [
                {
                    "date": "2026-12-19",
                    "games": [
                        {
                            "id": 2026020567,
                            "awayTeam": {"abbrev": "BOS"},
                            "homeTeam": {"abbrev": "NJD"},
                            "startTimeUTC": "2026-12-19T17:00:00Z",
                        }
                    ],
                },
                {"date": "2026-12-20", "games": []},
            ]
        }
        with patch.object(nhl, "fetch_json", return_value=payload):
            fixtures = nhl.fixtures_for(date(2026, 12, 19))
        self.assertEqual(
            fixtures,
            [{"away": "BOS", "home": "NJD", "utc": "2026-12-19T17:00:00Z", "id": 2026020567}],
        )

    def test_fixtures_empty_day(self):
        with patch.object(nhl, "fetch_json", return_value={"gameWeek": []}):
            self.assertEqual(nhl.fixtures_for(date(2026, 12, 19)), [])

    def test_wib_conversion(self):
        self.assertEqual(nhl.wib_time("2026-12-19T00:00:00Z"), "19 Dec 07.00")

    def test_bad_command(self):
        self.assertEqual(nhl.main(["ngawur"]), 1)

    def test_bad_date(self):
        self.assertEqual(nhl.main(["tanggal", "20-12-2026"]), 1)


if __name__ == "__main__":
    unittest.main()
