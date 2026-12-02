from datetime import timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from desk import bottom_volatility as volatility, config


class BottomVolatilityTests(unittest.TestCase):
    def setUp(self):
        self.day = "2026-11-27"
        self.cal = config.market_calendar()
        self.close_time = self.cal.session_close(self.day)
        self.at = self.close_time + timedelta(minutes=25)
        self.status = {"date": self.day, "kind": "falling", "close": 110.0, "low": 105.0, "up": 110 / 105 - 1}

    def test_early_close_wait_and_stale_soxx(self):
        with patch.object(volatility, "fetch_history") as download:
            self.assertFalse(volatility.observe(self.status, self.day, self.close_time + timedelta(minutes=19))["available"])
            self.assertFalse(volatility.observe(self.status, "2026-11-30", self.at)["available"])
            download.assert_not_called()

    def test_aligned_market_sessions_and_optional_short_term_series(self):
        dates = pd.to_datetime(["2026-11-25", "2026-11-26", self.day, "2026-11-30"])
        series = {"VIX": [28.29, 26.8, 23.81, 21.96], "VXN": [38.53, 35.0, 33.34, 30.46],
                  "VIX3M": [26.29, 25.0, 23.82, 22.63], "VIX9D": [29.61, 27.0, float("nan"), 22.89]}
        with patch.object(volatility, "fetch_history", side_effect=lambda symbol: pd.Series(series[symbol], index=dates)):
            result = volatility.observe(self.status, self.day, self.at)
            self.assertTrue(result["available"])
            self.assertEqual(result["previous_date"], "2026-11-25")
            self.assertEqual(result["metrics"]["VIX"], {"value": 23.81, "change": -4.48})
            self.assertTrue(result["easing"])
            self.assertNotIn("VIX9D_VIX", result["metrics"])
            series["VXN"][2] = float("nan")
            self.assertFalse(volatility.observe(self.status, self.day, self.at)["available"])

    def test_record_once_and_score_after_twenty_sessions_in_recorded_units(self):
        days = self.cal.sessions_window(self.day, 21)
        prices = pd.Series([55.0] + [53.0] * 20, index=days)  # split after recording the reference prices
        observation = {"date": self.day, "previous_date": "2026-11-25", "available": True, "easing": True, "metrics": {}}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            paper = volatility.record_and_score(observation, self.status, prices, self.at, 20, path)
            self.assertEqual(paper["falling"]["easing"]["pending"], 1)
            volatility.record_and_score({**observation, "easing": False}, self.status, prices, self.at, 20, path)
            self.assertTrue(json.loads((path / f"{self.day}.json").read_text())["easing"])
            later = {"date": days[-1].date().isoformat(), "available": False}
            paper = volatility.record_and_score(later, self.status, prices, self.at, 20, path)
            self.assertEqual(paper["falling"]["easing"], {"n": 1, "hits": 1, "pending": 0, "missing": 0})
            paper = volatility.record_and_score(later, self.status, prices.drop(days[7]), self.at, 20, path)
            self.assertEqual(paper["falling"]["easing"]["missing"], 1)

    def test_no_backfill_after_next_open(self):
        observation = {"date": self.day, "previous_date": "2026-11-25", "available": True, "easing": True, "metrics": {}}
        with TemporaryDirectory() as folder:
            path = Path(folder)
            opened = self.cal.session_open(self.cal.next_session(self.day))
            volatility.record_and_score(observation, self.status, pd.Series(dtype=float), opened, 20, path)
            self.assertEqual(list(path.glob("*.json")), [])
