from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import exchange_calendars
import pandas as pd

from desk import kospi_flow as flow


class KospiFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.calendar = exchange_calendars.get_calendar("XKRX", start="2026-10-01", end="2027-02-01")
        cls.day = pd.Timestamp("2026-12-04")

    def make_inputs(self):
        window = self.calendar.sessions_window(self.day, -20)
        prices = pd.DataFrame({"close": [100.0] * 19 + [92.0]}, index=window)
        flows = pd.DataFrame({"foreign_krw": [-3, -2, -1, 1], "institution_krw": -1}, index=window[-4:])
        return prices, flows, window

    def test_observation_combines_drawdown_and_reversal_at_the_exact_boundary(self):
        prices, flows, window = self.make_inputs()
        row = flow.inspect_day(prices, flows, window)
        self.assertAlmostEqual(row["drawdown20_pct"], -8)
        self.assertTrue(row["signal"])
        self.assertEqual(row["institution_krw"], -1)

        prices.loc[self.day, "close"] = 92.01
        row = flow.inspect_day(prices, flows, window)
        self.assertTrue(row["foreign_turn"])
        self.assertFalse(row["signal"])

        prices.loc[self.day, "close"] = 92
        flows.iloc[1, flows.columns.get_loc("foreign_krw")] = 0
        row = flow.inspect_day(prices, flows, window)
        self.assertTrue(row["low_zone"])
        self.assertFalse(row["signal"])

    def test_missing_session_blocks_classification(self):
        prices, flows, window = self.make_inputs()
        with self.assertRaisesRegex(ValueError, "20거래일"):
            flow.inspect_day(prices.drop(window[2]), flows, window)
        with self.assertRaisesRegex(ValueError, "직전 3거래일"):
            flow.inspect_day(prices, flows.drop(window[-2]), window)

    def test_latest_day_uses_kst_publication_time_and_trading_sessions(self):
        now = pd.Timestamp("2026-12-04 20:09:59", tz=flow.SEOUL)
        self.assertEqual(flow.latest_day(self.calendar, now).date(), date(2026, 12, 3))
        self.assertEqual(flow.latest_day(self.calendar, now + pd.Timedelta(seconds=1)), self.day)
        sunday = pd.Timestamp("2026-12-06 13:00", tz=flow.SEOUL)
        self.assertEqual(flow.latest_day(self.calendar, sunday), self.day)

    def test_lock_is_once_before_the_next_open_and_never_backfilled(self):
        prices, flows, window = self.make_inputs()
        row = flow.inspect_day(prices, flows, window)
        early = pd.Timestamp("2026-12-04 20:09:59", tz=flow.SEOUL)
        ready = early + pd.Timedelta(seconds=1)
        opened = pd.Timestamp("2026-12-07 09:00", tz=flow.SEOUL)
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            self.assertEqual(flow.lock_observation(directory, row, self.calendar, early)[0], "일별 수급 대기")
            self.assertEqual(flow.lock_observation(directory, row, self.calendar, opened)[0], "개장 전 기록 마감")
            self.assertEqual(flow.lock_observation(directory, {**row, "date": "2026-12-03"}, self.calendar, ready)[0], "시행 전")
            self.assertEqual(list(directory.iterdir()), [])

            status, saved = flow.lock_observation(directory, row, self.calendar, ready)
            self.assertEqual(status, "기록됨")
            self.assertEqual(saved["checked_at"], ready.isoformat())
            self.assertEqual(saved["next_open_at"], opened.isoformat())
            self.assertEqual(flow.lock_observation(directory, {**row, "signal": False}, self.calendar, opened)[1], saved)

    def test_score_uses_next_open_and_exact_exit_dates_with_no_future_peeking(self):
        row = {"date": self.day.date().isoformat(), "signal": True}
        future = self.calendar.sessions_window(self.day, 11)[1:]
        prices = pd.DataFrame({"open": [100.0] + [999.0] * 9, "close": range(101, 111)}, index=future)
        through = pd.Timestamp("2026-12-11")
        scores = flow.score_observation(row, prices, self.calendar, through)
        self.assertEqual(scores["d5"]["date"], "2026-12-11")
        self.assertAlmostEqual(scores["d5"]["return_pct"], 5)
        self.assertEqual(scores["d10"]["status"], "종가 대기")

        mature = flow.score_observation(row, prices, self.calendar, future[-1])
        self.assertEqual(mature["d10"]["date"], "2026-12-18")
        self.assertAlmostEqual(mature["d10"]["return_pct"], 10)
        self.assertEqual(flow.summarize([mature])["d10"]["positive"], 1)

        missing = flow.score_observation(row, prices.drop(future[2]), self.calendar, through)
        self.assertEqual(missing["d5"]["status"], "가격 미확인")
        self.assertIsNone(missing["d5"]["return_pct"])
