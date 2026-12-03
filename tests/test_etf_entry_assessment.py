"""Entry assessment uses completed sessions and refuses gaps in the price evidence."""

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from gbrc.config import load_fund_configs
from gbrc.etf import entry_assessment as entry


class EntryAssessmentTests(unittest.TestCase):
    def test_respects_krx_close_and_us_early_close(self) -> None:
        cases = [
            ("2026-12-03T15:39:00+09:00", "XKRX", 10, "2026-12-02"),
            ("2026-12-03T15:40:00+09:00", "XKRX", 10, "2026-12-03"),
            ("2026-11-28T03:19:00+09:00", "XNYS", 20, "2026-11-25"),
            ("2026-11-28T03:20:00+09:00", "XNYS", 20, "2026-11-27"),
        ]
        for at, exchange, buffer, expected in cases:
            with self.subTest(at=at, exchange=exchange):
                days = entry._completed_sessions(datetime.fromisoformat(at), exchange, 2, buffer)
                self.assertEqual(days[-1], expected)
                self.assertEqual(len(days), 2)

    def setUp(self) -> None:
        self.now = datetime.fromisoformat("2026-12-03T14:00:00+09:00")
        self.krx_days = entry._completed_sessions(self.now, "XKRX", 60, 10)
        us_days = entry._completed_sessions(self.now, "XNYS", 20, 20)
        funds = load_fund_configs()
        self.time = funds["time"].listing_ticker
        self.koact = funds["koact"].listing_ticker
        self.history = {
            self.time: {day: 100 + i for i, day in enumerate(self.krx_days)},
            self.koact: {day: 200 - i for i, day in enumerate(self.krx_days)},
            "QQQ": {day: 100 + i for i, day in enumerate(us_days)},
            "SOXX": {day: 100 + i for i, day in enumerate(us_days)},
        }

    def evaluate(self) -> dict:
        with TemporaryDirectory() as root, \
                mock.patch.object(entry.prices, "download_closes", return_value=self.history):
            return entry.evaluate("2026-12-03", self.now, Path(root))

    def test_two_funds_get_independent_verdicts_using_only_closed_sessions(self) -> None:
        self.history[self.time]["2026-12-03"] = 400
        assessment = self.evaluate()
        self.assertEqual((assessment["status"], assessment["market"]), ("ready", "동반 강세"))
        self.assertEqual((assessment["krx_close_date"], assessment["us_close_date"]),
                         ("2026-12-02", "2026-12-02"))
        time = assessment["funds"]["time"]
        self.assertEqual((time["verdict"], time["close"], time["ma20"]), ("매수 검토", 159, 149.5))
        self.assertEqual(assessment["funds"]["koact"]["verdict"], "매수 신중")
        self.assertIn("20일선", "\n".join(entry.render(assessment)))

    def test_overextension_waits_even_when_benchmarks_are_strong(self) -> None:
        self.history[self.time][self.krx_days[-1]] = 240
        time = self.evaluate()["funds"]["time"]
        self.assertEqual(time["verdict"], "관망")
        self.assertIn("상단선", time["reason"])

    def test_fund_gap_waits_for_that_fund_without_stale_fallback(self) -> None:
        for missing_date in (self.krx_days[-1], self.krx_days[-5]):
            with self.subTest(missing_date=missing_date):
                close = self.history[self.koact].pop(missing_date)
                assessment = self.evaluate()
                self.history[self.koact][missing_date] = close
                self.assertEqual(assessment["status"], "partial")
                self.assertEqual(assessment["funds"]["time"]["verdict"], "매수 검토")
                koact = assessment["funds"]["koact"]
                self.assertEqual(koact["verdict"], "자료 대기")
                self.assertIn(missing_date, koact["reason"])

    def test_missing_benchmark_blocks_both_verdicts(self) -> None:
        self.history["SOXX"].pop("2026-12-02")
        assessment = self.evaluate()
        self.assertEqual(assessment["status"], "unavailable")
        self.assertNotIn("funds", assessment)
        self.assertIn("SOXX 종가 2026-12-02", assessment["reason"])
