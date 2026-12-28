import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from desk import accel_five as five
from tests.test_desk_accel_flow import record, et

DAY = five.START
D = "2026-12-28"
NEXT = "2026-12-30"


class FiveTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(five, "PLANS", Path(folder)))
        self.recs = {D: dict(record(D, DAY, NEXT), locked_at=et("03:00", DAY).isoformat())}
        self.enterContext(patch.object(five.sa, "records", return_value=self.recs))
        self.q = {"bp": 99.5, "ap": 100.5, "bs": 1, "as": 1, "t": et("04:05:19", DAY).isoformat()}

    def test_last_tick_and_dst(self):
        start, end = five.window(DAY)
        with patch.object(five.requests, "get") as get, patch.object(five.sa, "_headers", return_value={}):
            get.return_value.json.return_value = {"quotes": {"A": [
                dict(self.q, t=start.isoformat()), self.q, dict(self.q, t=end.isoformat())]}}
            self.assertEqual(five.quote("A", start, end), self.q)
        self.assertIn("17:05", five.sa._kst(five.window("2027-07-01")[0]))
        self.assertIn("18:05", five.sa._kst(start))

    def test_filter(self):
        self.assertEqual(five.decision(True, True, self.q)[1], 100)
        for q in [None, dict(self.q, bp=99), dict(self.q, bp=102), dict(self.q, bs=0)]:
            self.assertIsNone(five.decision(True, True, q)[1])
        self.assertIsNone(five.decision(False, True, self.q)[1])
        self.assertIsNone(five.decision(True, False, self.q)[1])

    def test_lock_and_same_day_comparison(self):
        with patch.object(five, "quote", return_value=self.q) as fetch:
            for clock in ("04:21:19", "04:21:20", "07:20"):
                row = five.plan(DAY, self.recs, et(clock, DAY))
                self.assertEqual("recorded" in row, clock != "04:21:19")
            fetch.assert_called_once()
        outcome = dict(entry=DAY, chosen=-.1, opening=110., early=True, official=.02, t1=.01)
        with patch.object(five.flow, "scorecard", return_value=dict(rows=[outcome])):
            s = five.payload(et("10:30", NEXT))
            self.assertEqual((s["n"], s["pre"]), (1, 1))
            self.assertAlmostEqual(s["cum"], -.01)
            self.assertAlmostEqual(s["mdd"], -.01)
            self.assertAlmostEqual(s["ask"], 99/100.5-1)
            self.assertAlmostEqual(s["open"], -.1)
            self.recs[D]["picks"][0]["s2"] = .9
            self.assertEqual(five.payload(et("10:30", NEXT))["n"], 0)

    def test_missing_no_backfill(self):
        with patch.object(five, "quote") as fetch:
            self.assertNotIn("recorded", five.plan(DAY, self.recs, et("09:30", DAY)))
            fetch.assert_not_called()
        with patch.object(five, "quote", return_value=None):
            five.plan(DAY, self.recs, et("08:00", DAY))
        with patch.object(five.flow, "scorecard", return_value={"rows": [dict(entry=DAY, note="수신 기록 없음")]}):
            self.assertEqual(five.payload(et("10:30", NEXT))["n"], 0)

    def test_only_previous_early_exit_releases_cash(self):
        lock = {"e": NEXT, "t": DAY}
        for obs, cash in [(None, False), ({"early": False}, False), ({"early": True}, True)]:
            with patch.object(five.flow, "_observation", return_value=obs):
                self.assertEqual(five.previous_cash(lock, self.recs), cash)
