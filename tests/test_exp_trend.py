import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from desk import exp_trend as T, experiments as X, soxs_tape


class TrendTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        daily = patch.object(X, "DAILY", Path(folder.name) / "daily.jsonl")
        daily.start()
        self.addCleanup(daily.stop)
        self.days = ["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"]
        bars, self.use = [], {}
        for i, d in enumerate(self.days):
            for hm, o in [("10:00", 100), ("17:00", 50), ("17:01", 100), ("23:40", 110 if i == 3 else 90)]:
                bars.append(dict(t=pd.Timestamp(d+" "+hm, tz="Asia/Seoul").value, o=o, ok=True))
            rates = {c: {"S": {"10": dict(win=.5 if i and c == "lag1" else .6, avg=0)}} for c in X.CASES}
            self.use[d] = dict(asof=self.days[i-1], rates=rates, late=False)
        self.bars = {"SOXL": pd.DataFrame(bars)}
        self.end = soxs_tape.day_end(self.days[-1])

    def calc(self):
        return T.compute([], self.bars, self.end, self.use)

    def test_first_skip_rest_and_rebound(self):
        x = self.calc()
        self.assertEqual(x["issues"], [])
        cases = [p["cases"]["lag1"] for p in x["plans"].values()]
        self.assertEqual([a["skip"] for a in cases], [False, True, True])
        self.assertEqual([a["first"] for a in cases], [False, True, False])
        self.assertEqual([r["ret"]["lag1"]["adjusted"] for r in x["daily"]], [-.1, 0, 0])
        self.assertEqual(x["daily"][-1]["ret"]["lag1"]["base"], .1)
        self.assertEqual(x["daily"][-1]["ret"]["shown"]["base"], 0)
        issues = []
        for _ in range(2):
            t = T.store(self.calc(), self.use, issues, "2026-12-29T00:00Z")
        self.assertFalse(issues)
        self.assertEqual((t["n"], t["score"]["lag1"]["avoided"], t["score"]["lag1"]["missed"]), (3, 1, 1))
        self.assertEqual(len(T.history("plans.jsonl")), 3)
        self.use[T.START]["rates"]["lag1"]["S"]["10"]["win"] = .8
        drift = self.calc()
        self.assertTrue(drift["issues"])
        self.assertTrue(drift["plans"][T.START]["cases"]["lag1"]["on"])

    def test_late_and_missing(self):
        t = T.store(self.calc(), self.use, [], "2026-12-29T01:00Z")
        self.assertEqual((t["late"], t["n"]), (1, 2))
        self.bars["SOXL"].loc[2, "ok"] = False
        self.assertTrue(self.calc()["issues"])

    def test_reset_and_censor(self):
        self.use[self.days[0]]["rates"]["lag1"]["S"]["10"]["win"] = .5
        self.use[self.days[2]]["rates"]["lag1"]["S"]["10"]["avg"] = .001
        a, b, c = [p["cases"]["lag1"] for p in self.calc()["plans"].values()]
        self.assertTrue(a["skip"])
        self.assertFalse(a["first"] or b["on"] or c["skip"])
        self.assertEqual(c["run"], 1)
