"""개장 전 방향 확정, 두 가지 채점 시각, 가속과의 날짜 정렬."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from desk import accel_market as market, config, experiments, market_analog as analog, semi_accel as sa


class AnalogueTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for mod, name, path in ((analog, "FOLDER", self.root / "market"),
                                  (sa, "N100_PICKS", self.root / "picks"),
                                  (sa, "N100_LEDGER", self.root / "ledger.jsonl")):
            p = patch.object(mod, name, path)
            p.start()
            self.addCleanup(p.stop)
        self.cal = config.market_calendar()
        self.info = analog.day_info("2027-01-07")
        self.open = self.cal.session_open(self.info["entry"])
        self.before = self.open - pd.Timedelta(minutes=2)
        self.ready = self.cal.session_close(self.info["entry"]) + sa.MEMBERS_AFTER

    def prices(self):
        price = {}
        for y in range(2017, 2028):
            dates = analog.year_days(y)
            price[self.cal.previous_session(dates[0]).date().isoformat()] = 100.
            prices = [102., 101., 100., 104.] if y < 2027 else [102., 101., 100.]
            price.update(zip(dates, prices))
        return price

    def test_first_uses_prior_file_without_creating_a_lock(self):
        info = analog.day_info("2026-12-31")
        self.assertEqual(info["exit"], "2027-01-04")
        self.assertIsNone(analog.predict("QQQ", info, "2026-12-31T02:22:49Z")[0])
        for sym, side, years in [("QQQ", 1, [2018, 2017, 2020]), ("SOXX", -1, [2018, 2020, 2022])]:
            record, note = analog.predict(sym, info, "2026-12-31T16:00Z")
            self.assertFalse(note)
            self.assertEqual(record["side"], side)
            self.assertEqual([v["year"] for v in record["ranked"][:3]], years)
            self.assertEqual(len(record["ranked"]), 8)
        self.assertFalse(analog.FOLDER.exists())

    def test_minimum_and_frozen_calendar(self):
        self.assertEqual(self.info["past"], 3)
        for i, day in enumerate(analog.year_days(2027)[:3]):
            info = analog.day_info(day)
            self.assertEqual((info["past"], info["first"]), (i, "2027-01-07"))
            self.assertIn("연초", analog.predict("QQQ", info, self.before)[1])
        ranked = analog.rank(self.info["entry"], self.prices())
        self.assertEqual([r["year"] for r in ranked], list(range(2017, 2027)))
        self.assertEqual(analog._votes(ranked[:3])["side"], 1)
        self.assertEqual(analog._votes([{"ret": r} for r in (-.01, 0., .1)])["side"], 0)
        with self.assertRaisesRegex(ValueError, "기준일"):
            analog.rank(self.info["entry"], {**self.prices(), self.info["entry"]: 200})

    def test_wait_before_close_is_final_and_do_not_backfill(self):
        too_soon = self.cal.session_close(self.info["decision"]) + sa.MEMBERS_AFTER - pd.Timedelta(seconds=1)
        with patch.object(analog, "prices_for") as fetch:
            self.assertIn("확정 대기", analog.predict("QQQ", self.info, too_soon)[1])
            self.assertIn("기록 없음", analog.predict("QQQ", self.info, self.open)[1])
            fetch.assert_not_called()
        with patch.object(sa, "_clock", side_effect=[self.before, self.open]), \
                patch.object(analog, "prices_for", return_value=self.prices()):
            self.assertIn("기록 없음", analog.predict("QQQ", self.info)[1])
        self.assertFalse(analog.FOLDER.exists())

    def test_fetch_retries_missing_bars_once_and_checks_duplicates(self):
        a, b = self.info["decision"], self.info["entry"]
        rows = [dict(t=d + "T05:00:00Z", c=px, v=111) for d, px in [(a, 100.), (b, 90.)]]
        with patch.object(sa, "_headers", return_value={}), patch.object(sa, "_fetch_window") as batch:
            batch.side_effect = [{"QQQ": rows[:1]}, {"QQQ": rows[1:]}]
            self.assertEqual(analog.prices_for("QQQ", a, b, self.ready), {a: 100., b: 90.})
            self.assertEqual(batch.call_count, 2)
            self.assertEqual(batch.call_args.args[1].date().isoformat(), b)
            self.assertEqual(batch.call_args.args[4:6], ("1Day", "split"))
            batch.side_effect = [{"QQQ": rows[:1]}, {}]
            with self.assertRaisesRegex(ValueError, "누락"):
                analog.prices_for("QQQ", a, b, self.ready)
            batch.side_effect = [{"QQQ": rows + rows[:1]}]
            with self.assertRaisesRegex(ValueError, "중복"):
                analog.prices_for("QQQ", a, b, self.ready)

    def test_signal_and_settlement_are_once_only_and_tamper_evident(self):
        with patch.object(analog, "prices_for", return_value=self.prices()) as fetch:
            v, _ = analog.predict("QQQ", self.info, self.before)
            self.assertEqual(analog.predict("QQQ", self.info, self.open)[0], v)
            self.assertIsNone(analog.settle(v, self.ready - pd.Timedelta(seconds=1)))
            self.assertEqual(fetch.call_count, 1)
            fetch.return_value = {v["decision"]: 100., v["entry"]: 98.}
            self.assertAlmostEqual(analog.settle(v, self.ready), -.02)
            self.assertAlmostEqual(analog.settle(v, self.ready), -.02)
            self.assertEqual(fetch.call_count, 2)
            with self.assertRaisesRegex(ValueError, "채점 기록"):
                analog.settle(dict(v, side=-1), self.ready)
        path = analog.FOLDER / "signals" / v["entry"] / "QQQ.json"
        bad = json.loads(path.read_text(encoding="utf8"))
        bad["data"]["side"] = -1
        path.write_text(json.dumps(bad), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "지문"):
            analog.predict("QQQ", self.info, self.open)
        self.assertEqual(json.loads(path.read_text(encoding="utf8")), bad)
        with self.assertRaisesRegex(ValueError, "잠금"):
            analog._validate(bad["data"], "QQQ", self.info, self.open)

    def test_official_only_with_matching_order_dates_and_score(self):
        e, t, x = (self.info[k] for k in ("entry", "decision", "exit"))
        tickers = ["A", "B", "C"]
        picks = [dict(ticker=s, rank=i) for i, s in enumerate(tickers, 1)]
        rec = dict(rule=sa.N100.code, locked_at=sa._kst(self.before), picks=picks, ranking=picks,
                   entry_date=e, decision_date=t, exit_date=x)
        sa.N100_PICKS.mkdir()
        (sa.N100_PICKS / (t + ".json")).write_text(json.dumps(rec), encoding="utf8")
        prices = dict.fromkeys(tickers, 100.)
        result = sa.score(rec, prices, dict(prices, B=106.), ks=(3,))
        ready = self.cal.session_open(x) + sa.SCORE_AFTER
        result["recorded_at"] = sa._kst(ready)
        self.assertNotIn("k3", market._official(self.info, result, self.open))
        self.assertNotIn("k3", market._official(self.info, None, ready))
        self.assertAlmostEqual(market._official(self.info, result, ready)["k3"], .02)
        for change in (dict(tickers=tickers[::-1]), dict(entry_date=t), dict(ret=0.),
                       dict(recorded_at=sa._kst(ready-pd.Timedelta(minutes=1)))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                market._official(self.info, dict(result, **change), ready)

    def test_issues_are_local_to_a_fund_and_the_rest_of_the_desk_survives(self):
        def fail_one(fund, start, end, now):
            if fund == "SOXX":
                raise ValueError("일봉 누락")
            if start == "2026-12-30":
                return {start: 90., end: 91.}
            return self.prices()
        with patch.object(analog, "prices_for", side_effect=fail_one):
            result = market.payload(self.before)
        self.assertEqual(list(result["signals"]), ["QQQ"])
        self.assertEqual(result["paper"][0]["entry"], "2026-12-31")
        self.assertEqual(result["paper"][-1]["entry"], self.info["entry"])
        self.assertTrue(all("SOXX" in x for x in result["issues"]))
        self.assertEqual(result["windows"][-1]["QQQ"]["base"]["n"], 1)
        self.assertEqual(result["windows"][-1]["QQQ"]["base"]["k_n"], 0)
        self.assertEqual(result["windows"][-1]["SOXX"]["base"]["n"], 0)
        with patch.object(market, "payload", side_effect=RuntimeError("data")):
            self.assertIn("보류", experiments.market()["issue"])


class ComparisonTest(unittest.TestCase):
    def test_zero_flat_missing_and_abstention(self):
        rows = [dict(QQQ=dict(side=direction, ret=ret), k3=k) for direction, ret, k in (
            (-1, -.02, -.1), (-1, 0., .2), (1, .02, .05), (1, .05, None),
            (1, None, 0.), (0, -.2, -.4), (None, -.2, -.4))]
        s = market.summarize(rows)
        self.assertEqual((s["base"]["n"], s["base"]["k_n"], s["abstain"]), (3, 4, 2))
        self.assertEqual((s["down"]["hit"], s["down"]["flat"], s["down"]["etf_mean"]), (1., 1, -.01))
        self.assertEqual(s["loss_gap_pp"], 50.)
        self.assertAlmostEqual(s["full"], .9 * 1.2 * 1.05 - 1)
        self.assertAlmostEqual(s["cash"], .05)
        self.assertAlmostEqual(s["full_mdd"], -.1)
        self.assertEqual(s["cash_mdd"], 0.)
        self.assertEqual((s["avoided"], s["missed"]), (1, 1))
        self.assertEqual((s["base"]["hit_closed"], s["base"]["hit_gain"]), (2, 1))
        empty = market.summarize(rows[-2:])
        self.assertIsNone(empty["full"])
        self.assertIsNone(empty["down"]["hit"])
        self.assertIsNone(empty["loss_gap_pp"])

    def test_locked_history_has_no_late_prediction_or_unclosed_entry(self):
        history = market._history()
        self.assertEqual(sum(r["locked"] for r in history), 7)
        self.assertEqual(history[-1]["entry"], "2026-12-30")
        self.assertEqual(history[-1]["exit"], analog.START)
        views = {s["key"]: s for s in market.windows(history, [])}
        self.assertEqual([v["QQQ"]["base"]["k_n"] for v in views.values()], [41, 21, 63, 127, 20, 0])
        q = views["nov"]["QQQ"]
        self.assertEqual([q[g][k] for g in ("down", "up") for k in ("hits", "n", "loss")],
                         [11, 17, 10, 14, 24, 8])
        self.assertAlmostEqual(q["full"], .4476, places=4)
        self.assertAlmostEqual(q["cash"], .3723, places=4)
        self.assertEqual((q["down"]["hit_closed"], q["down"]["hit_gain"]), (11, 4))
        self.assertEqual(views["nov"]["SOXX"]["down"]["loss"], 8)
        self.assertIsNone(views["paper"]["QQQ"]["cash"])
