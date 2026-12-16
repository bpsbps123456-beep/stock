"""실적 뒤 흐름(§15) — 가격 특징·조건 판정(3개 규칙 K1·X1·X3)·시가 진입 실제/초과 수익·경보·반응일·원장 갱신(네트워크 없음)."""
from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from desk import erules
from desk.config import market_calendar


def series(n: int = 140, start: float = 100.0) -> dict[str, np.ndarray]:
    c = np.full(n, start)
    return {"c": c.copy(), "o": c.copy(), "h": c * 1.01, "lo": c * 0.99, "v": np.full(n, 1_000.0), "spy": np.full(n, 400.0)}


def feat(s: dict, k: int, cap: float = 5e9, px: float = 100.0) -> dict | None:
    return erules.features(s["c"], s["o"], s["h"], s["lo"], s["v"], s["spy"], k, cap, px)


class FeatureTests(unittest.TestCase):
    def test_needs_61_sessions_of_history(self) -> None:
        s = series()
        self.assertIsNone(feat(s, 60))
        self.assertIsNotNone(feat(s, 61))

    def test_reaction_day_values(self) -> None:
        s = series()
        k = 100
        s["o"][k], s["c"][k], s["h"][k], s["lo"][k], s["v"][k] = 95.0, 90.0, 100.0, 89.0, 4_000.0
        s["spy"][k] = 404.0          # SPY +1%
        s["c"][k - 61] = 80.0        # 발표 전 60일 +25%
        f = feat(s, k, 9e9, 90.0)
        self.assertAlmostEqual(f["r0_x"], -11.0, places=3)
        self.assertAlmostEqual(f["gap"], -5.0, places=3)
        self.assertAlmostEqual(f["o2c"], (90 / 95 - 1) * 100, places=3)
        self.assertAlmostEqual(f["vol_ratio"], 4.0, places=3)
        self.assertAlmostEqual(f["pre60_x"], 25.0, places=3)
        self.assertAlmostEqual(f["mcap_b"], 10.0, places=3)  # 지금 9B × 100/90
        self.assertEqual(f["below_ma"], 0)
        self.assertIn("d5_x", f)

    def test_d5_missing_until_five_sessions_pass(self) -> None:
        s = series(105)
        self.assertNotIn("d5_x", feat(s, 100))


class JudgeTests(unittest.TestCase):
    def test_k1_waits_for_d5_and_eps(self) -> None:
        f = {"vol_ratio": 3.5}
        self.assertEqual(erules.judge("K1", f, "Industrials"), "wait")
        self.assertTrue(erules.eps_needed(f, "Industrials"))
        self.assertEqual(erules.judge("K1", {**f, "eps": 8.0, "d5_x": -4.0}, "Industrials"), "hit")
        self.assertEqual(erules.judge("K1", {**f, "eps": 20.0, "d5_x": -4.0}, "Industrials"), "no")
        self.assertEqual(erules.judge("K1", {**f, "eps": 8.0, "d5_x": -1.0}, "Industrials"), "no")

    def test_eps_not_needed_when_other_conditions_fail(self) -> None:
        f = {"vol_ratio": 1.0}
        self.assertFalse(erules.eps_needed(f, "Finance"))

    def test_avoid_rules_x1_and_x3(self) -> None:
        self.assertEqual(erules.judge("X1", {"r0_sig": 3.5, "gap": 4.0, "o2c": 1.5}, "Industrials"), "hit")
        self.assertEqual(erules.judge("X1", {"r0_sig": 3.5, "gap": 4.0, "o2c": 1.5}, "Technology"), "no")
        self.assertEqual(erules.judge("X3", {"d5_x": 3.0}, "Finance"), "hit")
        self.assertEqual(erules.judge("X3", {}, "Finance"), "wait")
        self.assertEqual(erules.judge("X3", {"d5_x": 3.0}, "Technology"), "no")

    def test_only_three_surviving_rules_tracked(self) -> None:
        self.assertEqual(sorted(erules.RULES), ["K1", "X1", "X3"])
        for code, rule in erules.RULES.items():
            self.assertTrue(set(rule["preds"]) <= set(erules.PRED), code)
            self.assertIn(rule["out"], erules.OUTCOMES, code)


class OutcomeTests(unittest.TestCase):
    def test_open_entry_running_then_closed(self) -> None:
        c = np.linspace(100, 130, 31)
        o = c - 1.0
        sc = so = np.full(31, 400.0)
        running = erules.outcome(c, o, sc, so, 1, 40, 30)
        self.assertTrue(running["entered"])
        self.assertFalse(running["closed"])
        self.assertAlmostEqual(running["raw"], (130 / o[1] - 1) * 100, places=2)
        self.assertAlmostEqual(running["x"], (130 / o[1] - 1) * 100, places=2)
        done = erules.outcome(c, o, sc, so, 1, 20, 30)
        self.assertTrue(done["closed"])
        self.assertEqual(done["days"], 19)
        later = erules.outcome(c, o, sc, so, 35, 50, 30)
        self.assertFalse(later["entered"])
        self.assertIsNone(later["raw"])
        self.assertIsNone(later["x"])

    def test_raw_and_excess_open_to_close(self) -> None:
        c, o = np.array([100.0, 110.0]), np.array([100.0, 100.0])
        sc, so = np.array([400.0, 420.0]), np.array([400.0, 400.0])
        self.assertAlmostEqual(erules.raw_open(c, o, 0, 1), 10.0, places=3)
        self.assertAlmostEqual(erules.excess_open(c, o, sc, so, 0, 1), 5.0, places=3)


class StatsTests(unittest.TestCase):
    @staticmethod
    def ev(code: str | None, x: float, key: str, raw: float | None = None, closed: bool = True, reaction: str = "2026-10-15") -> dict:
        return {"hits": [code] if code else [], "reaction": reaction,
                "out": {key: {"entered": True, "closed": closed, "raw": x if raw is None else raw, "x": x}}}

    def test_building_until_ten(self) -> None:
        self.assertEqual(erules.rule_stats([self.ev("K1", -1.0, "o5_h20")] * 9, "K1")["state"], "building")

    def test_buy_alarm_uses_account_return_first(self) -> None:
        evs = [self.ev("K1", 1.0, "o5_h20", raw=-2.0)] * 6 + [self.ev("K1", 3.0, "o5_h20", raw=1.0)] * 4 + [self.ev(None, 1.0, "o5_h20", raw=1.0)] * 10
        st = erules.rule_stats(evs, "K1")
        self.assertEqual((st["n"], st["raw_win"], st["state"]), (10, 0.4, "alarm"))
        self.assertEqual((st["base_n"], st["base_win"]), (20, 1.0))

    def test_avoid_rule_holds_when_actual_returns_negative_even_if_spy_drops(self) -> None:
        # SPY가 더 크게 빠져 SPY 대비 초과수익(x)은 플러스지만 실제 수익(raw)이 마이너스면 회피 규칙은 유지된다
        evs = [self.ev("X1", 1.5, "o5_h20", raw=-3.0)] * 6 + [self.ev("X1", -1.0, "o5_h20", raw=1.0)] * 4
        self.assertEqual(erules.rule_stats(evs, "X1")["state"], "holding")
        # 절반 넘게 실제로 돈을 벌면 회피 규칙 경보
        evs_bad = [self.ev("X1", 2.0, "o5_h20", raw=3.0)] * 6 + [self.ev("X1", -1.0, "o5_h20", raw=-1.0)] * 4
        self.assertEqual(erules.rule_stats(evs_bad, "X1")["state"], "alarm")

    def test_open_cases_included_in_all_raw_stats(self) -> None:
        evs = [self.ev("X3", -2.0, "o5_nx", raw=-5.0, closed=False)] * 3 + [self.ev("X3", 1.0, "o5_nx", raw=1.0, closed=False)]
        st = erules.rule_stats(evs, "X3")
        self.assertEqual(st["n"], 0)
        self.assertEqual(st["all_n"], 4)
        self.assertEqual(st["all_raw_win"], 0.25)
        self.assertAlmostEqual(st["all_raw_mean"], -3.5, places=2)


class CalendarTests(unittest.TestCase):
    @mock.patch.object(erules.requests, "get")
    def test_valid_calendar_and_empty_holiday(self, get):
        response = get.return_value
        data = {"asOf": "Wed, Nov 4, 2026", "rows": [{"symbol": " abc ", "time": "time-after-hours"}]}
        response.json.return_value = {"status": {"rCode": 200}, "data": data}
        self.assertEqual(erules.fetch_calendar("2026-11-04"), [
            {"symbol": "ABC", "time": "time-after-hours", "name": ""}])
        data["rows"] = None
        self.assertEqual(erules.fetch_calendar("2026-11-04"), [])

    @mock.patch.object(erules.requests, "get")
    def test_failed_or_wrong_day_keeps_previous_calendar(self, get):
        day = "2026-11-04"
        previous = [{"symbol": "ABC", "time": "time-after-hours"}]
        state = {"calendar": {day: previous}}
        response = get.return_value
        with mock.patch.object(erules.pd, "bdate_range", return_value=[pd.Timestamp(day)]):
            for data in [None, {"asOf": "Thu, Nov 5, 2026", "rows": []}]:
                response.json.return_value = {"status": {"rCode": 200}, "data": data}
                warnings = []
                erules.refresh_calendar(state, {}, day, warnings)
                self.assertEqual(state["calendar"][day], previous)
                self.assertEqual(len(warnings), 1)
            response.raise_for_status.side_effect = erules.requests.HTTPError("403")
            warnings = []
            erules.refresh_calendar(state, {}, day, warnings)
            self.assertEqual(state["calendar"][day], previous)
            self.assertEqual(len(warnings), 1)


class ReactionDayTests(unittest.TestCase):
    cal = market_calendar()

    def test_sec_after_close_is_next_session(self) -> None:
        self.assertEqual(erules.reaction_day(self.cal, "2026-10-22 16:21", "2026-10-22", "time-not-supplied"), ("2026-10-23", "sec"))
        self.assertEqual(erules.reaction_day(self.cal, "2026-10-23 16:05", "2026-10-23", ""), ("2026-10-26", "sec"))  # 금 → 월

    def test_sec_before_open_is_same_session(self) -> None:
        self.assertEqual(erules.reaction_day(self.cal, "2026-10-28 06:02", "2026-10-28", ""), ("2026-10-28", "sec"))

    def test_fallbacks(self) -> None:
        self.assertEqual(erules.reaction_day(self.cal, None, "2026-10-28", "time-after-hours"), ("2026-10-29", "nasdaq"))
        self.assertEqual(erules.reaction_day(self.cal, None, "2026-10-28", "time-pre-market"), ("2026-10-28", "nasdaq"))
        self.assertEqual(erules.reaction_day(self.cal, None, "2026-10-22", "time-not-supplied", "2026-10-22 16:00"), ("2026-10-23", "yf"))
        self.assertEqual(erules.reaction_day(self.cal, None, "2026-10-22", "time-not-supplied", "2026-10-22 12:00"), (None, "unknown"))
        self.assertEqual(erules.reaction_day(self.cal, None, "2026-10-22", "time-not-supplied"), (None, "unknown"))


class StockUniverseTests(unittest.TestCase):
    def test_keeps_common_stocks_over_one_billion_and_caches_a_day(self) -> None:
        rows = [{"symbol": "AAA", "name": "Alpha Inc. Common Stock", "marketCap": "5000000000", "sector": "Technology"},
                {"symbol": "BBB", "name": "Beta Corp", "marketCap": "900000000"},              # 10억 달러 미만
                {"symbol": "CCCW", "name": "Gamma Warrant", "marketCap": "2000000000"},         # 워런트
                {"symbol": "DDD", "name": "Delta 6.5% Preferred", "marketCap": "3000000000"},   # 우선주
                {"symbol": "E.F", "name": "Echo Class B", "marketCap": "4000000000"},           # 기호 형식
                {"symbol": "GGG", "name": "Golf Co", "marketCap": "n/a"}]
        reply = mock.Mock()
        reply.json.return_value = {"data": {"rows": rows}}
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(erules, "UNIVERSE_PATH", Path(tmp) / "u.json"), \
                mock.patch.object(erules.requests, "get", return_value=reply) as get:
            self.assertEqual(sorted(erules.stock_universe(force=True)), ["AAA"])
            self.assertEqual(erules.stock_universe()["AAA"]["sector"], "Technology")
            self.assertEqual(get.call_count, 1)  # 두 번째는 하루 캐시


class FinalCloseTests(unittest.TestCase):
    def test_bar_counts_twenty_minutes_after_the_close(self) -> None:
        at = lambda s: pd.Timestamp(s).to_pydatetime()
        self.assertFalse(erules.final_close("2026-10-28", at("2026-10-28T19:00:00Z")))
        self.assertFalse(erules.final_close("2026-10-28", at("2026-10-28T20:10:00Z")), "auction still settling")
        self.assertTrue(erules.final_close("2026-10-28", at("2026-10-28T20:20:00Z")))
        self.assertFalse(erules.final_close("2026-11-26", at("2026-11-30T00:00:00Z")), "Thanksgiving")


class LedgerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cal = market_calendar()
        self.uni = {"AAA": {"name": "Aaa Corp", "cap": 9e9, "sector": "Technology"},
                    "BBB": {"name": "Bbb Inc", "cap": 50e9, "sector": "Industrials"}}

    def state_with(self, calendar: dict) -> dict:
        st = erules.empty_state()
        st["calendar"] = calendar
        return st

    def test_dedup_within_31_sessions_keeps_first(self) -> None:
        st = self.state_with({"2026-10-06": [{"symbol": "AAA", "time": "time-pre-market"}],
                              "2026-10-20": [{"symbol": "AAA", "time": "time-pre-market"}]})
        erules.build_events(st, self.uni, self.cal)
        self.assertEqual(list(st["events"]), ["AAA|2026-10-06"])

    def test_unknown_timing_recorded(self) -> None:
        st = self.state_with({"2026-10-06": [{"symbol": "BBB", "time": "time-not-supplied"}]})
        erules.build_events(st, self.uni, self.cal)
        self.assertEqual(st["events"], {})
        self.assertEqual(st["unknown_timing"], ["BBB 2026-10-06"])

    def test_score_and_payload(self) -> None:
        days = pd.bdate_range("2026-05-01", periods=140)
        st = self.state_with({days[110].strftime("%Y-%m-%d"): [{"symbol": "AAA", "time": "time-pre-market"}]})
        with mock.patch.object(erules, "LIVE_START", "2026-01-01"):
            erules.build_events(st, self.uni, self.cal)
        key = next(iter(st["events"]))
        st["eps"] = {key: {"fetched": "2026-10-01", "value": 8.0}}
        k = list(days).index(pd.Timestamp(st["events"][key]["reaction"]))
        c = np.full(140, 100.0)
        c[k + 5:] = 94.0  # 반응 뒤 5거래일 -6% (K1 조건)
        vol = np.full(140, 1_000.0)
        vol[k] = 5_000.0
        flat = np.full(140, 400.0)
        frame = lambda a, b: pd.DataFrame({"AAA": a, "SPY": b}, index=days)  # noqa: E731
        prices = {"Close": frame(c, flat), "Open": frame(c, flat), "High": frame(c * 1.01, flat + 1),
                  "Low": frame(c * 0.99, flat - 1), "Volume": frame(vol, np.full(140, 1e6))}
        need = erules.score_events(st, prices, self.uni, self.cal)
        ev = st["events"][key]
        self.assertEqual(ev["status"], "ok")
        self.assertIn("K1", ev["hits"])
        self.assertTrue(ev["out"]["o5_h20"]["closed"])
        self.assertAlmostEqual(ev["out"]["o5_h20"]["raw"], 0.0, places=3)
        self.assertAlmostEqual(ev["out"]["o5_h20"]["x"], 0.0, places=3)
        self.assertIsInstance(need, list)
        with tempfile.TemporaryDirectory() as tmp:
            data = erules.payload(path=Path(tmp) / "x.json", state=st)
        k1 = next(r for r in data["rules"] if r["code"] == "K1")
        self.assertEqual((len(k1["open"]), len(k1["closed"])), (0, 1))
        self.assertEqual(data["events_n"], 1)
        self.assertEqual(data["upcoming"], [])
        self.assertEqual(data["core"], {"avoid": ["X1", "X3"], "avoid_now": []})

    @staticmethod
    def mixed_state() -> dict:
        """K1 채점 시작 전 1건·진행 중 1건, X1·X3 진행 중 각 1건."""
        st = erules.empty_state()
        pending = {k: {"entered": False, "closed": False, "raw": None, "x": None, "days": 0} for k in erules.OUTCOMES}
        running = {k: {"entered": True, "closed": False, "raw": -3.0, "x": -2.0, "days": 5} for k in erules.OUTCOMES}
        base = {"name": "", "sector": "Industrials", "ai": "", "cal_day": "2026-10-28", "status": "ok",
                "timing": {"src": "sec"}, "entry_dates": {"6": "2026-11-05"}, "features": {}, "waits": []}
        st["events"] = {
            "AAA|2026-10-28": {**base, "ticker": "AAA", "reaction": "2026-10-28", "hits": ["K1", "K2"], "out": pending},
            "BBB|2026-10-28": {**base, "ticker": "BBB", "reaction": "2026-10-28", "hits": ["X1"], "out": running},
            "CCC|2026-10-28": {**base, "sector": "Finance", "ticker": "CCC", "reaction": "2026-10-28", "hits": ["X3"], "out": running},
            "DDD|2026-10-28": {**base, "ticker": "DDD", "reaction": "2026-10-28", "hits": ["K1"], "out": running},
        }
        return st

    def test_k1_is_recorded_but_not_listed_as_a_buy(self) -> None:
        data = erules.payload(state=self.mixed_state())
        # 매수 목록은 자료에 아예 없고, 운영 목록에는 추격 금지 X1·X3만 있다(2026-12-16 사용자 결정)
        self.assertEqual(set(data["core"]), {"avoid", "avoid_now"})
        self.assertEqual(sorted((r["ticker"], r["code"]) for r in data["core"]["avoid_now"]), [("BBB", "X1"), ("CCC", "X3")])
        self.assertEqual({r["code"]: r["core"] for r in data["rules"]}, {"K1": False, "X1": True, "X3": True})
        # K1 기록과 채점은 이어진다
        k1 = next(r for r in data["rules"] if r["code"] == "K1")
        self.assertEqual([(r["ticker"], r["raw"]) for r in k1["open"]], [("DDD", -3.0)])
        self.assertEqual((k1["live"]["all_n"], k1["live"]["all_raw_mean"]), (1, -3.0))
        self.assertEqual([(r["ticker"], r["code"], r["entry_date"]) for r in data["upcoming"]], [("AAA", "K1", "2026-11-05")])

    def test_summary_marks_k1_record_only(self) -> None:
        data = erules.payload(state=self.mixed_state())
        with mock.patch.object(erules, "payload", return_value=data), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(erules.main(["summary"]), 0)
        self.assertIn("K1 실적 괜찮은데 5일 밀림(매수 제외·기록만)", out.getvalue())
        self.assertIn("채점 시작 2026-11-05 시가 · K1 AAA", out.getvalue())
        self.assertNotIn("진입 예정", out.getvalue())

    def test_screen_has_no_buy_list(self) -> None:
        text = (erules.config.STATIC / "erules.js").read_text(encoding="utf-8")
        buy_words = ("매수 볼 종목", "매수 후보", "매수 예정일", "시가 매수", "core.entries")
        self.assertEqual([w for w in buy_words if w in text], [])

    def test_read_state_rejects_other_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.json"
            p.write_text('{"version": 2}', encoding="utf-8")
            with self.assertRaises(erules.ErulesError):
                erules.read_state(p)
            self.assertEqual(erules.read_state(Path(tmp) / "none.json")["version"], 1)


if __name__ == "__main__":
    unittest.main()
