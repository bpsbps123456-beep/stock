"""논문 전략 검증기(paperlab): 체결 시점·비용·구간·판정·검증이 정본(docs/paper_lab.md)대로인지 본다."""

import types
import unittest
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from paperlab import config, data, engine, evaluate, spec, store, tools, triage, verify


def _panel(opens: dict, start="2026-01-05") -> data.Panel:
    index = pd.bdate_range(start, periods=len(next(iter(opens.values()))))
    frame = pd.DataFrame(opens, index=index, dtype=float)
    return data.Panel({f: frame.copy() for f in data.FIELDS}, list(opens))


class EngineTest(unittest.TestCase):
    def test_weight_decided_at_close_is_filled_at_next_open(self):
        panel = _panel({"A": [100, 110, 121, 133.1, 146.41]})
        weights = pd.DataFrame({"A": [1.0, 1.0, 1.0, 1.0, 1.0]}, index=panel.dates)
        sim = engine.simulate(panel, weights, cost_per_side=0.0)
        # 첫날 종가에 정한 비중은 둘째 날 시가부터 든다. 첫날의 시가→시가 수익은 못 먹는다.
        self.assertEqual(len(sim), 4)
        self.assertAlmostEqual(sim["gross"].iloc[0], 0.0)
        self.assertAlmostEqual(sim["gross"].iloc[1], 0.10)
        self.assertAlmostEqual(engine.total(sim["net"]), 1.1 ** 3 - 1)

    def test_cost_is_charged_on_changed_weight_only(self):
        panel = _panel({"A": [100] * 6, "B": [100] * 6})
        weights = pd.DataFrame({"A": [1, 1, 0, 0, 0, 0], "B": [0, 0, 1, 1, 1, 1]}, index=panel.dates, dtype=float)
        sim = engine.simulate(panel, weights, cost_per_side=0.001)
        self.assertAlmostEqual(sim["cost"].sum(), 0.001 * (1 + 2))   # 첫 매수 1 + 교체 2(판 것 1, 산 것 1)
        self.assertEqual(int((sim["turnover"] > 0).sum()), 2)

    def test_long_only_clips_shorts_and_gross_is_capped(self):
        panel = _panel({"A": [100] * 4, "B": [100] * 4})
        weights = pd.DataFrame({"A": [2.0] * 4, "B": [-1.0] * 4}, index=panel.dates)
        clean = engine.clean_weights(panel, weights, long_only=True, max_gross=1.0)
        self.assertTrue((clean["B"] == 0).all())
        self.assertTrue(np.allclose(clean["A"], 1.0))

    def test_crash_windows_are_inside_2026_and_ordered(self):
        index = pd.bdate_range("2025-12-01", "2026-12-02")
        win = engine.windows(index)
        self.assertTrue((win["full"] >= "2026-01-01").all())
        self.assertEqual(len(win["h1"]) + len(win["h2"]), len(win["full"]))
        for i, crash in enumerate(config.CRASHES, 1):
            decline, rebound = win[f"crash{i}_decline"], win[f"crash{i}_rebound"]
            self.assertTrue(decline[0] > pd.Timestamp(crash["peak"]))
            self.assertEqual(decline[-1], pd.Timestamp(crash["trough"]))
            self.assertTrue(rebound[0] > decline[-1])
            self.assertLessEqual(len(rebound), config.REBOUND_DAYS)

    def test_bootstrap_p_separates_real_edge_from_noise(self):
        rng = np.random.default_rng(1)
        noise = pd.Series(rng.standard_normal(230) * 0.01)
        self.assertGreater(engine.bootstrap_p(noise - noise.mean()), 0.3)
        self.assertLess(engine.bootstrap_p(noise + 0.004), 0.01)

    def test_index_only_holiday_rows_do_not_break_open_to_open(self):
        index = pd.to_datetime(["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"])
        opens = pd.DataFrame({"A": [100, 110, np.nan, 121, 133.1], "^VIX": [20, 21, 22, 23, 24]}, index=index)
        fields = data.stock_sessions({f: opens.copy() for f in data.FIELDS}, ["A"])
        panel = data.Panel(fields, ["A"])
        self.assertNotIn(pd.Timestamp("2026-11-26"), panel.dates)       # 보조 지수만 있는 휴장일
        sim = engine.simulate(panel, pd.DataFrame({"A": 1.0}, index=panel.dates), cost_per_side=0.001)
        self.assertAlmostEqual(sim["gross"].loc["2026-11-25"], 0.10)    # 휴장을 건너뛴 시가→시가 수익이 살아 있다
        self.assertEqual(int((sim["turnover"] > 0).sum()), 1)           # 휴장 전후로 없는 매매가 생기지 않는다

    def test_unfinished_session_is_dropped(self):
        frame = pd.DataFrame({"x": [1, 2]}, index=pd.to_datetime(["2026-12-02", "2026-12-03"]))
        during = datetime(2026, 12, 3, 11, 0, tzinfo=ZoneInfo("America/New_York"))
        after = datetime(2026, 12, 3, 17, 0, tzinfo=ZoneInfo("America/New_York"))
        self.assertEqual(len(data._completed(frame, during)), 1)
        self.assertEqual(len(data._completed(frame, after)), 2)


def _summary(full, h1, h2, recent, crashes, p, differs=200):
    out = {"full": {"excess": full}, "h1": {"excess": h1}, "h2": {"excess": h2}, "recent": {"excess": recent},
           "bootstrap_p": p, "activity": {"days_differs": differs}}
    for i, value in enumerate(crashes, 1):
        out[f"crash{i}_episode"] = {"excess": value}
    return out


class VerdictTest(unittest.TestCase):
    good = _summary(0.2, 0.1, 0.1, 0.05, [0.02, 0.03, -0.01], 0.03)

    def test_all_gates_pass_is_works(self):
        verdict, _, gates = evaluate.judge(self.good, [0.1, 0.1, 0.1, -0.1], self.good)
        self.assertEqual(verdict, "WORKS")
        self.assertEqual(len(gates), 8)   # 비용은 판정 관문이 아니다(본값 0%, 2026-12-10)

    def test_delay_and_best_weeks_gates(self):
        late = _summary(-0.01, 0.1, 0.1, 0.05, [0.02, 0.03, -0.01], 0.03)
        verdict, _, gates = evaluate.judge(self.good, [0.1] * 4, self.good, self.good, 0.05)
        self.assertEqual((verdict, len(gates)), ("WORKS", 10))
        verdict, reason, _ = evaluate.judge(self.good, [0.1] * 4, self.good, late, 0.05)
        self.assertEqual(verdict, "FAILED")
        self.assertIn("하루 지연", reason)
        verdict, reason, _ = evaluate.judge(self.good, [0.1] * 4, self.good, self.good, -0.01)
        self.assertIn("최고 3주 빼기", reason)

    def test_excess_without_best_weeks(self):
        import pandas as pd
        from paperlab import engine
        days = pd.bdate_range("2026-01-05", "2026-02-27")
        net = pd.Series(0.0, index=days)
        net.iloc[:5] = 0.02                      # 첫 주에만 큰 초과
        net.iloc[5:] = 0.001
        bench = pd.Series(0.0, index=days)
        self.assertGreater(engine.total(net), 0.1)
        dropped = engine.excess_without_best_weeks(net, bench, 3)
        self.assertAlmostEqual(dropped, (1.001 ** 25) - 1, places=9)   # 8주 중 상위 3주(첫 주 + 두 주) 제외

    def test_first_half_only_is_decayed(self):
        faded = _summary(0.05, 0.12, -0.06, -0.04, [0.02, 0.03, -0.01], 0.2)
        verdict, reason, _ = evaluate.judge(faded, [0.1] * 4, faded)
        self.assertEqual(verdict, "DECAYED")
        self.assertIn("최근 분기", reason)

    def test_weak_everywhere_is_failed(self):
        bad = _summary(-0.05, -0.02, -0.03, -0.01, [-0.02, -0.03, -0.01], 0.8)
        self.assertEqual(evaluate.judge(bad, [-0.1] * 4, bad)[0], "FAILED")

    def test_one_failed_stress_gate_blocks_works(self):
        for label, kwargs in (
            ("설정값 이웃", {"neighbors": [0.1, -0.1, -0.1, -0.1]}),
            ("다른 종목", {"alt": _summary(-0.02, 0, 0, 0, [0, 0, 0], 0.5)}),
            ("우연 확률", {"base": _summary(0.2, 0.1, 0.1, 0.05, [0.02, 0.03, -0.01], 0.4)}),
            ("급락 3건", {"base": _summary(0.2, 0.1, 0.1, 0.05, [0.02, -0.03, -0.01], 0.03)}),
        ):
            base = kwargs.get("base", self.good)
            verdict, reason, _ = evaluate.judge(base, kwargs.get("neighbors", [0.1] * 4), kwargs.get("alt", self.good))
            self.assertEqual(verdict, "FAILED", label)
            self.assertIn(label, reason)

    def test_one_or_two_trades_is_not_testable(self):
        rare = dict(self.good, activity={"days_differs": 200, "trade_days": 2})
        verdict, reason, _ = evaluate.judge(rare, [0.1] * 4, rare)
        self.assertEqual(verdict, "NOT TESTABLE")
        self.assertIn("매매한 날", reason)

    def test_no_activity_is_not_testable(self):
        idle = _summary(0.0, 0.0, 0.0, 0.0, [0, 0, 0], 1.0, differs=3)
        self.assertEqual(evaluate.judge(idle, [0.0] * 4, idle)[0], "NOT TESTABLE")


class VerifyTest(unittest.TestCase):
    item = {"slug": "t", "implementation": {"universe": {"tickers": ["A", "B", "C"]}, "benchmark": "equal_weight"}}

    def _module(self, fast, slow):
        return types.SimpleNamespace(PARAMS={"n": 5}, NEIGHBORS=[], MIN_HISTORY=40, signal=fast, reference_signal=slow)

    def _run(self, module):
        original = spec.load_module
        spec.load_module = lambda item: module
        try:
            return verify.run(self.item, cases=10)
        finally:
            spec.load_module = original

    @staticmethod
    def _momentum(panel, params):
        mom = panel.close / panel.close.shift(params["n"]) - 1
        return (mom.rank(axis=1, ascending=False) == 1).astype(float)[panel.tradable]

    @staticmethod
    def _momentum_loop(panel, params):
        close = panel.close[panel.tradable]
        out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
        for i in range(params["n"], len(close)):
            mom = close.iloc[i] / close.iloc[i - params["n"]] - 1
            if mom.notna().any():
                out.iloc[i, list(close.columns).index(mom.idxmax())] = 1.0
        return out

    def test_matching_implementations_pass(self):
        result = self._run(self._module(self._momentum, self._momentum_loop))
        self.assertTrue(result["ok"], result)

    def test_formula_mismatch_is_caught(self):
        off_by_one = lambda panel, params: self._momentum_loop(panel, {"n": params["n"] + 1})
        result = self._run(self._module(self._momentum, off_by_one))
        self.assertFalse(result["ok"])
        self.assertGreater(result["formula_mismatch"], 0)

    def test_future_information_is_caught(self):
        def peeking(panel, params):   # 내일 종가를 미리 본다
            ahead = panel.close.shift(-1) / panel.close - 1
            return (ahead > 0).astype(float)[panel.tradable]
        result = self._run(self._module(peeking, peeking))
        self.assertFalse(result["ok"])
        self.assertGreater(result["lookahead_leaks"], 0)


class IntakeTest(unittest.TestCase):
    def test_prefilter_keeps_rule_papers_and_drops_theory(self):
        rule = {"title": "A trading strategy on stock momentum",
                "abstract": "We buy stocks with high momentum and report Sharpe ratios out-of-sample."}
        theory = {"title": "Calibration of a stochastic control model",
                  "abstract": "We study option pricing and viscosity solutions for insurance."}
        self.assertTrue(triage.score(rule)["pass"])
        self.assertFalse(triage.score(theory)["pass"])
        self.assertFalse(triage.score({"title": rule["title"], "abstract": ""})["pass"])

    def test_known_paper_is_not_added_twice(self):
        state = {"last_fetch": None, "papers": {"arxiv:1": {"stage": "candidate"}}}
        original, config.INBOX = config.INBOX, config.ROOT / "tests" / "__pycache__" / "paperlab_inbox_test"
        try:
            fresh = store.add_records(state, [{"id": "arxiv:1", "source": "arxiv", "published": "2026-12-01"}],
                                      date(2026, 12, 4))
        finally:
            config.INBOX = original
        self.assertEqual(fresh, [])

    def test_first_fetch_looks_back_and_later_fetch_overlaps_one_day(self):
        today = date(2026, 12, 4)
        self.assertEqual((today - store.since_date({"last_fetch": None}, today)).days, config.FIRST_FETCH_DAYS)
        self.assertEqual(store.since_date({"last_fetch": "2026-12-03"}, today), date(2026, 12, 2))

    def test_month_start_needs_no_future_bar(self):
        index = pd.bdate_range("2026-01-28", "2026-02-04")
        flags = tools.month_start(index)
        self.assertEqual(index[flags].tolist(), [pd.Timestamp("2026-02-02")])
        self.assertTrue((tools.month_start(index[:4]) == flags[:4]).all())   # 잘라도 같은 답


class SpecFilesTest(unittest.TestCase):
    def test_committed_specs_follow_the_schema(self):
        self.assertEqual(spec.check_all(), [])


if __name__ == "__main__":
    unittest.main()


class CostBasisTest(unittest.TestCase):
    def test_main_cost_is_zero_and_spread_is_sensitivity_only(self):
        from paperlab import config
        self.assertEqual(config.COST_PER_SIDE, 0.0)
        self.assertGreater(config.SENSITIVITY_COST, 0.0)
        _, _, gates = evaluate.judge(VerdictTest.good, [0.1] * 4, VerdictTest.good)
        self.assertNotIn("비용 2배", [g["key"] for g in gates])
