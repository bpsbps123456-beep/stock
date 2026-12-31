"""실험 탭 정본(desk/experiments.py): 연구 숫자와의 일치, 판정 잠금, 미래 정보, 덧붙이기 기록."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from desk import experiments as X
from desk import ledger, soxs_tape
from desk import soxs_rules as R

FLOW = X.ANALYSIS / "soxs_flow_20261225/results"
NEW = X.ANALYSIS / "soxs_soxl_rebalance_20261225/results"
M = R.MIN


def ns(text):
    return pd.Timestamp(text, tz=R.ET).value


def research_trades():
    d = pd.read_csv(FLOW / "trades.csv", float_precision="round_trip")
    return d[d.case.isin(X.CASES)].to_dict("records")


def trade(world, rule, entry, exit_, ret, case="lag1", paid=10.):
    entry, exit_ = ns(entry), ns(exit_) if exit_ else 0
    return dict(world=world, rule=rule, case=case, plan=entry - M, entry=entry, exit=exit_, paid=paid,
                sold=paid * (1 + ret), why="target" if exit_ else "open", ret=ret, shown=True)


class SignalTest(unittest.TestCase):
    def past(self, rets, world="S"):
        t0 = ns("2026-12-01 10:00")
        return X.Past([dict(world=world, rule="r1", entry=t0 + i * 10 * M, exit=t0 + (i * 10 + 5) * M, ret=r) for i, r in enumerate(rets)], world)

    def test_only_finished_trades_count(self):
        p = self.past([.01] * 5)
        self.assertIsNone(p.win(p.at[4] - 1, 5))
        self.assertEqual(p.win(p.at[4], 5), 1.)

    def test_threshold_is_inclusive(self):
        late = 2 ** 62
        for wins, side in ((9, X.SOXL_SIDE), (10, X.SOXS_SIDE)):
            S = self.past([.01] * wins + [-.01] * (20 - wins))
            w = X.weights(S, self.past([], "L"), late, False)
            self.assertEqual((w["flip"], w["hold"], w["live"]), (side,) * 3)
            self.assertEqual(w["rest"], X.REST if wins == 9 else X.SOXS_SIDE)
        self.assertEqual(X.weights(self.past([-.01] * 19), self.past([], "L"), late, False)["flip"], X.SOXS_SIDE)   # 20건 전에는 그대로

    def test_scale_and_rest_rules(self):
        S = self.past([.01] * 10 + [-.01] * 10)
        w = X.weights(S, self.past([.01] * 20, "L"), 2 ** 62, True)
        self.assertAlmostEqual(w["scale"][0], .5)
        self.assertEqual((w["dry10"], w["win20"], w["sma20"], w["long"], w["keep"]),
                         (X.REST, X.SOXL_SIDE, X.SOXL_SIDE, X.SOXL_SIDE, X.SOXS_SIDE))


class CapacityTest(unittest.TestCase):
    """지표마다 한도 1: 반대 판이 쓰고 남은 몫만 산다."""
    days = ["2026-12-14", "2026-12-15"]

    def run_(self, book, daily, **kw):
        parts = {id(q): [(i, r) for i, r in q["parts"]] for q in book}
        return X.run(sorted(book, key=lambda q: (q["plan"], q["world"])), parts, 0, self.days, daily, None, **kw)

    def q(self, world, entry, exit_, parts):
        return {**trade(world, "r1", entry, exit_, 0), "parts": parts}

    def test_switch_waits_for_the_open_trade(self):
        a = self.q("S", "2026-12-14 10:00", "2026-12-15 10:00", [(0, .06), (1, -.06)])
        b = self.q("L", "2026-12-15 09:00", "2026-12-15 11:00", [(1, .12)])
        c = self.q("L", "2026-12-15 12:00", "2026-12-15 13:00", [(1, .12)])
        r, taken = self.run_([a, b, c], {self.days[0]: (1., 0.), self.days[1]: (0., 1.)})
        self.assertEqual([id(x) for x in taken], [id(a), id(c)])        # b는 S가 자리를 다 쓰고 있어 못 산다
        np.testing.assert_allclose(r, [.01, (.94 * 1.12 - 1) / 6])

    def test_partial_sizes_share_the_slot(self):
        a = self.q("S", "2026-12-14 10:00", "2026-12-14 12:00", [(0, .10)])
        b = self.q("L", "2026-12-14 11:00", "2026-12-14 12:00", [(0, .10)])
        r, _ = self.run_([a, b], {self.days[0]: (.7, .6)})
        np.testing.assert_allclose(r[0], (1.07 * 1.03 - 1) / 6)

    def test_hold_uses_only_free_money(self):
        a = self.q("S", "2026-12-14 10:00", "2026-12-15 10:00", [(0, 0.), (1, 0.)])
        r, _ = self.run_([a], {self.days[0]: (1., 0.), self.days[1]: (0., 1.)}, hold=np.array([.05, .06]))
        np.testing.assert_allclose(r, [0, .06 * 5 / 6])


class VerdictTest(unittest.TestCase):
    def rows(self, n, f):
        days = [d.date().isoformat() for d in X.config.market_calendar().sessions_in_range("2026-12-28", "2027-12-31")[:n]]
        return [dict(session=d, ret={"lag1": {k: (f(i) if k == "flip" else 0.) for k in X.KEYS}}) for i, d in enumerate(days)]

    def test_needs_sixty_days_and_more_than_one_good_week(self):
        get = lambda n, f: X.summary(self.rows(n, f), "lag1")["flip"]["verdict"]     # noqa: E731
        self.assertEqual(get(59, lambda i: .01), "쌓는 중")
        self.assertEqual(get(60, lambda i: .01), "유지")
        self.assertEqual(get(60, lambda i: .5 if i == 7 else -.001), "재검토")
        self.assertEqual(get(90, lambda i: .01 if i < 60 else -.05), "유지")         # 60일째 결론을 뒤에 바꾸지 않는다
        self.assertEqual(X.summary([], "lag1")["flip"]["verdict"], "쌓는 중")


@unittest.skipUnless(soxs_tape.BASE.exists(), "바탕 분봉이 없습니다")
class ResearchTest(unittest.TestCase):
    """연구 거래를 넣으면 연구 표와 같은 숫자가 나와야 한다."""

    @classmethod
    def setUpClass(cls):
        cls.bars, cls.end = soxs_tape.base(), ns("2026-12-24 17:00")
        cls.trades = research_trades()
        cls.soxx = X.closes_of(cls.bars["SOXX"], cls.end)
        books = {c: tuple(X.Past(X.book_of(cls.trades, c), w) for w in "SL") for c in X.CASES}
        cls.use = {d: X.decide(books, cls.soxx, d) for d in X._days("2026-11-02", cls.end)}

    def check(self, first, column, case):
        tag = "" if case == "lag1" else "_shown"
        got = X.arms_daily(self.trades, self.bars, first, self.end, self.use, case)["arms"]
        tables = {}
        for a in X.ARMS:
            folder, _, name = a.source[0].split("/")
            path = X.ANALYSIS / folder / "results" / name.replace(".csv", tag + ".csv")
            table = tables.setdefault(path, pd.read_csv(path, index_col=0))
            with self.subTest(case=case, since=first, arm=a.key):
                self.assertAlmostEqual(X._cum(got[a.key][0]), table.loc[a.source[1], column], delta=5e-6)

    def test_same_as_research_tables(self):
        for case in X.CASES:
            self.check("2026-11-02", "11월 이후", case)
            self.check("2026-12-01", "12월", case)

    def test_first_day_buys_soxl_after_the_start(self):
        """기록 첫날의 SOXL 보유는 금요일 끝 가격이 아니라 일요일 밤 첫 봉에 산다."""
        day, soxl = "2026-12-21", self.bars["SOXL"]
        first = soxl[soxl.t >= R.session_start(day)].iloc[0]
        end = R.mark(soxl, np.array([ns("2026-12-21 20:00")]))[0]
        with patch.object(X, "START", day):
            got = X.arms_daily(self.trades, self.bars, day, self.end, self.use, "lag1")["arms"]["hold"][0]
        old = X.arms_daily(self.trades, self.bars, day, self.end, self.use, "lag1")["arms"]["hold"][0]
        self.assertEqual(self.use[day]["weights"]["lag1"]["hold"], [0., 1.])
        self.assertAlmostEqual(got[0], end / first.o - 1, places=12)
        self.assertGreater(got[0] - old[0], .06)
        np.testing.assert_array_equal(got[1:], old[1:])

    def test_soxx_closes_match(self):
        c = pd.read_csv(FLOW / "closes.csv", index_col=0).SOXX
        both = self.soxx.index.intersection(c.index)
        self.assertGreater(len(both), 75)
        np.testing.assert_allclose(self.soxx[both], c[both], rtol=1e-9)

    def test_every_decision_ignores_later_trades(self):
        for day in list(self.use)[::7]:
            t = X._asof(day)
            known = [q for q in self.trades if q["exit"] <= t]
            books = {c: tuple(X.Past(X.book_of(known, c), w) for w in "SL") for c in X.CASES}
            self.assertEqual(X.decide(books, self.soxx.loc[:self.use[day]["asof"]], day), self.use[day])


@unittest.skipUnless(soxs_tape.BASE.exists(), "바탕 분봉이 없습니다")
class RecordTest(unittest.TestCase):
    """12/16부터 시작했다고 치고 하루씩 기록한다."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.base = soxs_tape.base()
        for name, value in dict(START="2026-12-16", DECISIONS=self.dir / "decisions", DAILY=self.dir / "daily.jsonl",
                                TRADES=self.dir / "trades.jsonl", STATE=self.dir / "state.json", _early=lambda now, issues: None,
                                market=lambda: None).items():
            p = patch.object(X, name, value)
            p.start()
            self.addCleanup(p.stop)
        real, seen = X.compute, {}

        def once(now=None):         # 같은 시각의 두 번째 계산은 다시 쓴다(시험 시간 절반)
            key = str(now), len(X.locked())
            return seen.setdefault(key, None) or seen.update({key: real(now)}) or seen[key]
        for where, name, f in ((soxs_tape, "load", self.load), (X, "compute", once)):
            p = patch.object(where, name, f)
            p.start()
            self.addCleanup(p.stop)

    def load(self, now):
        end = (pd.Timestamp(now).value - soxs_tape.DELAY) // M * M
        return dict(bars={s: d[d.t + M <= end].reset_index(drop=True) for s, d in self.base.items()}, through=end, issues=[])

    def at(self, text):
        return X.record(pd.Timestamp(text, tz=R.ET))

    def test_day_by_day(self):
        self.assertEqual(self.at("2026-12-15 16:16")["added"], dict(decisions=0, daily=0, trades=0))      # 마감 봉이 아직 안 끝났다
        self.assertEqual(self.at("2026-12-15 16:17")["added"], dict(decisions=1, daily=0, trades=0))
        first = X.locked()["2026-12-16"]
        self.assertFalse(first["late"])
        self.assertEqual(self.at("2026-12-15 19:00")["added"]["decisions"], 0)
        self.assertEqual(X.locked()["2026-12-16"], first)
        got = self.at("2026-12-16 20:16")["added"]          # 하루가 끝났고 다음 판정은 20:00 ET을 넘겨 늦었다
        self.assertEqual((got["decisions"], got["daily"]), (1, 1))
        self.assertTrue(X.locked()["2026-12-17"]["late"])
        got = self.at("2026-12-22 17:00")                   # 며칠 꺼져 있었어도 모두 채운다
        self.assertEqual((got["ok"], got["added"]["decisions"], got["added"]["daily"]), (True, 4, 3))
        self.assertEqual([d for d, v in X.locked().items() if not v["late"]], ["2026-12-16", "2026-12-23"])
        rows = ledger.read(X.DAILY)
        self.assertEqual([r["session"] for r in rows], ["2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"])
        self.assertEqual([r["late"] for r in rows], [False, True, True, True])

        # 하루씩 쌓은 값이 한 번에 계산한 값과 같다
        end = ns("2026-12-21 20:00")
        trades = R.play(self.base, R.session_start(X.SINCE), end)
        whole = X.arms_daily(trades, self.base, X.START, end, X.locked(), "lag1")
        for k in X.KEYS:
            np.testing.assert_allclose([r["ret"]["lag1"][k] for r in rows], whole["arms"][k][0], atol=1e-7, err_msg=k)
        state = json.loads(X.STATE.read_text(encoding="utf-8"))
        self.assertEqual((state["decision"]["session"], len(state["days"]), state["late"]), ("2026-12-23", 4, 3))
        self.assertGreater(state["score"]["lag1"]["keep"]["trades"], 5)

    def test_changed_history_is_reported_not_rewritten(self):
        self.at("2026-12-17 17:00")
        daily, trades = X.DAILY.read_bytes(), X.TRADES.read_bytes()
        rows = [json.loads(x) for x in daily.decode().splitlines()]
        rows[0]["ret"]["lag1"]["keep"] += .01
        X.DAILY.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8", newline="\n")
        edited = X.DAILY.read_bytes()
        got = self.at("2026-12-17 17:00")
        self.assertFalse(got["ok"])
        self.assertIn("거래일 수익 1건", got["issues"][0])
        self.assertEqual((X.DAILY.read_bytes(), X.TRADES.read_bytes()), (edited, trades))

    def test_a_day_written_twice_counts_once(self):
        self.at("2026-12-17 17:00")
        once = json.loads(X.STATE.read_text(encoding="utf-8"))
        X.DAILY.write_bytes(X.DAILY.read_bytes() * 2)
        self.at("2026-12-17 17:00")
        twice = json.loads(X.STATE.read_text(encoding="utf-8"))
        self.assertEqual((twice["days"], twice["score"]), (once["days"], once["score"]))

    def test_nothing_is_written_when_two_runs_differ(self):
        real, n = X.compute, iter(range(9))

        def shaky(now=None):
            out = json.loads(json.dumps(real(now)))
            out["view"]["trend"][-1]["S"] = next(n)
            return out
        with patch.object(X, "compute", shaky), self.assertRaisesRegex(X.ExperimentError, "메모리"):
            self.at("2026-12-17 17:00")
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_one_clock_for_both_runs(self):
        seen, real = [], X.compute
        with patch.object(X, "compute", lambda now=None: seen.append(now) or real(pd.Timestamp("2026-12-17 17:00", tz=R.ET))):
            X.record()
        self.assertEqual((len(seen), seen[0]), (2, seen[1]))
        self.assertIsNotNone(seen[0])

    def test_different_downloads_are_not_called_a_memory_problem(self):
        n, real = iter(("", "받지 못했습니다")), X.compute
        with patch.object(X, "compute", lambda now=None: {**real(now), "issues": [next(n)]}), self.assertRaisesRegex(X.ExperimentError, "두 번 받은"):
            self.at("2026-12-17 17:00")

    def test_second_experiment_runs_even_if_the_first_fails(self):
        seen = []
        with patch.object(X, "_early", lambda now, issues: seen.append(now)), \
                patch.object(X, "compute", side_effect=soxs_tape.TapeError("봉이 없습니다")), self.assertRaises(soxs_tape.TapeError):
            self.at("2026-12-17 17:00")
        self.assertEqual(len(seen), 1)


class SpawnTest(unittest.TestCase):
    def go(self, *codes):
        class P:
            def __init__(self, c): self.returncode, self.stdout, self.stderr = c, "첫 줄\n마지막 줄\n", ""      # noqa: E701
        with patch.object(X.subprocess, "run", side_effect=[P(c) for c in codes]) as run:
            return X.spawn(), run.call_count

    def test_crash_is_retried_once(self):
        self.assertEqual(self.go(0), ((True, None), 1))
        self.assertEqual(self.go(3), ((False, "마지막 줄"), 1))              # 적었지만 살필 것이 있음
        self.assertEqual(self.go(3221225477, 0), ((True, None), 2))       # 접근 위반으로 죽으면 다시
        self.assertEqual(self.go(1, 1), ((False, "마지막 줄"), 2))


if __name__ == "__main__":
    unittest.main()
