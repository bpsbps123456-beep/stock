"""2일 가속 상위 3 관찰 탭(desk/semi_accel.py): 반도체 51 비교 트랙(2026-12-18)과 나스닥 상위 100 공식 트랙(2026-12-19).
네트워크 없이 받기 함수를 바꿔 끼운다. 반도체 51 트랙 시험은 build_track(U51)·TRACK_ORDER=("u51",)로 그 트랙만 돌린다."""

import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import requests

from desk import config, experiments, ops
from desk import semi_accel as sa

NY = "America/New_York"


def kst(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="Asia/Seoul")


def synth(sessions, tickers, accel=None, skip=None, seed=0):
    """세션마다 09:30부터 5분 칸 종가. accel 종목은 최근 2세션에 꾸준히 오른다. skip={티커: 뺄 세션 번호들}."""
    rng = np.random.default_rng(seed)
    nslot = [sa.slot_count(c) for _, c in sessions]
    parts = [pd.Timestamp(f"{d} 09:30", tz=NY) + pd.to_timedelta(np.arange(n) * 5, unit="min")
             for (d, _), n in zip(sessions, nslot)]
    idx = parts[0].append(parts[1:])
    sess = np.repeat(np.arange(len(sessions)), nslot)
    out = {}
    for T in tickers:
        lr = rng.normal(0, 0.001, len(idx))
        if T == accel:
            lr = lr + np.where(sess >= len(sessions) - 2, 0.003, 0.0)
        px = 100 * np.exp(np.cumsum(lr))
        df = pd.DataFrame({"Open": px, "Close": px}, index=idx)
        if skip and T in skip:
            df = df[~np.isin(sess, list(skip[T]))]
        out[T] = df
    return out


def fake_fetch(bars):
    def fetch(symbols, windows, now=None):
        return {T: bars[T] for T in symbols if T in bars}
    return fetch


class TempPaths(unittest.TestCase):
    """기록·원장·캐시를 임시 폴더로 돌린다(실제 data/derived/desk/semi_accel은 건드리지 않는다)."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name, value in (("PICKS", self.dir / "picks"), ("LEDGER", self.dir / "paper_ledger.jsonl"),
                            ("PAYLOAD", self.dir / "cache" / "payload.json"),
                            ("N100_PICKS", self.dir / "n100" / "picks"),
                            ("N100_LEDGER", self.dir / "n100" / "paper_ledger.jsonl"),
                            ("MEMBERS_CACHE", self.dir / "cache" / "n100_members"),
                            ("LIST_CACHE", self.dir / "cache" / "nasdaqlisted")):
            patcher = mock.patch.object(sa, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class MathTest(unittest.TestCase):
    def test_slope_matches_polyfit(self):
        rng = np.random.default_rng(1)
        for n in (7, 8, 11, 14):
            xs = rng.normal(0, 0.01, n)
            ref = np.polyfit(np.arange(1, n + 1), np.cumsum(xs), 1)[0] * sa.BPD
            self.assertAlmostEqual(sa.slope(xs), ref, places=12)
        self.assertTrue(np.isnan(sa.slope([0.1, np.nan, 0.2])))

    def test_half_day_slots_and_bars(self):
        sessions = sa.sessions_ending("2026-11-30", 3)   # 11/26 추수감사절 휴장, 11/27 조기 폐장
        self.assertEqual([d for d, _ in sessions], ["2026-11-25", "2026-11-27", "2026-11-30"])
        nslot = [sa.slot_count(c) for _, c in sessions]
        self.assertEqual(nslot, [78, 42, 78])
        off, bar_last, sess_bars = sa.layout(nslot)
        self.assertEqual([len(b) for b in sess_bars], [7, 4, 7])
        self.assertEqual(int(bar_last[sess_bars[1][-1]]), int(off[2] - 1))   # 조기 폐장 마지막 봉 = 12:55 칸
        self.assertEqual(int(bar_last[sess_bars[0][-1]]), 77)                 # 전일 마지막 봉 = 15:30~16:00의 15:55 칸

    def test_accelerating_ticker_ranks_first_on_half_day_window_too(self):
        uni = sa.universe()
        for day in ("2026-12-17", "2026-11-30"):
            sessions = sa.sessions_ending(day)
            res = sa.rank_signals(synth(sessions, uni, accel="NVDA"), sessions, uni)
            self.assertEqual(res["decision_date"], day)
            self.assertEqual(res["picks"][0]["ticker"], "NVDA")
            self.assertEqual(res["picks"][0]["sub"], uni["NVDA"])
            self.assertEqual(res["n_signals"], len(uni))
            top = res["picks"][0]
            self.assertAlmostEqual(top["s2"], top["s_recent"] - top["s_prior"], places=12)
            self.assertAlmostEqual(top["rel2d"], np.expm1(top["s0"]), places=12)
            self.assertEqual([r["rank"] for r in res["ranking"]], list(range(1, len(uni) + 1)))

    def test_tie_break_s0_then_ticker(self):
        rows = [{"ticker": "BBB", "s2": 0.1, "s0": 0.2}, {"ticker": "AAA", "s2": 0.1, "s0": 0.1},
                {"ticker": "CCC", "s2": 0.1, "s0": 0.2}, {"ticker": "DDD", "s2": 0.3, "s0": -1.0}]
        ranked = sa.order(rows)
        self.assertEqual([r["ticker"] for r in ranked], ["DDD", "BBB", "CCC", "AAA"])
        self.assertEqual([r["rank"] for r in ranked], [1, 2, 3, 4])

    def test_strict_missing_session_means_no_signal(self):
        uni = sa.universe()
        sessions = sa.sessions_ending("2026-12-17")       # 7세션: 번호 0..6, 결정 6
        bars = synth(sessions, uni, skip={"AMD": {4}, "MU": {2}, "AVGO": {1}})
        bars.pop("INTC")
        res = sa.rank_signals(bars, sessions, uni)
        have = {r["ticker"] for r in res["ranking"]}
        self.assertNotIn("AMD", have)      # t−2 정규장 봉 없음
        self.assertNotIn("MU", have)       # t−4 없음 → t−3 첫 봉 수익률이 결측
        self.assertIn("AVGO", have)        # t−5는 창 밖
        self.assertEqual(sorted(res["missing"]), ["AMD", "INTC", "MU"])

    def test_opens_prefers_0930_then_first_bar_before_10(self):
        idx = pd.DatetimeIndex([pd.Timestamp(f"2026-12-18 {t}", tz=NY) for t in ("09:25", "09:40", "09:45", "10:00")])
        late = pd.DataFrame({"Open": [1.0, 2.0, 3.0, 4.0], "Close": 1.0}, index=idx)
        early = pd.DataFrame({"Open": [5.0, 6.0]}, index=pd.DatetimeIndex(
            [pd.Timestamp("2026-12-18 09:30", tz=NY), pd.Timestamp("2026-12-18 09:35", tz=NY)]))
        only10 = pd.DataFrame({"Open": [7.0]}, index=pd.DatetimeIndex([pd.Timestamp("2026-12-18 10:00", tz=NY)]))
        self.assertEqual(sa.opens({"L": late, "E": early, "X": only10}, "2026-12-18"), {"L": 2.0, "E": 5.0})


class ScoreTest(unittest.TestCase):
    record = {"decision_date": "2026-12-17", "entry_date": "2026-12-18", "exit_date": "2026-12-21",
              "picks": [{"ticker": "A"}, {"ticker": "B"}, {"ticker": "C"}],
              "ranking": [{"ticker": t} for t in "ABCDE"], "missing": ["F"]}
    entry = {"A": 100.0, "B": 50.0, "D": 10.0, "E": 20.0, "F": 30.0, "SOXX": 200.0}
    exit_ = {"A": 110.0, "B": 45.0, "C": 9.0, "D": 12.0, "E": 20.0, "F": 33.0, "SOXX": 210.0}

    def test_strategy_ew_excess_and_pick_without_entry(self):
        row = sa.score(self.record, self.entry, self.exit_)
        self.assertAlmostEqual(row["ret"], 0.0)                         # (+10% −10%)/2, C는 진입 가격 없어 뺌
        self.assertAlmostEqual(row["ew"], (0.1 - 0.1 + 0.2 + 0 + 0.1) / 5)   # C 빼고 SOXX는 유니버스 아님
        self.assertAlmostEqual(row["excess_pp"], -6.0)
        self.assertAlmostEqual(row["soxx"], 0.05)
        self.assertEqual(row["n_ew"], 5)
        self.assertEqual(row["tickers"], ["A", "B", "C"])
        self.assertIsNone(row["picks"][2]["ret"])

    def test_entry_without_exit_is_not_scored(self):
        exit_ = {k: v for k, v in self.exit_.items() if k != "B"}
        self.assertIsNone(sa.score(self.record, self.entry, exit_))
        self.assertIsNone(sa.score(self.record, {}, {}))

    def test_all_picks_without_entry_is_cash(self):
        entry = {k: v for k, v in self.entry.items() if k not in "AB"}
        self.assertEqual(sa.score(self.record, entry, self.exit_)["ret"], 0.0)

    def test_transition(self):
        self.assertEqual(sa.transition(["A", "B", "C"], ["B", "D", "E"]),
                         {"sell": ["A", "C"], "keep": ["B"], "buy": ["D", "E"]})
        self.assertEqual(sa.transition(None, ["B", "D", "E"]), {"sell": [], "keep": [], "buy": ["B", "D", "E"]})

    def test_summary_verdict_thresholds(self):
        def rows(n, ret, ew):
            return [{"decision_date": f"d{i:03d}", "exit_date": f"x{i:03d}", "ret": ret, "ew": ew} for i in range(n)]
        s = sa.summarize(rows(39, 0.01, 0.0))["summary"]
        self.assertEqual((s["n_closed"], s["verdict"], s["wins"]), (39, "building", 39))
        self.assertEqual(sa.summarize(rows(40, 0.01, 0.0))["summary"]["verdict"], "holding")
        self.assertEqual(sa.summarize(rows(40, 0.0, 0.01))["summary"]["verdict"], "review")
        out = sa.summarize(rows(2, 0.1, 0.0))
        self.assertAlmostEqual(out["summary"]["cum_ret"], 0.21)
        self.assertAlmostEqual(out["summary"]["cum_excess_pp"], 21.0)
        self.assertEqual(out["curve"][-1], {"date": "x001", "strategy": 0.21, "ew": 0.0})


class TimingAndLockTest(TempPaths):
    def test_decision_waits_for_close_plus_20_minutes(self):
        self.assertEqual(sa.timing(kst("2026-12-18 06:10"))["decision"], "2026-12-16")   # 12/17 16:10 ET
        t = sa.timing(kst("2026-12-18 06:25"))
        self.assertEqual((t["decision"], t["entry"], t["exit"]), ("2026-12-17", "2026-12-18", "2026-12-21"))
        self.assertEqual(sa._kst(t["entry_open"]), "2026-12-18T23:30:00+09:00")
        self.assertEqual(sa.timing(kst("2026-11-28 03:30"))["decision"], "2026-11-27")    # 조기 폐장 13:00 + 20분

    def run_build(self, now, bars):
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)):
            return sa.build_track(sa.U51, kst(now))

    def test_lock_before_open_then_missed_after_open(self):
        uni = sa.universe()
        bars = synth(sa.sessions_ending("2026-12-17"), uni, accel="NVDA")
        out = self.run_build("2026-12-18 19:45", bars)
        path = sa.PICKS / "2026-12-17.json"
        self.assertTrue(path.exists())
        self.assertEqual(out["signal"]["lock"]["state"], "locked")
        self.assertEqual(out["signal"]["picks"][0]["ticker"], "NVDA")
        self.assertEqual(out["transition"]["buy"], [p["ticker"] for p in out["signal"]["picks"]])
        self.assertIsNone(out["issue"])
        rec = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((rec["rule"], rec["universe_n"], rec["entry_open_kst"]), (sa.RULE_CODE, 51, "2026-12-18T23:30:00+09:00"))
        self.assertEqual(rec["universe_sha"], sa.universe_sha(uni))
        self.assertEqual(out["paper"]["trades"][0]["status"], "waiting")
        # 개장 뒤에는 다시 계산해도 이미 잠긴 기록을 그대로 쓴다
        before = path.read_text(encoding="utf-8")
        out2 = self.run_build("2026-12-18 23:45", synth(sa.sessions_ending("2026-12-17"), uni, accel="AMD", seed=5))
        self.assertEqual(path.read_text(encoding="utf-8"), before)
        self.assertEqual(out2["signal"]["picks"][0]["ticker"], "NVDA")

    def test_no_record_after_entry_open_is_missed(self):
        bars = synth(sa.sessions_ending("2026-12-17"), sa.universe())
        out = self.run_build("2026-12-18 23:31", bars)
        self.assertFalse((sa.PICKS / "2026-12-17.json").exists())
        self.assertEqual(out["signal"]["lock"], {"state": "missed", "locked_at": None})
        self.assertEqual(out["paper"]["missed"], ["2026-12-17"])

    def test_start_gate(self):
        bars = synth(sa.sessions_ending("2026-12-16"), sa.universe())
        out = self.run_build("2026-12-17 19:00", bars)   # 결정 12/16 < 시행일
        self.assertFalse((sa.PICKS / "2026-12-16.json").exists())
        self.assertEqual(out["signal"]["lock"]["state"], "pending")
        self.assertIn("시행일", out["issue"])

    def test_too_few_signals_does_not_lock(self):
        uni = sorted(sa.universe())
        bars = synth(sa.sessions_ending("2026-12-17"), uni[:40])
        out = self.run_build("2026-12-18 19:45", bars)
        self.assertFalse((sa.PICKS / "2026-12-17.json").exists())
        self.assertEqual(out["signal"]["lock"]["state"], "pending")
        self.assertEqual(len(out["signal"]["missing"]), 11)
        self.assertIn("기준 45", out["issue"])

    def test_fetch_failure_is_an_issue_not_a_crash(self):
        def boom(symbols, windows, now=None):
            raise sa.SemiAccelError("Alpaca 5분봉 응답 오류 500(재시도 초과)")
        with mock.patch.object(sa, "fetch_bars", boom):
            out = sa.build_track(sa.U51, kst("2026-12-18 19:45"))
        self.assertIsNone(out["signal"])
        self.assertIn("500", out["issue"])
        self.assertEqual(out["transition"], {"sell": [], "keep": [], "buy": []})

    def test_lock_refuses_a_universe_other_than_the_frozen_one(self):
        uni = sa.universe()
        uni.pop("KEYS")
        uni["ANET"] = "스위치"   # 개수는 51 그대로
        t = sa.timing(kst("2026-12-18 19:45"))
        result = {"n_signals": 51, "picks": [], "ranking": [], "missing": []}
        rec, why = sa.try_lock(result, t, uni, kst("2026-12-18 19:45"))
        self.assertIsNone(rec)
        self.assertIn("고정 유니버스", why)
        self.assertFalse((sa.PICKS / "2026-12-17.json").exists())

    def test_request_waiting_across_the_open_never_writes_a_late_record(self):
        """A의 받기가 23:29:50~23:30:02에 걸리고, B는 23:29:52에 와서 A를 기다린다. 둘 다 기록을 쓰면 안 된다."""
        bars = synth(sa.sessions_ending("2026-12-17"), sa.universe(), accel="NVDA")
        clock = {"now": kst("2026-12-18 23:29:50")}
        a_in_fetch, a_release, b_waiting = threading.Event(), threading.Event(), threading.Event()
        calls = []

        def fetch(symbols, windows, now=None):
            calls.append(threading.current_thread().name)
            if len(calls) == 1:
                a_in_fetch.set()
                a_release.wait(5)
            return {T: bars[T] for T in symbols if T in bars}

        real = threading.Lock()

        class Gate:
            """진짜 잠금을 쓰되 B가 잠금 앞에 도착한 때를 알린다."""
            def __enter__(self):
                if threading.current_thread().name == "B":
                    b_waiting.set()
                real.acquire()
                return self

            def __exit__(self, *exc):
                real.release()
                return False

        out = {}

        def call():
            out[threading.current_thread().name] = sa.payload(force=True)
        with mock.patch.object(sa, "_clock", lambda: clock["now"]), mock.patch.object(sa, "_LOCK", Gate()), \
                mock.patch.object(sa, "fetch_bars", fetch), mock.patch.object(sa, "TRACK_ORDER", ("u51",)):
            a = threading.Thread(target=call, name="A")
            a.start()
            self.assertTrue(a_in_fetch.wait(5))
            clock["now"] = kst("2026-12-18 23:29:52")
            b = threading.Thread(target=call, name="B")
            b.start()
            self.assertTrue(b_waiting.wait(5))
            clock["now"] = kst("2026-12-18 23:30:02")   # A의 받기가 개장을 넘긴다
            a_release.set()
            a.join(10)
            b.join(10)
        self.assertEqual(calls, ["A", "B"])
        self.assertFalse((sa.PICKS / "2026-12-17.json").exists())
        for name in "AB":
            self.assertEqual(out[name]["signal"]["lock"], {"state": "missed", "locked_at": None}, name)
            self.assertEqual(out[name]["paper"]["missed"], ["2026-12-17"], name)

    def test_live_build_locks_with_wall_clock_before_open(self):
        bars = synth(sa.sessions_ending("2026-12-17"), sa.universe(), accel="NVDA")
        with mock.patch.object(sa, "_clock", lambda: kst("2026-12-18 23:29:30")), \
                mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), mock.patch.object(sa, "TRACK_ORDER", ("u51",)):
            out = sa.payload(force=True)
        self.assertEqual(out["signal"]["lock"], {"state": "locked", "locked_at": "2026-12-18T23:29:30+09:00"})
        self.assertTrue((sa.PICKS / "2026-12-17.json").exists())

    def test_payload_cache_reused_within_phase(self):
        bars = synth(sa.sessions_ending("2026-12-17"), sa.universe(), accel="NVDA")
        only51 = mock.patch.object(sa, "TRACK_ORDER", ("u51",))
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), only51:
            first = sa.payload(now=kst("2026-12-18 19:45"))
        calls = []
        with mock.patch.object(sa, "fetch_bars", lambda *a, **k: calls.append(1) or {}), only51:
            again = sa.payload(now=kst("2026-12-18 19:50"))
        self.assertEqual(calls, [])
        self.assertEqual(again["signal"], first["signal"])
        self.assertFalse(any(k.startswith("_") for k in again))


class PaperLedgerTest(TempPaths):
    def write_record(self, decision, entry, exit_, picks, ranking, missing=()):
        sa.PICKS.mkdir(parents=True, exist_ok=True)
        t = sa.timing(kst(f"{entry} 08:00"))
        self.assertEqual((t["decision"], t["entry"], t["exit"]), (decision, entry, exit_))
        rec = {"decision_date": decision, "entry_date": entry, "exit_date": exit_,
               "entry_open_kst": sa._kst(t["entry_open"]), "exit_open_kst": sa._kst(t["exit_open"]),
               "picks": [{"ticker": x} for x in picks], "ranking": [{"ticker": x} for x in ranking],
               "missing": list(missing)}
        (sa.PICKS / f"{decision}.json").write_text(json.dumps(rec), encoding="utf-8")

    def open_bars(self, prices):
        """{티커: {날짜: 09:30 시가}} → 5분봉."""
        out = {}
        for T, by_day in prices.items():
            idx = pd.DatetimeIndex([pd.Timestamp(f"{d} 09:30", tz=NY) for d in by_day])
            out[T] = pd.DataFrame({"Open": list(by_day.values()), "Close": list(by_day.values())}, index=idx)
        return out

    def test_scoring_is_idempotent_and_waits_for_full_open_window(self):
        self.write_record("2026-12-17", "2026-12-18", "2026-12-21", "ABC", "ABCDE", "F")
        bars = self.open_bars({"A": {"2026-12-18": 100, "2026-12-21": 110}, "B": {"2026-12-18": 50, "2026-12-21": 45},
                               "C": {"2026-12-21": 9}, "D": {"2026-12-18": 10, "2026-12-21": 12},
                               "E": {"2026-12-18": 20, "2026-12-21": 20}, "F": {"2026-12-18": 30, "2026-12-21": 33},
                               "SOXX": {"2026-12-18": 200, "2026-12-21": 210}})
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)):
            early = sa.score_pending(kst("2026-12-22 00:10"))   # 청산 시가 + 40분: 09:30~10:00 창이 아직 다 안 보임
            self.assertEqual(early["added"], 0)
            self.assertEqual(early["entry_px"]["2026-12-17"]["A"], 100)
            first = sa.score_pending(kst("2026-12-22 00:21"))
            second = sa.score_pending(kst("2026-12-23 07:00"))
        self.assertEqual((first["added"], second["added"]), (1, 0))
        rows = sa.ledger_rows()
        self.assertEqual(list(rows), ["2026-12-17"])
        self.assertAlmostEqual(rows["2026-12-17"]["excess_pp"], -6.0)
        book = sa.paper(sa.records(), rows, kst("2026-12-23 07:00"))
        self.assertEqual(book["trades"][0]["status"], "closed")
        self.assertEqual(book["summary"]["n_closed"], 1)
        self.assertEqual(book["curve"], [{"date": "2026-12-21", "strategy": 0.0, "ew": 0.06}])

    def timed_bars(self, prices):
        """{티커: {'YYYY-MM-DD HH:MM': (시가, 종가)}} → 5분봉."""
        out = {}
        for T, by_time in prices.items():
            idx = pd.DatetimeIndex([pd.Timestamp(k, tz=NY) for k in by_time])
            out[T] = pd.DataFrame({"Open": [o for o, _ in by_time.values()],
                                   "Close": [c for _, c in by_time.values()]}, index=idx)
        return out

    def test_missing_exit_open_waits_for_exit_close_then_uses_fallback(self):
        self.write_record("2026-12-17", "2026-12-18", "2026-12-21", "ABC", "ABCDEG", "F")
        bars = self.timed_bars({
            "A": {"2026-12-18 09:30": (100, 100), "2026-12-21 09:30": (110, 110)},
            "B": {"2026-12-18 09:30": (50, 49), "2026-12-18 15:55": (48, 48), "2026-12-21 10:15": (46, 46)},  # 10시 뒤 재개
            "C": {"2026-12-18 09:30": (10, 10), "2026-12-18 15:55": (11, 11), "2026-12-18 16:00": (12, 12)},  # 청산일 봉 없음
            "D": {"2026-12-18 09:30": (10, 10), "2026-12-21 09:30": (12, 12)},
            "E": {"2026-12-18 09:30": (20, 20), "2026-12-21 09:30": (20, 20)},
            "F": {"2026-12-18 09:30": (30, 30), "2026-12-21 09:30": (33, 33)},
            "G": {"2026-12-18 09:30": (40, 40), "2026-12-21 10:30": (44, 44)},   # 고르지 않은 종목은 연구처럼 EW에서 뺀다
        })
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)):
            early = sa.score_pending(kst("2026-12-22 00:21"))
            self.assertEqual(early["added"], 0)
            self.assertIn("B, C 청산 시가가 없어", early["issues"][0])
            self.assertIn("2026-12-22T06:16:00+09:00", early["issues"][0])   # 청산일 마감 16:00 ET + 16분
            self.assertEqual(sa.paper(sa.records(), sa.ledger_rows(), kst("2026-12-22 00:21"))["trades"][0]["status"],
                             "holding")
            late = sa.score_pending(kst("2026-12-22 07:00"))
            again = sa.score_pending(kst("2027-01-15 07:00"))
        self.assertEqual((late["added"], late["issues"]), (1, []))
        self.assertEqual((again["added"], again["issues"]), (0, []))
        row = sa.ledger_rows()["2026-12-17"]
        self.assertEqual(row["exit_type"], "fallback")
        self.assertEqual([(p["ticker"], p["exit"], p["exit_type"]) for p in row["picks"]],
                         [("A", 110, "open"), ("B", 46, "after_10"), ("C", 11, "last_close")])
        self.assertAlmostEqual(row["ret"], (0.10 - 0.08 + 0.10) / 3)
        self.assertAlmostEqual(row["ew"], (0.10 - 0.08 + 0.10 + 0.20 + 0.0 + 0.10) / 6)
        self.assertEqual(row["n_ew"], 6)
        book = sa.paper(sa.records(), sa.ledger_rows(), kst("2027-01-15 07:00"))
        self.assertEqual((book["trades"][0]["status"], book["trades"][0]["exit_type"]), ("closed", "fallback"))
        self.assertEqual(book["summary"]["n_closed"], 1)

    def test_fallback_exit_prefers_after_10_then_entry_day_close(self):
        bars = self.timed_bars({
            "B": {"2026-11-25 09:30": (5, 5), "2026-11-27 10:00": (7, 7), "2026-11-27 12:55": (8, 8),
                  "2026-11-27 13:00": (9, 9)},
            "C": {"2026-11-25 09:30": (5, 5), "2026-11-25 15:55": (6, 6), "2026-11-25 16:05": (6.5, 6.5),
                  "2026-11-27 13:05": (9, 9)},   # 조기 폐장 13:00 뒤 봉은 정규장이 아니다
        })
        self.assertEqual(sa.fallback_exit(bars, "2026-11-25", "2026-11-27"),
                         {"B": (7.0, "after_10"), "C": (6.0, "last_close")})

    def test_no_prices_at_all_stays_an_issue(self):
        self.write_record("2026-12-17", "2026-12-18", "2026-12-21", "ABC", "ABC")
        with mock.patch.object(sa, "fetch_bars", fake_fetch({})):
            res = sa.score_pending(kst("2026-12-22 07:00"))
        self.assertEqual(res["added"], 0)
        self.assertIn("받지 못해", res["issues"][0])

    def test_holding_record_is_the_one_sold_at_signal_entry(self):
        self.write_record("2026-12-17", "2026-12-18", "2026-12-21", ["AAOI", "ALAB", "CRDO"], sorted(sa.universe()))
        bars = synth(sa.sessions_ending("2026-12-18"), sa.universe(), accel="ALAB")
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)):
            out = sa.build_track(sa.U51, kst("2026-12-19 07:00"))   # 결정 12/18 → 진입 12/21(= 12/17 기록의 청산일)
        self.assertEqual(out["holding"]["tickers"], ["AAOI", "ALAB", "CRDO"])
        self.assertEqual(out["signal"]["picks"][0]["ticker"], "ALAB")
        self.assertIn("ALAB", out["transition"]["keep"])
        self.assertEqual(sorted(out["transition"]["sell"] + out["transition"]["keep"]), ["AAOI", "ALAB", "CRDO"])
        self.assertEqual([t["status"] for t in out["paper"]["trades"]], ["waiting", "holding"])


class FetchTest(unittest.TestCase):
    """Alpaca 응답 흉내: 쪽 넘김·429 재시도·403·끝 시각 자르기."""

    class Resp:
        def __init__(self, status, data=None):
            self.status_code, self.data = status, data

        def json(self):
            if self.data == "html":   # 200인데 본문이 JSON이 아님(중계 서버 안내 쪽·잘린 응답)
                raise requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)
            return self.data

    def run_fetch(self, responses, windows, now):
        seen = []

        def get(session, url, headers=None, params=None, timeout=None):
            seen.append(dict(params))
            return responses.pop(0)
        with mock.patch.object(sa, "_headers", return_value={}), mock.patch.object(sa._time, "sleep"), \
                mock.patch("requests.Session.get", get):
            return sa.fetch_bars(["AAA", "BBB"], windows, now), seen

    def test_pages_retry_and_parse(self):
        bar = lambda t, o: {"t": t, "o": o, "h": o, "l": o, "c": o + 1, "v": 10, "n": 1, "vw": o}  # noqa: E731
        responses = [self.Resp(429), self.Resp(200, {"bars": {"AAA": [bar("2026-12-17T14:30:00Z", 1.0)]}, "next_page_token": "p2"}),
                     self.Resp(200, {"bars": {"AAA": [bar("2026-12-17T14:35:00Z", 2.0)], "BBB": [bar("2026-12-17T14:30:00Z", 5.0)]},
                                     "next_page_token": None})]
        start = pd.Timestamp("2026-12-17 09:30", tz=NY)
        out, seen = self.run_fetch(responses, [(start, pd.Timestamp("2026-12-17 16:00", tz=NY))], kst("2026-12-18 19:45"))
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[2]["page_token"], "p2")
        self.assertEqual((seen[0]["timeframe"], seen[0]["feed"], seen[0]["adjustment"]), ("5Min", "sip", "split"))
        self.assertEqual(str(out["AAA"].index.tz), NY)
        self.assertEqual(list(out["AAA"]["Open"]), [1.0, 2.0])
        self.assertEqual(sa.opens(out, "2026-12-17"), {"AAA": 1.0, "BBB": 5.0})

    def test_end_clipped_to_16_minutes_ago_and_403(self):
        start = pd.Timestamp("2026-12-18 09:30", tz=NY)
        now = kst("2026-12-18 23:50")   # 09:50 ET → 끝 09:34 ET
        _, seen = self.run_fetch([self.Resp(200, {"bars": {}})], [(start, start + pd.Timedelta(minutes=30))], now)
        self.assertEqual(seen[0]["end"], "2026-12-18T14:34:00Z")
        out, seen = self.run_fetch([], [(start, start + pd.Timedelta(minutes=30))], kst("2026-12-18 23:40"))
        self.assertEqual((out, seen), ({}, []))   # 아직 볼 수 있는 구간이 없다
        with self.assertRaisesRegex(sa.SemiAccelError, "5분봉 요청을 거절"):
            self.run_fetch([self.Resp(403)], [(start, start + pd.Timedelta(minutes=30))], now)
        with mock.patch.object(sa, "_headers", return_value={}), mock.patch.object(sa._time, "sleep"), \
                mock.patch("requests.Session.get", lambda *a, **k: self.Resp(403)), \
                self.assertRaisesRegex(sa.SemiAccelError, "일봉 요청을 거절"):   # 일봉 받기도 같은 함수
            sa.fetch_daily(["AAA"], "2026-12-01", "2026-12-17", kst("2026-12-19 07:00"))

    def test_non_json_body_is_retried_then_a_semi_error(self):
        start = pd.Timestamp("2026-12-17 09:30", tz=NY)
        window = [(start, start + pd.Timedelta(minutes=30))]
        good = self.Resp(200, {"bars": {"AAA": [{"t": "2026-12-17T14:30:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}]}})
        out, seen = self.run_fetch([self.Resp(200, "html"), good], window, kst("2026-12-18 19:45"))
        self.assertEqual((len(seen), list(out)), (2, ["AAA"]))
        with self.assertRaisesRegex(sa.SemiAccelError, "JSON"):
            self.run_fetch([self.Resp(200, "html") for _ in range(5)], window, kst("2026-12-18 19:45"))
        with self.assertRaises(sa.SemiAccelError):
            self.run_fetch([self.Resp(200, {"bars": {"AAA": [{"o": 1}]}})], window, kst("2026-12-18 19:45"))   # t 없음

    def test_non_json_body_reaches_build_as_issue(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(sa, "PICKS", Path(folder) / "picks"), \
                mock.patch.object(sa, "LEDGER", Path(folder) / "paper_ledger.jsonl"), \
                mock.patch.object(sa, "_headers", return_value={}), mock.patch.object(sa._time, "sleep"), \
                mock.patch("requests.Session.get", lambda *a, **k: self.Resp(200, "html")):
            out = sa.build_track(sa.U51, kst("2026-12-18 19:45"))
        self.assertIsNone(out["signal"])
        self.assertIn("JSON", out["issue"])
        self.assertIn("headline_pp", out["research"])


class UniverseAndResearchTest(unittest.TestCase):
    def test_universe_is_frozen_to_research_inputs(self):
        """고정 유니버스 = 결과 계산 전 고정(freeze.json)한 연구 입력 목록의 종목(벤치마크 SOXX·SPY·QQQ 제외)."""
        base = config.ROOT / "data" / "derived" / "analysis" / "semi_rs_20261218"
        manifest = json.loads((base / "inputs_manifest.json").read_text(encoding="utf-8"))
        freeze = json.loads((base / "freeze.json").read_text(encoding="utf-8"))
        combined = hashlib.sha256("\n".join(f"{e['path']} {e['sha256']}" for e in manifest["files"]).encode()).hexdigest()
        self.assertEqual(combined[:12], freeze["inputs_manifest_sha12"])
        files = {Path(e["path"]).stem for e in manifest["files"] if "/sip5m/" in e["path"]}
        self.assertEqual(sorted(sa.universe()), sorted(files - {"SOXX", "SPY", "QQQ"}))
        self.assertEqual(len(sa.universe()), 51)
        self.assertEqual(sa.universe_sha(sa.universe()), sa.UNIVERSE_SHA)

    def test_universe_does_not_follow_watchlist_edits(self):
        import watchlist
        with mock.patch.dict(watchlist.AI_UNIVERSE, {"칩 설계": {"GPU·AI 가속기": ["NVDA"]}}):
            self.assertEqual(sa.universe(), sa.UNIVERSE)

    def test_research_block(self):
        r = sa.research()
        self.assertEqual(r["headline_pp"]["2026-05-08~2026-12-17"], 55.84)
        self.assertEqual(r["headline_pp"]["2025-03-10~2025-12-31"], 83.21)
        self.assertEqual(r["monthly"][0], {"month": "2026-05", "rep_cum": 40.22, "ew_cum": 14.32, "excess_pp": 25.89})
        self.assertTrue(all(m["month"].startswith("2026") for m in r["monthly"]))


def daily_rows(spec, sessions):
    """{티커: (종가, [세션별 거래량·VWAP 쌍 또는 None])} → fetch_daily 꼴 DataFrame."""
    rows = []
    for T, (close, per) in spec.items():
        for d, v in zip(sessions, per):
            if v is not None:
                rows.append((T, d, close, float(v[0]), float(v[1])))
    return pd.DataFrame(rows, columns=["symbol", "date", "close", "volume", "vwap"])


LIST_HEAD = "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares"


def nasdaq_text(rows, created="1218202618:01"):
    body = [LIST_HEAD] + [f"{s}|{name}|Q|{test}|N|100|{etf}|N" for s, name, test, etf in rows]
    return "\n".join(body + [f"File Creation Time: {created}|||||||"]) + "\n"


class NasdaqUniverseTest(TempPaths):
    """나스닥 상위 100 거름(연구 wide/code/engine.py member_fns 'N100'·symbols.py와 같은 정의)."""

    def test_parse_list_filters_like_research(self):
        rows = [("AAA", "Alpha Inc. - Common Stock", "N", "N"), ("QQQX", "Some ETF", "N", "Y"),
                ("TST", "Test Co", "Y", "N"), ("WWW", "W Corp - Warrant", "N", "N"),
                ("UUU", "U Acquisition Corp - Units", "N", "N"), ("PPP", "P Inc - 7.5% Notes due 2030", "N", "N"),
                ("BBB", "Beta Corp - Class A Common Stock", "N", "N")]
        with mock.patch.object(sa, "MIN_LISTED", 2):
            syms, created = sa.parse_nasdaq_list(nasdaq_text(rows))
        self.assertEqual((syms, created), (["AAA", "BBB"], "1218202618:01"))
        with mock.patch.object(sa, "MIN_LISTED", 3), self.assertRaisesRegex(sa.SemiAccelError, "2개뿐"):
            sa.parse_nasdaq_list(nasdaq_text(rows))
        with self.assertRaisesRegex(sa.SemiAccelError, "머리 줄"):
            sa.parse_nasdaq_list("<html>blocked</html>")
        with self.assertRaisesRegex(sa.SemiAccelError, "잘렸"):
            sa.parse_nasdaq_list(nasdaq_text(rows).replace("File Creation Time", "Fil"))

    def test_list_fetch_failure_uses_recent_saved_copy_only(self):
        sa.LIST_CACHE.mkdir(parents=True)
        (sa.LIST_CACHE / "2026-12-15.txt").write_text(nasdaq_text([("AAA", "Alpha", "N", "N")], "1215202618:01"),
                                                     encoding="utf-8")

        def fail():
            raise sa.SemiAccelError("나스닥 상장 목록 받기 실패(응답 503)")
        with mock.patch.object(sa, "_get_nasdaq_list", fail), mock.patch.object(sa, "MIN_LISTED", 1):
            syms, src = sa.nasdaq_listed(kst("2026-12-19 07:00"))
            self.assertEqual((syms, src["file"], src["created"]), (["AAA"], "2026-12-15.txt", "1215202618:01"))
            with self.assertRaisesRegex(sa.SemiAccelError, "503"):
                sa.nasdaq_listed(kst("2026-12-30 07:00"))   # 7일 넘은 저장본은 쓰지 않는다
        good = nasdaq_text([("BBB", "Beta", "N", "N")], "1218202618:01")
        with mock.patch.object(sa, "_get_nasdaq_list", lambda: good), mock.patch.object(sa, "MIN_LISTED", 1):
            syms, src = sa.nasdaq_listed(kst("2026-12-19 07:00"))
        self.assertEqual((syms, src["file"]), (["BBB"], "2026-12-18.txt"))   # 미국 날짜(12/18 ET)로 저장
        self.assertTrue((sa.LIST_CACHE / "2026-12-18.txt").exists())

    def test_members_price_presence_dv20_and_tie_break(self):
        sessions = [f"2026-11-{d:02d}" for d in (2, 3, 4, 5, 6, 9, 10)]
        full = lambda v: [(v, 10.0)] * 7   # noqa: E731  하루 거래대금 = 거래량 × VWAP
        spec = {
            "BIG": (50.0, full(300)),
            "MID": (50.0, full(200)),
            "TIE": (50.0, full(200)),                          # MID와 DV20 같음 → 티커 순(MID 먼저)
            "CHEAP": (4.99, full(900)),                        # $5 미만
            "GAP": (50.0, full(800)[:5] + [(0, 10.0)] + [(800, 10.0)]),   # 최근 5세션 중 거래 없는 날
            "NEW": (50.0, [None] * 4 + [(250, 10.0)] * 3),     # 상장 전 4세션은 중앙값에서 뺀다 → 2,500
            "ZERO": (50.0, [(240, 10.0)] * 3 + [(0, 10.0)] * 2 + [(240, 10.0)] * 2),  # 거래 없는 이틀(앞쪽)은 0으로 셈
            "OUT": (50.0, full(9999)),                         # 상장 목록에 없음
        }
        daily = daily_rows(spec, sessions)
        listed = [T for T in spec if T != "OUT"]
        with mock.patch.object(sa, "N_TOP", 5), mock.patch.object(sa, "PRESENT_WIN", 2):
            got = sa.n100_members(daily, listed, sessions)
        self.assertEqual([m["ticker"] for m in got], ["BIG", "NEW", "ZERO", "MID", "TIE"])
        self.assertEqual([m["dv20"] for m in got], [3000.0, 2500.0, 2400.0, 2000.0, 2000.0])
        with mock.patch.object(sa, "N_TOP", 5), mock.patch.object(sa, "PRESENT_WIN", 5):
            got = sa.n100_members(daily, listed, sessions)
        self.assertNotIn("NEW", [m["ticker"] for m in got])   # 5세션 모두 거래가 있어야 한다
        self.assertNotIn("GAP", [m["ticker"] for m in got])

    def test_universe_cache_and_thin_daily_guard(self):
        t = sa.timing(kst("2026-12-19 07:00"))
        cal = config.market_calendar()
        sessions = [d.date().isoformat() for d in cal.sessions_window(t["decision"], -sa.DAILY_LOOKBACK)]
        names = [f"T{i:03d}" for i in range(120)]
        spec = {T: (20.0, [(1000 + i, 10.0)] * len(sessions)) for i, T in enumerate(names)}
        daily = daily_rows(spec, sessions)
        calls = []

        def fetch(symbols, first, last, now=None):
            calls.append((len(symbols), first, last))
            return daily
        src = {"created": "x", "sha12": "y", "n": 120, "file": "2026-12-18.txt"}
        with mock.patch.object(sa, "nasdaq_listed", lambda now=None: (names, src)), \
                mock.patch.object(sa, "fetch_daily", fetch), mock.patch.object(sa, "MIN_DAILY", 200):
            with self.assertRaisesRegex(sa.SemiAccelError, "120개에만"):
                sa.n100_universe(t, kst("2026-12-19 07:00"))
        with mock.patch.object(sa, "nasdaq_listed", lambda now=None: (names, src)), \
                mock.patch.object(sa, "fetch_daily", fetch), mock.patch.object(sa, "MIN_DAILY", 100):
            early, meta0 = sa.n100_universe(t, kst("2026-12-19 07:00"))   # 17:00 ET: 장후 거래가 덜 든 일봉 → 잠정
            self.assertEqual((meta0["final"], meta0["final_at"]), (False, "2026-12-19T10:16:00+09:00"))
            self.assertFalse((sa.MEMBERS_CACHE / "2026-12-18.json").exists())   # 잠정 멤버는 캐시하지 않는다
            uni, meta = sa.n100_universe(t, kst("2026-12-19 12:00"))      # 22:00 ET: 확정 → 캐시
            again, _ = sa.n100_universe(t, kst("2026-12-19 18:00"))       # 결정일 캐시를 다시 쓴다
        self.assertEqual(len(calls), 3)
        self.assertTrue(meta["final"])
        self.assertEqual(early, uni)
        self.assertEqual(calls[-1], (120, sessions[0], "2026-12-18"))
        self.assertEqual(len(uni), 100)
        self.assertEqual(sorted(uni), sorted(names[20:]))            # 거래대금 큰 100개
        self.assertEqual(again, uni)
        self.assertEqual(meta["sessions"], [sessions[-20], "2026-12-18"])
        self.assertTrue((sa.MEMBERS_CACHE / "2026-12-18.json").exists())

    def test_semis_keep_their_label_inside_n100(self):
        meta = {"decision": "2026-12-18", "members": [{"ticker": "NVDA", "dv20": 3e10, "close": 180.0},
                                                       {"ticker": "AAPL", "dv20": 2e10, "close": 250.0}]}
        sa.MEMBERS_CACHE.mkdir(parents=True)
        with mock.patch.object(sa, "N_TOP", 2):
            (sa.MEMBERS_CACHE / "2026-12-18.json").write_text(json.dumps(meta), encoding="utf-8")
            uni, _ = sa.n100_universe({"decision": "2026-12-18"})
        self.assertEqual(uni, {"NVDA": "GPU·AI 가속기", "AAPL": None})


def n100_names(n=100):
    return [f"N{i:03d}" for i in range(n)]


def n100_meta(names):
    return {"decision": "x", "members": [{"ticker": T, "dv20": 1e9 - i, "close": 50.0} for i, T in enumerate(names)],
            "nasdaq_list": {"created": "1218202618:01", "sha12": "abc", "n": 3400, "file": "2026-12-18.txt"},
            "n_daily": 3300, "sessions": ["2026-11-20", "2026-12-18"]}


class N100TrackTest(TempPaths):
    def fake_universe(self, names):
        meta = n100_meta(names)
        return lambda t, now=None: ({T: None for T in names}, {**meta, "decision": t["decision"]})

    def build(self, now, bars, names):
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), \
                mock.patch.object(sa, "n100_universe", self.fake_universe(names)):
            return sa.build_track(sa.N100, kst(now))

    def test_locks_official_record_with_members(self):
        names = n100_names()
        bars = synth(sa.sessions_ending("2026-12-18"), names, accel="N042")
        out = self.build("2026-12-19 07:00", bars, names)
        self.assertIsNone(out["issue"])
        self.assertEqual(out["signal"]["lock"]["state"], "locked")
        self.assertEqual(out["signal"]["picks"][0]["ticker"], "N042")
        self.assertEqual(out["signal"]["picks"][0]["dv20_musd"], round((1e9 - 42) / 1e6, 1))
        self.assertEqual((out["rule"]["key"], out["rule"]["universe_n"], out["rule"]["ks"]), ("n100", 100, [1, 3, 5]))
        rec = json.loads((sa.N100_PICKS / "2026-12-18.json").read_text(encoding="utf-8"))
        self.assertEqual((rec["rule"], rec["track"], rec["universe_n"]), ("S2|60m|W2|K3|N100", "n100", 100))
        self.assertEqual(len(rec["universe"]["members"]), 100)
        self.assertEqual(rec["universe"]["nasdaq_list"]["sha12"], "abc")
        self.assertFalse(sa.PICKS.exists() and any(sa.PICKS.iterdir()))   # 반도체 51 폴더에는 쓰지 않는다

    def test_start_gate_and_member_count(self):
        names = n100_names()
        out = self.build("2026-12-18 07:00", synth(sa.sessions_ending("2026-12-17"), names), names)   # 결정 12/17
        self.assertEqual(out["signal"]["lock"]["state"], "pending")
        self.assertIn("시행일(2026-12-18)", out["issue"])
        t = sa.timing(kst("2026-12-19 07:00"))
        rec, why = sa.try_lock({"n_signals": 99, "picks": [], "ranking": [], "missing": []}, t,
                               {T: None for T in names[:99]}, kst("2026-12-19 07:00"), track=sa.N100)
        self.assertIsNone(rec)
        self.assertIn("99종목", why)

    def test_provisional_members_wait_without_issue(self):
        names = n100_names()
        bars = synth(sa.sessions_ending("2026-12-18"), names, accel="N042")
        meta = {**n100_meta(names), "decision": "2026-12-18", "final": False, "final_at": "2026-12-19T10:16:00+09:00"}
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), \
                mock.patch.object(sa, "n100_universe", lambda t, now=None: ({T: None for T in names}, meta)):
            out = sa.build_track(sa.N100, kst("2026-12-19 07:00"))
        self.assertIsNone(out["issue"])   # 예약 실행 실패가 아니다
        self.assertEqual(out["signal"]["lock"],
                         {"state": "pending", "locked_at": None, "wait_until": "2026-12-19T10:16:00+09:00"})
        self.assertEqual(out["signal"]["picks"][0]["ticker"], "N042")   # 화면에는 잠정 순위를 보인다
        self.assertFalse((sa.N100_PICKS / "2026-12-18.json").exists())
        out = self.build("2026-12-19 12:00", bars, names)   # 확정 멤버면 잠근다
        self.assertEqual(out["signal"]["lock"]["state"], "locked")

    def test_one_track_error_does_not_block_the_other(self):
        bars = synth(sa.sessions_ending("2026-12-18"), sa.universe(), accel="NVDA", seed=3)

        def boom(t, now=None):
            raise PermissionError("OneDrive 동기화 중")
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), mock.patch.object(sa, "n100_universe", boom):
            out = sa.build(kst("2026-12-19 07:00"))
        self.assertTrue(out["issue"].startswith("PermissionError: OneDrive"))
        self.assertIsNone(out["signal"])
        self.assertEqual(out["compare"]["signal"]["lock"]["state"], "locked")
        (sa.PICKS / "2026-12-18.json").unlink()
        real = sa.build_track

        def broken(track, now=None):
            if track.key == "n100":
                raise OSError("기록 폴더 읽기 실패")
            return real(track, now)
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), mock.patch.object(sa, "build_track", broken), \
                self.assertRaisesRegex(sa.SemiAccelError, "나스닥 상위 100: OSError: 기록 폴더"):
            sa.build(kst("2026-12-19 07:00"))
        self.assertTrue((sa.PICKS / "2026-12-18.json").exists())   # 공식 트랙이 터져도 비교 트랙은 잠갔다

    def test_too_few_signals_threshold_is_90(self):
        names = n100_names()
        bars = synth(sa.sessions_ending("2026-12-18"), names[:89])
        out = self.build("2026-12-19 07:00", bars, names)
        self.assertEqual(out["signal"]["lock"]["state"], "pending")
        self.assertIn("기준 90", out["issue"])

    def test_score_k1_k3_k5_with_fallback_on_a_top5_name(self):
        record = {"decision_date": "2026-12-18", "entry_date": "2026-12-21", "exit_date": "2026-12-22",
                  "picks": [{"ticker": t} for t in "ABC"],
                  "ranking": [{"rank": i, "ticker": t} for i, t in enumerate("ABCDEFG", 1)], "missing": []}
        entry = {"A": 100.0, "B": 100.0, "C": 100.0, "D": 100.0, "E": 100.0, "F": 100.0, "G": 100.0,
                 "QQQ": 500.0, "SOXX": 200.0}
        exit_ = {"A": 110.0, "B": 90.0, "C": 103.0, "D": 120.0, "F": 100.0, "G": 100.0, "QQQ": 505.0, "SOXX": 190.0}
        self.assertIsNone(sa.score(record, entry, exit_, ks=(1, 3, 5), benches=("QQQ", "SOXX")))   # E(5위) 청산 대기
        row = sa.score(record, entry, exit_, {"E": (95.0, "after_10")}, ks=(1, 3, 5), benches=("QQQ", "SOXX"))
        self.assertEqual(row["k_ret"], {"1": 0.1, "3": 0.01, "5": 0.036})
        self.assertAlmostEqual(row["ret"], row["k_ret"]["3"])
        self.assertAlmostEqual(row["ew"], (0.1 - 0.1 + 0.03 + 0.2 - 0.05 + 0 + 0) / 7)
        self.assertEqual((row["qqq"], row["soxx"]), (0.01, -0.05))
        self.assertEqual(row["exit_type"], "open")    # 대체 가격은 상위 5 비교에만 쓰였다
        self.assertNotIn("k_ret", sa.score(record, entry, {**exit_, "E": 95.0}))   # 반도체 51 방식은 그대로
        self.assertEqual(sa.tracked(record, (1, 3, 5)), ["A", "B", "C", "D", "E"])

    def test_summary_k_cum(self):
        rows = [{"decision_date": "a", "exit_date": "x", "ret": 0.1, "ew": 0.0, "k_ret": {"1": 0.2, "3": 0.1, "5": 0.0}},
                {"decision_date": "b", "exit_date": "y", "ret": -0.1, "ew": 0.0, "k_ret": {"1": 0.0, "3": -0.1, "5": 0.1}}]
        s = sa.summarize(rows)["summary"]
        self.assertEqual(s["k_cum"], {"1": 0.2, "3": -0.01, "5": 0.1})
        self.assertEqual(s["k_wins"], {"1": 1, "3": 1, "5": 1})
        self.assertNotIn("k_cum", sa.summarize([{**rows[0], "k_ret": None}, rows[1]])["summary"])

    def test_build_puts_official_first_and_semis_51_in_compare(self):
        names = n100_names()
        bars = {**synth(sa.sessions_ending("2026-12-18"), names, accel="N007"),
                **synth(sa.sessions_ending("2026-12-18"), sa.universe(), accel="NVDA", seed=3)}
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), \
                mock.patch.object(sa, "n100_universe", self.fake_universe(names)):
            out = sa.build(kst("2026-12-19 07:00"))
            cached = sa.payload(now=kst("2026-12-19 07:00"))
        self.assertEqual((out["rule"]["key"], out["compare"]["rule"]["key"]), ("n100", "u51"))
        self.assertEqual(out["signal"]["picks"][0]["ticker"], "N007")
        self.assertEqual(out["compare"]["signal"]["picks"][0]["ticker"], "NVDA")
        self.assertTrue((sa.N100_PICKS / "2026-12-18.json").exists())
        self.assertTrue((sa.PICKS / "2026-12-18.json").exists())
        self.assertIsNone(out["issue"])
        self.assertEqual(cached["signal"]["picks"], out["signal"]["picks"])
        self.assertTrue(sa._cache_fresh(cached, sa.timing(kst("2026-12-19 07:00"))))

    def test_compare_issue_is_labelled(self):
        names = n100_names()
        bars = synth(sa.sessions_ending("2026-12-18"), names)     # 반도체 51 봉 없음
        with mock.patch.object(sa, "fetch_bars", fake_fetch(bars)), \
                mock.patch.object(sa, "n100_universe", self.fake_universe(names)):
            out = sa.build(kst("2026-12-19 07:00"))
        self.assertTrue(out["issue"].startswith("반도체 51 비교: 신호가 0종목뿐"))
        self.assertEqual(out["signal"]["lock"]["state"], "locked")

    def test_research_block_uses_recent_windows_only(self):
        r = sa.research(sa.N100)
        self.assertEqual(r["headline_pp"]["2026-07-01~2026-12-17"], 4.39)
        self.assertEqual(r["headline_pp"]["2026-11-02~2026-12-17"], 29.91)
        self.assertEqual(list(r["headline_pp"]), ["2026-07-01~2026-12-17", "2026-11-02~2026-12-17",
                                                  "2026-07-01~2026-09-30", "2026-10-01~2026-12-17"])
        self.assertTrue(r["monthly"] and all(m["month"] >= "2026-07" for m in r["monthly"]))
        m = r["monthly"][0]
        self.assertAlmostEqual(m["rep_cum"] - m["ew_cum"], m["excess_pp"], places=6)


class OpsTest(unittest.TestCase):
    def run_scheduled(self, semi, spawn=lambda: (True, None)):
        """실험 기록(experiments.spawn)은 별도 프로세스로 실제 폴더에 쓰므로 반드시 바꿔 끼운다."""
        logged = []
        with mock.patch.object(ops, "observe", return_value=(True, None)), \
                mock.patch.object(ops, "briefing_due", return_value=False), \
                mock.patch.object(ops, "_log", side_effect=logged.append), \
                mock.patch.object(sa, "scheduled", semi), mock.patch.object(experiments, "spawn", spawn), \
                mock.patch("builtins.print"):
            code = ops.run_scheduled([])
        return code, logged[0]

    def test_semi_failure_sets_exit_code_but_is_logged(self):
        code, entry = self.run_scheduled(lambda: (True, None))
        self.assertEqual((code, entry["semi_ok"], entry["semi_issue"]), (0, True, None))
        code, entry = self.run_scheduled(lambda: (False, "신호 부족"))
        self.assertEqual((code, entry["semi_issue"]), (1, "신호 부족"))

        def boom():
            raise RuntimeError("x")
        code, entry = self.run_scheduled(boom)
        self.assertEqual((code, entry["semi_ok"], entry["semi_issue"]), (1, False, "RuntimeError: x"))
        self.assertTrue(entry["exp_ok"])                          # 가속이 실패해도 실험 기록은 시도한다

    def test_experiment_failure_sets_exit_code_but_is_logged(self):
        ok = lambda: (True, None)      # noqa: E731
        code, entry = self.run_scheduled(ok, lambda: (False, "봉 부족"))
        self.assertEqual((code, entry["semi_ok"], entry["exp_ok"], entry["exp_issue"]), (1, True, False, "봉 부족"))

        def boom():
            raise RuntimeError("y")
        code, entry = self.run_scheduled(ok, boom)
        self.assertEqual((code, entry["exp_ok"], entry["exp_issue"], entry["briefing_exit"]), (1, False, "RuntimeError: y", None))


if __name__ == "__main__":
    unittest.main()
