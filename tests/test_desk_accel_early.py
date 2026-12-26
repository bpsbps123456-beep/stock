"""급등 종목 먼저 팔기 종이 기록(desk/accel_early.py). 네트워크 없이 받기 함수를 바꿔 끼운다.
연구 일치 시험은 로컬 캐시(Git 제외)가 있을 때만 돈다."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from desk import accel_early as ae
from desk import config
from desk import semi_accel as sa

NY = "America/New_York"
F = config.ROOT / "data" / "derived" / "analysis" / "semi_rs_20261218"
CACHE = [F / "cache" / "combo" / "panel.parquet", F / "cache" / "adapt" / "bars1d.parquet",
         F / "cache" / "exit" / "bars1m_open.parquet", F / "combo" / "results" / "add_daily.csv"]


def et(text):
    return pd.Timestamp(text, tz=NY)


def bar(when, o, c):
    return {"t": et(when).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), "o": o, "c": c}


def official(decision="2026-12-24", entry="2026-12-28", exit_="2026-12-29", rets=(0.02, -0.01, 0.03)):
    picks = [{"ticker": T, "entry": 100.0, "exit": 100 * (1 + r), "ret": r, "exit_type": "open"}
             for T, r in zip("ABC", rets)]
    return {"decision_date": decision, "entry_date": entry, "exit_date": exit_, "picks": picks, "ret": round(float(np.mean(rets)), 8)}


def minutes(day="2026-12-28", at54=104.0, at59=106.0):
    return {T: [bar(f"{day} 09:30", 100, 101), bar(f"{day} 09:54", 103, at54), bar(f"{day} 09:55", 104, 105),
                bar(f"{day} 09:59", 105, at59)] for T in "ABC"}


class RuleTest(unittest.TestCase):
    def test_half_blocks_inconsistent_lock_instead_of_dropping_day(self):
        row = ae.score(official(), dict.fromkeys("ABC", 0), minutes())
        d = row["decision_date"]
        rec = dict(official(), ranking=[{"ticker": t} for t in "BAC"])
        for records in ({}, {d: rec}, {d: dict(official(), exit_date="2027-01-04")}):
            issues = []
            self.assertIsNone(ae.half_view({d: row}, records, issues))
            self.assertIn(d, issues[0])

    def test_half_uses_locked_order_and_includes_extreme_winners_and_losses(self):
        row = ae.score(official(rets=(1.2, -.4, .1)), dict.fromkeys("ABC", 0), minutes())
        row["picks"].reverse()
        trade = ae.half_trade(row, list("ABC"))
        self.assertAlmostEqual(trade["ret"], .525)
        self.assertEqual([p["contribution_pp"] for p in trade["picks"]], [60., -10., 2.5])
        self.assertAlmostEqual(trade["gap_pp"], 22.5)
        with self.assertRaises(ValueError):
            ae.half_trade(row, list("AAC"))

    def test_half_contributions_compound_and_ignore_reconstruction(self):
        row = ae.score(official(), {"A": .065, "B": .05, "C": .0}, minutes())
        first = ae.half_trade(row, list("ABC"))
        self.assertAlmostEqual(first["ret"], .5 * .03 + .25 * .0025 + .25 * .03)
        second = dict(first, entry_date="2026-12-29")
        s = ae.half_summary([second, dict(first, reconstructed=True), first])
        self.assertEqual(s["n"], 2)
        self.assertAlmostEqual(s["cum"], (1 + first["ret"]) ** 2 - 1)
        self.assertAlmostEqual(sum(p["contribution_pp"] for p in s["contributions"]), 100 * s["cum"])
        self.assertAlmostEqual(s["gap_pp"], 100 * (s["cum"] - s["cum_equal"]))

    def test_half_missing_entry_redistributes_only_entered_weights(self):
        off = official()
        off["picks"][1].update(entry=None, exit=None, ret=None)
        off["ret"] = .025
        trade = ae.half_trade(ae.score(off, {"A": .0, "C": .0}, minutes()), list("ABC"))
        self.assertAlmostEqual(trade["ret"], (.02 * 2 + .03) / 3)
        self.assertEqual([p["weight"] for p in trade["picks"]], [2/3, 0., 1/3])

    def test_early_cut_follows_new_york_clock_and_korean_deadline(self):
        for day, kst in (("2026-10-30", "23:00"), ("2026-11-02", "23:55"), ("2026-12-28", "23:55"),
                         ("2027-03-12", "23:55"), ("2027-03-15", "23:00")):
            self.assertEqual(ae.early_cut(day).tz_convert("Asia/Seoul").strftime("%Y-%m-%d %H:%M"), f"{day} {kst}")

    def test_share_counts_thresholds(self):
        self.assertEqual([ae.early_share(x) for x in (-0.2, 0.049, 0.05, 0.065, 0.07, 0.3)], [0, 0, .25, .5, .75, 1])

    def test_score_uses_last_finished_minute_and_official_prices(self):
        row = ae.score(official(), {"A": 0.10, "B": 0.065, "C": 0.0}, minutes())
        self.assertEqual([p["early"] for p in row["picks"]], [104.0] * 3)      # 09:54 봉까지
        self.assertEqual([p["early_share"] for p in row["picks"]], [1, .5, 0])
        want = np.mean([0.04, 0.5 * 0.04 + 0.5 * -0.01, 0.03])
        self.assertAlmostEqual(row["ret"], want, places=7)
        self.assertAlmostEqual(row["diff_pp"], (want - np.mean([0.02, -0.01, 0.03])) * 100, places=5)
        self.assertFalse(row["reconstructed"])
        summer = ae.score(official("2026-10-28", "2026-10-29", "2026-10-30"), dict.fromkeys("ABC", 1.0), minutes("2026-10-29"))
        self.assertAlmostEqual(summer["ret"], 0.06)                            # 여름은 09:59 봉
        self.assertTrue(summer["reconstructed"])

    def test_no_surge_is_exactly_the_official_return(self):
        row = ae.score(official(), dict.fromkeys("ABC", 0.01), minutes())
        self.assertEqual((row["ret"], row["diff_pp"]), (row["base"], 0.0))

    def test_missing_entry_late_open_split_and_missing_data(self):
        off = official()
        off["picks"][0].update(entry=None, exit=None, ret=None)
        off["ret"] = 0.01                                                      # 공식도 진입한 두 종목 평균
        m = minutes()
        m["B"] = [bar("2026-12-28 09:57", 100, 90)]                            # 09:55까지 체결 없음 → 다음 날 시가
        m["C"] = [{**b, "o": b["o"] / 2, "c": b["c"] / 2} for b in m["C"]]     # 뒤에 2:1 분할
        row = ae.score(off, dict.fromkeys("ABC", 0.2), m)
        self.assertEqual([p["early"] for p in row["picks"]], [None, None, 104.0])
        self.assertAlmostEqual(row["ret"], (-0.01 + 0.04) / 2)
        same = ae.score(off, {"B": 0.2, "C": 0.2}, m)                          # 사지 못한 종목은 전날 수익이 없어도 된다
        self.assertEqual((same["ret"], same["picks"][0]["early_share"]), (row["ret"], None))
        with self.assertRaises(sa.SemiAccelError):
            ae.score(official(), {"A": 0.1, "B": 0.1}, minutes())
        with self.assertRaises(sa.SemiAccelError):
            ae.score(official(), dict.fromkeys("ABC", 0.1), {})

    def test_judge(self):
        flat = [0.0]
        self.assertEqual(ae.judge([-1.0] * 39), (ae.BUILDING, None))
        self.assertEqual(ae.judge([-1.0] * 40), (ae.STOP, 40))
        self.assertEqual(ae.judge([-15 / 40] * 40 + [5.0] * 60), (ae.STOP, 40))   # 난 결론은 바뀌지 않는다
        self.assertEqual(ae.judge([45 / 80] * 79), (ae.BUILDING, None))
        self.assertEqual(ae.judge([45 / 80] * 80), (ae.ADOPT, 80))
        self.assertEqual(ae.judge([0.35] * 119), (ae.BUILDING, None))              # 80일 +28, 100일 +35는 아직
        self.assertEqual(ae.judge([0.35] * 120), (ae.ADOPT, 120))
        self.assertEqual(ae.judge([20.0] * 3 + flat * 77), (ae.BUILDING, None))    # 좋은 3일을 빼면 0
        self.assertEqual(ae.judge(flat * 159), (ae.BUILDING, None))
        self.assertEqual(ae.judge(flat * 160), (ae.REJECT, 160))

    def test_summary_counts_live_rows_only(self):
        rows = [{"entry_date": "2026-12-21", "reconstructed": True, "ret": .5, "base": 0.0, "diff_pp": 50.0},
                {"entry_date": "2026-12-28", "reconstructed": False, "ret": .02, "base": .01, "diff_pp": 1.0}]
        s = ae.summarize(rows)
        self.assertEqual((s["n"], s["sum_diff_pp"], s["cum"], s["cum_base"], s["verdict"]), (1, 1.0, .02, .01, ae.BUILDING))
        self.assertEqual(ae.summarize([])["n"], 0)
        live = [dict(rows[1], diff_pp=-0.375) for _ in range(40)]
        late = dict(rows[1], entry_date="2026-12-27", diff_pp=5.0)                # 늦게 채워진 앞 날짜가 난 결론을 뒤집지 않는다
        self.assertEqual([ae.summarize(x)["verdict"] for x in (live, live + [late])], [ae.STOP, ae.STOP])


class RecordTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.calls = []
        for target, name, value in ((ae, "LEDGER", self.dir / "early" / "ledger.jsonl"), (sa, "N100_PICKS", self.dir / "picks"),
                                    (sa, "N100_LEDGER", self.dir / "official.jsonl"), (sa, "_headers", dict),
                                    (sa, "_fetch_window", self.fetch)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        ae._DAY_RET.clear()
        self.addCleanup(ae._DAY_RET.clear)
        (self.dir / "picks").mkdir()
        self.record("2026-12-24", "2026-12-28", "2026-12-29")

    def record(self, decision, entry, exit_):
        rec = {"decision_date": decision, "entry_date": entry, "exit_date": exit_, "entry_open_kst": f"{entry}T23:30:00+09:00",
               "exit_open_kst": f"{exit_}T23:30:00+09:00", "picks": [{"ticker": T} for T in "ABC"]}
        (self.dir / "picks" / f"{decision}.json").write_text(json.dumps(rec), encoding="utf-8")

    def fetch(self, symbols, start, end, headers, timeframe="5Min", adjustment="split"):
        self.calls.append((timeframe, adjustment, pd.Timestamp(end)))
        if timeframe == "1Min":
            return minutes()
        last = 110 if pd.Timestamp(end) >= et("2026-12-24 13:00") else 100
        return {T: [bar("2026-12-23 00:00", 1, 100), bar("2026-12-24 00:00", 1, last)] for T in symbols}

    def test_waits_for_time_and_official_line_then_appends_once(self):
        late, early = et("2026-12-29 10:21"), et("2026-12-29 10:19")
        self.assertEqual(ae.update(late), {"added": 0, "drift": 0, "issues": []})   # 공식 줄 없음
        self.assertEqual(ae.payload(late)["pending"][0]["status"], "scoring")
        (self.dir / "official.jsonl").write_text(json.dumps(official()) + "\n", encoding="utf-8")
        self.assertEqual(ae.update(early)["added"], 0)
        self.assertEqual(ae.update(late)["added"], 1)
        before = ae.LEDGER.read_bytes()
        self.assertEqual(ae.update(late), {"added": 0, "drift": 0, "issues": []})
        self.assertEqual(ae.LEDGER.read_bytes(), before)
        p = ae.payload(late)
        self.assertEqual((p["pending"], p["summary"]["n"], len(p["trades"])), ([], 1, 1))
        self.assertAlmostEqual(p["trades"][0]["ret"], 0.04)
        self.assertEqual(p["half_t1"]["summary"]["n"], 1)
        self.assertAlmostEqual(p["half_t1"]["summary"]["cum"], .04)
        self.assertEqual(ae.LEDGER.read_bytes(), before)
        json.dumps(p, allow_nan=False)

    def test_pending_shows_day_return_only_after_the_close_and_before_entry(self):
        p = ae.payload(et("2026-12-24 13:15"))["pending"][0]
        self.assertEqual((p["picks"][0]["day_ret"], p["picks"][0]["sell_early"], self.calls), (None, None, []))
        p = ae.payload(et("2026-12-24 13:16"))["pending"][0]
        self.assertAlmostEqual(p["picks"][0]["day_ret"], 0.10)
        self.assertEqual((p["picks"][0]["early_share"], p["picks"][0]["sell_early"], p["status"]), (1.0, True, "waiting"))
        self.assertEqual(p["early_kst"], "2026-12-28T23:55:00+09:00")
        self.assertFalse(p["reconstructed"])
        ae.payload(et("2026-12-28 09:31"))
        self.assertEqual(len(self.calls), 1)                                        # 확정 값은 다시 받지 않는다

    def test_download_failure_becomes_an_issue(self):
        (self.dir / "official.jsonl").write_text(json.dumps(official()) + "\n", encoding="utf-8")
        with mock.patch.object(sa, "_fetch_window", side_effect=sa.SemiAccelError("끊김")):
            out = ae.update(et("2026-12-29 11:00"))
            self.assertEqual((out["added"], len(out["issues"])), (0, 1))
            self.assertEqual(len(ae.payload(et("2026-12-29 11:00"))["issues"]), 1)
        self.assertFalse(ae.LEDGER.exists())


@unittest.skipUnless(all(p.exists() for p in CACHE), "연구 캐시 없음")
class ResearchParityTest(unittest.TestCase):
    """11월 이후 37진입일: 10:00으로 재면 연구 T1과 같고, 겨울 09:55면 연구가 적은 +66.2%다."""

    @classmethod
    def setUpClass(cls):
        p = pd.read_parquet(CACHE[0], columns=["t", "e", "ticker", "rank", "r_next"])
        p = p[(p["rank"] <= 3) & (p.e >= "2026-11-02") & (p.e <= "2026-12-23")].sort_values(["e", "rank"])
        names = sorted(p.ticker.unique())
        d = pd.read_parquet(CACHE[1], columns=["symbol", "t", "c"], filters=[("symbol", "in", names)])
        d["d"] = d.t.dt.strftime("%Y-%m-%d")
        daily = {T: [{"t": f"{a}T05:00:00Z", "c": c} for a, c in zip(g.d, g.c)] for T, g in d.groupby("symbol")}
        m = pd.read_parquet(CACHE[2], columns=["symbol", "t", "o", "c", "v"], filters=[("symbol", "in", names)])
        m = m[(m.v > 0) & (m.t >= et("2026-11-02"))]
        m["d"] = m.t.dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
        minute = {k: [{"t": t, "o": o, "c": c} for t, o, c in zip(g.t, g.o, g.c)] for k, g in m.groupby(["d", "symbol"])}
        cls.rows = {"10:00": {}, "09:55": {}}
        with mock.patch.object(sa, "_headers", dict), \
                mock.patch.object(sa, "_fetch_window", lambda s, *a, **k: {T: daily[T] for T in s}):
            for e, g in p.groupby("e"):
                bars = {T: minute[(e, T)] for T in g.ticker}
                picks = [{"ticker": T, "entry": min(bars[T], key=lambda b: b["t"])["o"], "exit": None, "ret": r}
                         for T, r in zip(g.ticker, g.r_next)]
                off = {"decision_date": g.t.iloc[0], "entry_date": e, "exit_date": "", "picks": picks, "ret": float(g.r_next.mean())}
                x = ae.day_returns(g.t.iloc[0], list(g.ticker), et("2026-12-25 12:00"))
                cls.rows["10:00"][e] = ae.score(off, x, bars, et(f"{e} 10:00"))
                cls.rows["09:55"][e] = ae.score(off, x, bars)
        cls.ref = pd.read_csv(CACHE[3], index_col=0).loc["2026-11-02":"2026-12-23"]

    def test_same_as_research(self):
        rows = self.rows["10:00"]
        self.assertEqual(list(rows), list(self.ref.index))
        self.assertLess(max(abs(r["base"] - v) for r, v in zip(rows.values(), self.ref["탭 규칙"])), 1.1e-6)
        self.assertLess(max(abs(r["ret"] - v) for r, v in zip(rows.values(), self.ref["T1"])), 1.1e-6)
        cum = {k: (np.prod([1 + r["ret"] for r in v.values()]) - 1) * 100 for k, v in self.rows.items()}
        self.assertAlmostEqual(cum["10:00"], 64.8, delta=0.051)
        self.assertAlmostEqual(cum["09:55"], 66.2, delta=0.051)

    def test_half_matches_all_37_research_dates(self):
        ref = pd.read_csv(F / "nasdaq13" / "comparison.csv", index_col=0).loc["2026-11-02":, "Half_T1"]
        rows = self.rows["09:55"]
        self.assertEqual(list(rows), list(ref.index))
        for d, row in rows.items():
            trade = ae.half_trade(row, [p["ticker"] for p in row["picks"]])
            self.assertAlmostEqual(trade["ret"], ref[d], delta=1.1e-6, msg=d)


if __name__ == "__main__":
    unittest.main()
