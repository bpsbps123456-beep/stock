"""SOXS 지표 여섯 개의 종이 거래(desk/soxs_rules.py).

작은 가짜 봉 시험은 늘 돌고, 연구 거래(soxs_flow_20261225/results/trades.csv)와의 대조는 연구 분봉 캐시가 있는 PC에서만 돈다."""

import unittest
from collections import Counter

import numpy as np
import pandas as pd

from desk import config
from desk import soxs_rules as sr

A = config.ROOT / "data/derived/analysis"
FLOW = A / "soxs_flow_20261225"
M = sr.MIN
SOURCES = {     # 연구 engine.py의 TAPES와 같은 원자료. 뒤에 오는 것이 앞의 같은 시각 봉을 이긴다
    "SOXS": [A / "soxs_minute_run_20261211/cache/m1_SOXS.parquet", A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet",
             A / "astra_20261214/sip.csv"]
    + [A / f"astra_daily_20261214/{n}.csv" for n in ("before_open", "open_prices", "finish_prices", "carry_prices_12", "carry_prices_14",
                                                     "carry_prices_17", "carry_prices_20", "carry_prices_2330", "carry_prices_06")]
    + [A / "astra_vol_20261216/dec15_close.csv", FLOW / "tail.csv"],
    **{s: [A / f"soxs_minute_run_20261211/cache/m1_{s}.parquet", A / "astra_20261214/sip.csv", A / "soxs_slot_20261216/tail.csv",
           FLOW / "tail.csv"] for s in ("SOXL", "SOXX")},
}
NEEDED = {f for fs in SOURCES.values() for f in fs} | {FLOW / "results/trades.csv", FLOW / "results/closes.csv"}


def ns(text):
    return pd.Timestamp(text, tz=sr.ET).value


def research_tape(symbol, since="2026-04-01"):
    """연구 테이프. 12/6 밤 전의 SIP 04:00 봉은 시가를 앞 종가로 고치고 진입에 쓰지 않는다."""
    parts = []
    for f in SOURCES[symbol]:
        d = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f, float_precision="round_trip")
        if "symbol" in d:
            d = d[d.symbol == symbol]
        if "start" in d:
            d = d.drop(columns="t", errors="ignore").rename(columns=dict(open="o", high="h", low="l", close="c", volume="v"))
            d["t"] = pd.DatetimeIndex(pd.to_datetime(d.start, utc=True)).as_unit("ns").asi8
        d = d[d.t >= ns(since)]
        parts.append(d[list("tohlcv")].assign(sip=(d.feed == "sip") if "feed" in d else True))
    d = pd.concat(parts).drop_duplicates("t", keep="last").sort_values("t", ignore_index=True)
    w = pd.DatetimeIndex(d.t, tz="UTC").tz_convert(sr.ET)
    fix = np.asarray((w.hour == 4) & (w.minute == 0)) & d.sip.to_numpy(bool) & (d.t < ns("2026-12-06 20:00")).to_numpy()
    fix[0] = False
    near = fix & (d.t.diff() <= 30 * M).to_numpy()
    d["o"] = np.where(near, d.c.shift(), d.o)
    d["h"], d["l"] = np.where(fix, d[["o", "c"]].max(axis=1), d.h), np.where(fix, d[["o", "c"]].min(axis=1), d.l)
    return d.assign(ok=~fix).drop(columns="sip")


def key(q):
    return q["world"], q["rule"], q["case"], q["entry"]


def differences(mine, theirs):
    """진입으로 짝지어 시각·가격·사유가 다른 거래를 모두 적는다."""
    a, b = {key(q): q for q in mine}, {key(q): q for q in theirs}
    bad = [(k, "우리만" if k in a else "연구만") for k in sorted(a.keys() ^ b.keys())]
    for k in sorted(a.keys() & b.keys()):
        p, q = a[k], b[k]
        if any(p[f] != q[f] for f in ("plan", "exit", "why")) or any(abs(p[f] - q[f]) > 1e-6 for f in ("paid", "sold", "ret")):
            bad.append((k, p, q))
    return bad


def fake(prices, days, volume=100.):
    """거래일마다 04:00~20:00 1분봉. prices(날 번호, 분[0=04:00]) → 값. 봉은 앞 값에서 그 값으로 간다."""
    t, c = [], []
    for k, day in enumerate(days):
        t += [ns(f"{day} 04:00") + i * M for i in range(960)]
        c += [prices(k, i) for i in range(960)]
    o = [c[0]] + c[:-1]
    return pd.DataFrame(dict(t=t, o=o, h=np.maximum(o, c), l=np.minimum(o, c), c=c, v=volume))


class ClockTest(unittest.TestCase):
    def test_session_starts_at_2000_and_skips_closed_days(self):
        self.assertEqual(sr.session_of(ns("2026-12-10 19:59")), "2026-12-10")
        self.assertEqual(sr.session_of(ns("2026-12-10 20:00")), "2026-12-11")
        self.assertEqual(sr.session_of(ns("2026-12-11 21:00")), "2026-12-14")       # 금요일 밤 → 월요일
        self.assertEqual(sr.session_of(ns("2026-12-25 10:00")), "2026-12-28")       # 성탄절
        self.assertEqual(sr.session_start("2026-12-14"), ns("2026-12-13 20:00"))
        self.assertEqual(sr.session_of(sr.session_start("2026-11-02")), "2026-11-02")   # 서머타임이 끝난 다음 날

    def test_mark_uses_finished_bars_only(self):
        d = pd.DataFrame(dict(t=[0, M, 5 * M], c=[1., 2., 3.]))
        self.assertEqual(sr.mark(d, 2 * M - 1), 1.)
        self.assertEqual(sr.mark(d, np.array([2 * M, 5 * M, 6 * M])).tolist(), [2., 2., 3.])
        with self.assertRaises(ValueError):
            sr.mark(d, 0)


class FakeBarsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cal = config.market_calendar()
        cls.days = [str(d.date()) for d in cal.sessions_in_range("2026-08-03", "2026-10-02")]
        last = len(cls.days) - 1
        wave = lambda k, i: 1 + .002 * np.sin(i / 37 + k)               # noqa: E731

        def soxs(k, i):
            p = 50 * wave(k, i) * (1 + .003 * k)                        # 조금씩 올라 '오늘도 간다' 조건이 선다
            return p * 1.08 if k == last and i >= 330 + 60 else p       # 마지막 날 10:30에 +8% → 안죽었다

        def soxl(k, i):
            return 30 * wave(k, i) * (1.04 if k == last and i >= 200 else 1)    # 마지막 날 개장 전 +4% → 속지마
        cls.bars = {"SOXS": fake(soxs, cls.days), "SOXL": fake(soxl, cls.days),
                    "SOXX": fake(lambda k, i: 200 * wave(k, i), cls.days)}
        cls.start, cls.day = ns("2026-09-21"), cls.days[-1]
        cls.rows = sr.play(cls.bars, cls.start, ns(f"{cls.day} 20:00"))

    def of(self, rows, rule, world="S"):
        return [q for q in rows if (q["rule"], q["world"]) == (rule, world) and q["entry"] >= ns(self.day)]

    def test_scheduled_rules(self):
        gap, = self.of(self.rows, "gap")
        self.assertEqual([gap[k] for k in ("plan", "entry", "exit", "why")],
                         [ns(f"{self.day} {t}") for t in ("09:01", "09:02", "09:45")] + ["time"])
        day, = self.of(self.rows, "day")
        self.assertEqual([day[k] for k in ("plan", "entry", "exit", "why")],
                         [ns(f"{self.day} {t}") for t in ("09:30", "09:31", "16:00")] + ["close"])
        s = self.bars["SOXS"].set_index("t")
        self.assertAlmostEqual(day["paid"], s.o[day["entry"]])
        self.assertAlmostEqual(day["ret"], s.o[day["exit"]] / s.o[day["entry"]] - 1)

    def test_open_trade_is_marked_at_end(self):
        low, = self.of(self.rows, "low")
        self.assertEqual((low["plan"], low["entry"]), (ns(f"{self.day} 10:31"), ns(f"{self.day} 10:32")))
        self.assertEqual((low["exit"], low["why"]), (0, "open"))
        self.assertAlmostEqual(low["sold"], self.bars["SOXS"].c.iloc[-1])

    def test_close_sale_needs_the_1600_bar(self):
        at = lambda clock: self.of(sr.play(self.bars, self.start, ns(f"{self.day} {clock}")), "day")[0]     # noqa: E731
        self.assertEqual((at("16:00")["exit"], at("16:00")["why"]), (0, "open"))
        self.assertEqual(at("16:01")["exit"], ns(f"{self.day} 16:00"))

    def test_worlds_mirror(self):
        swapped = {"SOXS": self.bars["SOXL"], "SOXL": self.bars["SOXS"], "SOXX": self.bars["SOXX"]}
        rows = sr.play(swapped, self.start, ns(f"{self.day} 20:00"))
        pick = lambda xs, w: [{**q, "world": ""} for q in xs if q["world"] == w and q["rule"] in ("low", "gap", "day", "astra")]    # noqa: E731
        self.assertTrue(pick(self.rows, "S"))
        self.assertEqual(pick(self.rows, "S"), pick(rows, "L"))

    def test_bad_input_is_refused(self):
        with self.assertRaisesRegex(ValueError, "30일"):
            sr.play(self.bars, ns("2026-08-10"), ns(f"{self.day} 20:00"))
        twice = {**self.bars, "SOXX": pd.concat([self.bars["SOXX"]] * 2)}
        with self.assertRaisesRegex(ValueError, "겹칩니다"):
            sr.play(twice, self.start, ns(f"{self.day} 20:00"))


@unittest.skipUnless(all(f.exists() for f in NEEDED), "연구 분봉 캐시가 없습니다")
class ResearchTest(unittest.TestCase):
    """연구 엔진 거래와 한 건씩 대조한다."""

    @classmethod
    def setUpClass(cls):
        cls.end = ns("2026-12-24 17:00")
        cls.tape = {s: research_tape(s) for s in SOURCES}
        cls.short = {s: d[d.t >= ns("2026-09-01")].reset_index(drop=True) for s, d in cls.tape.items()}
        d = pd.read_csv(FLOW / "results/trades.csv", float_precision="round_trip")
        cls.book = d[d.case.isin(["lag1", "shown"])].to_dict("records")
        cls.full = sr.play(cls.short, ns("2026-11-02"), cls.end)

    def test_every_trade_since_july(self):
        closes = pd.read_csv(FLOW / "results/closes.csv", index_col=0).SOXX.to_dict()
        rows = sr.play(self.tape, ns("2026-07-01"), self.end, closes)
        # R1은 12/7 20:00 ET까지 연구가 5분봉 원본을 써서 12/8부터만 모두 같아야 한다
        bad = differences(rows, self.book)
        early = [x for x in bad if x[0][1] == "r1" and x[0][3] < ns("2026-12-07 20:00")]
        self.assertEqual([x for x in bad if x not in early], [])
        self.assertLessEqual(len(early), 12, early)
        self.assertGreater(Counter(q["rule"] for q in rows)["r1"], 150)

    def test_short_warmup_gives_the_same_december(self):
        dec = lambda xs: [q for q in xs if q["entry"] >= ns("2026-11-30 20:00")]    # noqa: E731
        self.assertGreater(len(dec(self.full)), 100)
        self.assertEqual(differences(dec(self.full), dec(self.book)), [])

    def test_cut_runs_never_change_finished_trades(self):
        for text in ("2026-11-27 13:00", "2026-12-09 16:00", "2026-12-16 20:00"):
            end = ns(text)
            cut = [q for q in sr.play(self.short, ns("2026-11-02"), end) if q["exit"]]
            self.assertTrue(cut)
            # 마감 시각 봉으로 파는 거래는 그 봉이 끝나야(1분 뒤) 확정된다
            want = [q for q in self.full if q["exit"] and q["exit"] + (q["why"] in ("close", "opposite")) * M <= end]
            self.assertEqual(cut, want, text)


if __name__ == "__main__":
    unittest.main()
