"""1분봉 저장소(desk/soxs_tape.py). 네트워크 없이 가짜 봉으로 본다."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from desk import soxs_tape as T
from desk.soxs_rules import ET, MIN, session_start

PRICE = {"SOXS": 5., "SOXL": 140., "SOXX": 500.}


def ns(text):
    return pd.Timestamp(text, tz=ET).value


def bars(symbol, start, end, drop=lambda t: False):
    """값이 시각에만 달린 봉. 휴장일과 20:00~21:00 ET에는 봉이 없다."""
    t = np.arange(start, end, MIN)
    w = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET) + pd.Timedelta(hours=4)
    t = t[w.normalize().tz_localize(None).isin(T.config.market_calendar().schedule.index) & (w.hour != 0)]
    t = np.array([x for x in t.tolist() if not drop(x)], np.int64)
    c = PRICE[symbol] * (1 + .01 * np.sin(t / MIN / 90))
    return pd.DataFrame(dict(t=t, o=c, h=c, l=c, c=c, v=1000.))


class TapeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.days = Path(tmp.name)
        self.base = {s: bars(s, ns("2026-12-22 20:00"), ns("2026-12-24 17:00")).assign(ok=True) for s in T.SYMBOLS}
        self.asked, self.scale, self.drop = [], {s: lambda t: 1. for s in T.SYMBOLS}, lambda t: False
        for name, value in dict(DAYS=self.days, base=lambda: {s: d.copy() for s, d in self.base.items()}, _get=self.get).items():
            p = patch.object(T, name, value)
            p.start()
            self.addCleanup(p.stop)

    def get(self, s, start, end):
        self.asked.append((s, start, end))
        d = bars(s, start, end + MIN, self.drop)
        k = np.array([self.scale[s](t) for t in d.t.tolist()])
        return d.assign(**{c: d[c] * k for c in "ohlc"}, v=d.v / k)

    def load(self, text):
        return T.load(pd.Timestamp(text, tz=ET))

    def files(self):
        return sorted(p.name for p in self.days.iterdir())

    def test_holiday_needs_nothing(self):
        got = self.load("2026-12-26 12:00")
        self.assertEqual((self.asked, got["issues"], got["through"]), ([], [], ns("2026-12-26 11:44")))

    def test_running_day_is_not_saved(self):
        got = self.load("2026-12-28 12:00")
        self.assertEqual((self.files(), got["issues"]), ([], []))
        t = got["bars"]["SOXS"].t
        self.assertEqual((int(t.iloc[-1]), got["through"]), (ns("2026-12-28 11:43"), ns("2026-12-28 11:44")))
        self.assertTrue(t.is_monotonic_increasing and t.is_unique)

    def test_finished_days_are_saved_once_and_reused(self):
        self.assertEqual(self.load("2026-12-28 20:15")["issues"], [])
        self.assertEqual(self.files(), [])
        a = self.load("2026-12-30 09:00")                   # 이틀치를 한꺼번에 채운다
        self.assertEqual(self.files(), ["2026-12-28.csv.gz", "2026-12-29.csv.gz"])
        saved, self.asked = {p.name: p.read_bytes() for p in self.days.iterdir()}, []
        b = self.load("2026-12-30 09:00")
        self.assertEqual({start for _, start, _ in self.asked}, {ns("2026-12-29 15:00")})     # 끝난 날은 다시 받지 않는다
        self.assertEqual({p.name: p.read_bytes() for p in self.days.iterdir()}, saved)
        for s in T.SYMBOLS:
            pd.testing.assert_frame_equal(a["bars"][s], b["bars"][s])

    def test_reverse_split_rescales_the_past(self):
        self.scale["SOXS"] = lambda t: 10.                  # 병합 뒤 받은 값은 앞 날짜도 10배다
        got = self.load("2026-12-29 09:00")
        self.assertEqual(got["issues"], [])
        d = got["bars"]["SOXS"]
        want = PRICE["SOXS"] * (1 + .01 * np.sin(d.t.to_numpy() / MIN / 90)) * 10
        np.testing.assert_allclose(d.c, want, rtol=1e-12)
        self.assertAlmostEqual(d.v.iloc[0], 100.)
        self.asked = []                                     # 저장된 뒤에는 새로 받지 않아도 같은 배율이 붙는다
        self.assertAlmostEqual(self.load("2026-12-28 20:16")["bars"]["SOXS"].c.iloc[0], d.c.iloc[0])
        self.assertEqual(self.asked, [])

    def test_reverse_split_day_has_no_night_bars(self):
        """실제 병합 시행일(SOXS 3/5·7/15)처럼 08:30 ET 전에는 봉이 없다. 그래도 멈추지 않는다."""
        self.scale["SOXS"] = lambda t: 10.
        real = self.get
        with patch.object(T, "_get", lambda s, a, z: (lambda d: d if s != "SOXS" else d[(d.t < ns("2026-12-27 20:00")) | (d.t >= ns("2026-12-28 08:30"))].reset_index(drop=True))(real(s, a, z))):
            for text in ("2026-12-28 04:00", "2026-12-28 12:00", "2026-12-29 09:00"):
                got = self.load(text)
                self.assertEqual((got["issues"], got["through"]), ([], pd.Timestamp(text, tz=ET).value - T.DELAY), text)
                self.assertAlmostEqual(got["bars"]["SOXS"].v.iloc[0], 100.)
        self.assertEqual(self.files(), ["2026-12-28.csv.gz"])

    def test_korean_noon_run_right_after_the_night_open(self):
        got = self.load("2026-12-28 22:00")                 # 한국 12:00. 20:00~21:00 ET에는 거래가 없다
        self.assertEqual((got["issues"], got["through"]), ([], ns("2026-12-28 21:44")))
        self.drop = lambda t: ns("2026-12-28 21:00") <= t < ns("2026-12-29 02:00")
        self.assertIn("하루 봉이", self.load("2026-12-29 03:00")["issues"][0])

    def test_another_process_saving_the_same_day(self):
        with patch.object(T, "_save", side_effect=PermissionError):
            got = self.load("2026-12-29 09:00")
        self.assertEqual((got["issues"], got["through"], self.files()), ([], ns("2026-12-29 08:44"), []))

    def test_wrong_prices_are_refused(self):
        cases = {"다릅니다": lambda t: 1.03, "끊깁니다": lambda t: 1. if t < ns("2026-12-28 00:00") else 10.,
                 "다시 받은": lambda t: 1. + .05 * (t // MIN % 3 == 0)}
        for text, f in cases.items():
            self.scale["SOXL"] = f
            got = self.load("2026-12-29 09:00")
            self.assertIn(text, got["issues"][0])
            self.assertEqual((got["through"], self.files()), (T.day_end("2026-12-24"), []))
            self.assertEqual(int(got["bars"]["SOXL"].t.iloc[-1]), ns("2026-12-24 16:59"))

    def test_missing_bars_stop_the_day(self):
        self.drop = lambda t: ns("2026-12-28 10:00") <= t < ns("2026-12-28 11:00")
        got = self.load("2026-12-29 21:00")
        self.assertIn("정규장 봉이 390개 중 330개", got["issues"][0])
        self.assertEqual((got["through"], self.files()), (T.day_end("2026-12-24"), []))

    def test_only_symbol_columns_survive(self):
        got = self.load("2026-12-29 09:00")["bars"]
        self.assertEqual({s: list(d.columns) for s, d in got.items()}, {s: T.COLUMNS for s in T.SYMBOLS})
        self.assertEqual(session_start("2026-12-28"), ns("2026-12-27 20:00"))


if __name__ == "__main__":
    unittest.main()
