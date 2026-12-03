"""뉴스 충격 종이 기록 (desk/shock.py, docs/desk_system.md §13.8)."""

import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

from desk import shock

NOW_REC = datetime(2026, 11, 17, 22, 20, tzinfo=timezone.utc)   # 11-18 07:20 KST, after the 11-17 close
NOW_SCORE = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc)


def event(**kw):
    ev = {"id": "T-001", "direction": "negative", "theme": "SEMIS", "event_type": "export_control_trade",
          "headline": "US widens AI chip export rule", "summary": "s", "first_public_utc": "2026-11-17T20:00:00Z",
          "time_precision": "exact", "et_date": "2026-11-17", "source_name": "Reuters",
          "source_url": "https://example.com/a", "severity": 4, "ex_ante_rationale": "r",
          "price_reaction_in_sources": False}
    ev.update(kw)
    return ev


def sess_days(start="2026-06-01", end="2026-11-30"):
    return shock.sessions(start, end).index


def daily_frame(closes: dict, default: float, opens: dict | None = None):
    idx = sess_days()
    c = pd.Series(default, index=idx, dtype=float)
    for d, v in closes.items():
        c[pd.Timestamp(d)] = v
    o = c.copy()
    for d, v in (opens or {}).items():
        o[pd.Timestamp(d)] = v
    return pd.DataFrame({"Open": o, "High": c, "Low": c, "Close": c})


def hourly_frame(day_close: dict, extra: dict | None = None):
    """Pre/regular/post 1h bars for 2026-11-16..11-24; regular bars close at the given daily close."""
    rows = {}
    for d in sess_days("2026-11-16", "2026-11-24"):
        px = day_close.get(d.strftime("%Y-%m-%d"), 100.0)
        for hh, mm in [(4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (9, 30), (10, 30), (11, 30), (12, 30),
                       (13, 30), (14, 30), (15, 30), (16, 0), (17, 0), (18, 0), (19, 0)]:
            t = pd.Timestamp(d.year, d.month, d.day, hh, mm, tz=shock.NY).tz_convert("UTC")
            rows[t] = px
    s = pd.Series(rows).sort_index()
    for t, v in (extra or {}).items():
        s[pd.Timestamp(t)] = v
    return pd.DataFrame({"Open": s, "High": s, "Low": s, "Close": s})


def daily_fn_factory(below=True, vix=15.0, spy_up=True, broken=False):
    def fn(tickers, start):
        if broken:
            return {}
        soxx = daily_frame({"2026-11-17": 90.0 if below else 110.0, "2026-11-18": 500.0}, 100.0,
                           opens={"2026-11-19": 85.0, "2026-11-20": 80.0, "2026-11-23": 95.0})
        spy = daily_frame({"2026-11-17": 110.0 if spy_up else 90.0}, 100.0)
        vx = daily_frame({"2026-11-17": vix}, 15.0)
        soxs = daily_frame({"2026-11-17": 10.0}, 10.0, opens={"2026-11-19": 12.0, "2026-11-20": 13.0, "2026-11-23": 9.0})
        return {k: v for k, v in {"SOXX": soxx, "SPY": spy, "^VIX": vx, "SOXS": soxs}.items() if k in tickers}
    return fn


def hourly_fn(tickers, start):
    out = {}
    if "SOXX" in tickers:
        # 11-17 regular closes at 90 (factor 1); the 18:00 ET post-market bar (KST 08:00) trades at 89
        out["SOXX"] = hourly_frame({"2026-11-17": 90.0}, {pd.Timestamp("2026-11-17 18:00", tz=shock.NY).tz_convert("UTC"): 89.0})
    if "SOXS" in tickers:
        out["SOXS"] = hourly_frame({"2026-11-17": 10.0}, {pd.Timestamp("2026-11-17 18:00", tz=shock.NY).tz_convert("UTC"): 10.0})
    return out


class Validation(unittest.TestCase):
    def test_rejects_bad_fields(self):
        for kw in ({"theme": "NOPE"}, {"severity": 2}, {"severity": True}, {"source_url": "http://x"},
                   {"direction": "up"}, {"time_precision": "day"}, {"et_date": "11/17/2026"},
                   {"theme": "OTHER"}, {"first_public_utc": "2026-11-17T20:00:00"}):
            with self.assertRaises(shock.ShockError, msg=str(kw)):
                shock.validate_event(event(**kw), locked=False)

    def test_other_needs_ticker(self):
        shock.validate_event(event(theme="OTHER", other_proxy="HIMS"), locked=False)
        self.assertEqual(shock.proxies(event(theme="OTHER", other_proxy=" hims ")), ["HIMS"])


class Record(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "shock.json"

    def tearDown(self):
        self.dir.cleanup()

    def add(self, *evs, daily=None, now=NOW_REC):
        return shock.record({"events": list(evs)}, path=self.path, now=now, daily_fn=daily or daily_fn_factory())

    def test_stamps_conditions_and_hash(self):
        ev = self.add(event(recorded_at="2020-01-01T00:00:00Z"))[0]
        self.assertEqual(ev["recorded_at"], "2026-11-17T22:20:00+00:00")       # caller's stamp ignored
        self.assertEqual(ev["entry_after_utc"], "2026-11-17T22:30:00+00:00")
        c = ev["conditions"]
        self.assertEqual(c["as_of_close"], "2026-11-17")                       # 11-18 (500) not used
        self.assertTrue(c["below50"] and c["vix_lt20"] and c["spy_ge50"] and c["cand_vix"] and c["cand_spy"])
        self.assertEqual(ev["sha256"], shock.digest(ev))
        shock.validate(json.loads(self.path.read_text(encoding="utf-8")))

    def test_not_candidate_when_market_stressed(self):
        c = self.add(event(), daily=daily_fn_factory(vix=25.0, spy_up=False))[0]["conditions"]
        self.assertTrue(c["below50"])
        self.assertFalse(c["cand_vix"] or c["cand_spy"])

    def test_date_only_waits_for_end_of_day(self):
        ev = self.add(event(time_precision="date_only", first_public_utc="2026-11-17T00:00:00Z"),
                      now=datetime(2026, 11, 17, 15, 0, tzinfo=timezone.utc))[0]
        self.assertEqual(ev["entry_after_utc"], "2026-11-18T05:09:00+00:00")   # 23:59 ET + 10 min

    def test_refuses_duplicates_and_future(self):
        self.add(event())
        with self.assertRaises(shock.ShockError):
            self.add(event())                                                   # same id
        with self.assertRaises(shock.ShockError):
            self.add(event(id="T-002"))                                         # same source url
        with self.assertRaises(shock.ShockError):
            self.add(event(id="T-003", source_url="https://example.com/b", first_public_utc="2026-11-18T05:00:00Z"))
        self.assertEqual(len(shock.read_ledger(self.path)["events"]), 1)

    def test_condition_failure_still_locks_news(self):
        ev = self.add(event(), daily=daily_fn_factory(broken=True))[0]
        self.assertIsNone(ev["conditions"])
        self.assertIn("일봉 없음", ev["conditions_error"])

    def test_tamper_detected(self):
        self.add(event())
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["events"][0]["severity"] = 5
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(shock.ShockError):
            shock.read_ledger(self.path)


class Scoring(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "shock.json"
        shock.record({"events": [event()]}, path=self.path, now=NOW_REC, daily_fn=daily_fn_factory())

    def tearDown(self):
        self.dir.cleanup()

    def test_entry_skips_kst_night_and_maps_post_market_to_next_session(self):
        sess = shock.sessions("2026-11-01", "2026-11-30")
        d = daily_fn_factory()(["SOXX"], "")["SOXX"]
        k_day, px, t = shock.entry_bar(hourly_fn(["SOXX"], "")["SOXX"], d, datetime(2026, 11, 17, 22, 30, tzinfo=timezone.utc), sess)
        self.assertEqual(t, pd.Timestamp("2026-11-17 23:00", tz="UTC"))       # 17:00 ET bar is KST 07:00 -> skipped
        self.assertEqual(k_day, pd.Timestamp("2026-11-18"))
        self.assertAlmostEqual(px, 89.0)

    def test_dividend_factor(self):
        sess = shock.sessions("2026-11-01", "2026-11-30")
        d = daily_fn_factory()(["SOXX"], "")["SOXX"].copy()
        d.loc[pd.Timestamp("2026-11-17"), "Close"] = 45.0                      # adjusted = half the hourly level
        _, px, _ = shock.entry_bar(hourly_fn(["SOXX"], "")["SOXX"], d, datetime(2026, 11, 17, 22, 30, tzinfo=timezone.utc), sess)
        self.assertAlmostEqual(px, 44.5)

    def test_scores_short_and_inverse(self):
        data = shock.read_ledger(self.path)
        sc = shock.score_all(data, NOW_SCORE, hourly_fn=hourly_fn, daily_fn=daily_fn_factory())["T-001"]
        self.assertEqual(sc["entry_day"], "2026-11-18")
        self.assertAlmostEqual(sc["fav"]["1"], -(85 / 89 - 1) - shock.COST)   # exit 11-19 open
        self.assertAlmostEqual(sc["fav"]["3"], -(95 / 89 - 1) - shock.COST)   # 11-23 (weekend skipped)
        self.assertAlmostEqual(sc["inverse"]["1"], 12 / 10 - 1 - shock.COST)
        early = shock.score_all(data, datetime(2026, 11, 19, 15, 0, tzinfo=timezone.utc),
                                hourly_fn=hourly_fn, daily_fn=daily_fn_factory())["T-001"]
        self.assertIn("1", early["fav"])
        self.assertNotIn("2", early["fav"])                                     # 11-20 open not reached yet

    def test_report_and_board(self):
        text = shock.report(self.path, days=30, now=NOW_SCORE, hourly_fn=hourly_fn, daily_fn=daily_fn_factory())
        self.assertIn("후보(50일선 아래 & VIX<20)", text)
        self.assertIn("SOXS", text)
        data = shock.read_ledger(self.path)
        board = shock.scoreboard(data, {"T-001": {"fav": {"3": 0.05}, "inverse": {}}})
        self.assertEqual(board["negative|후보(50일선 아래 & VIX<20)"]["fav_3"]["n"], 1)
        self.assertEqual(board["negative|후보 아님"]["events"], 0)

    def test_cli_add_and_validate_use_patched_ledger(self):
        src = Path(self.dir.name) / "in.json"
        src.write_text(json.dumps({"events": [event(id="T-009", source_url="https://example.com/z")]}), encoding="utf-8")
        target = Path(self.dir.name) / "cli.json"
        with mock.patch.object(shock, "LEDGER", target), mock.patch.object(shock, "_yf_daily", daily_fn_factory()),                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(shock.main(["add", str(src)]), 0)
            self.assertEqual(shock.main(["validate"]), 0)
            self.assertEqual(shock.main(["add", str(src)]), 1)                 # duplicate refused
        self.assertEqual([e["id"] for e in shock.read_ledger(target)["events"]], ["T-009"])

if __name__ == "__main__":
    unittest.main()
