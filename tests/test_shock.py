"""뉴스 충격 종이 기록 (desk/shock.py, docs/desk_system.md §13.8)."""

import contextlib
import io
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

from desk import shock

NOW_REC = datetime(2026, 11, 17, 22, 20, tzinfo=timezone.utc)   # 11-18 07:20 KST, after the 11-17 close
NOW_SCORE = datetime(2026, 11, 24, 23, 0, tzinfo=timezone.utc)
ET = shock.NY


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


def et(ts: str) -> pd.Timestamp:
    return pd.Timestamp(ts, tz=ET).tz_convert("UTC")


def hourly_frame(day_close: dict, extra: dict | None = None, drop: tuple = ()):
    """Pre/regular/post 1h bars for 2026-11-16..11-24; regular bars close at the given daily close."""
    rows = {}
    for d in sess_days("2026-11-16", "2026-11-24"):
        px = day_close.get(d.strftime("%Y-%m-%d"), 100.0)
        for hh, mm in [(4, 0), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0), (9, 30), (10, 30), (11, 30), (12, 30),
                       (13, 30), (14, 30), (15, 30), (16, 0), (17, 0), (18, 0), (19, 0)]:
            rows[pd.Timestamp(d.year, d.month, d.day, hh, mm, tz=ET).tz_convert("UTC")] = px
    s = pd.Series(rows).sort_index()
    for t, v in (extra or {}).items():
        s[pd.Timestamp(t)] = v
    s = s.drop([pd.Timestamp(t) for t in drop], errors="ignore")
    return pd.DataFrame({"Open": s, "High": s, "Low": s, "Close": s})


def daily_fn_factory(below=True, vix=15.0, spy_up=True, broken=False):
    def fn(tickers, start):
        if broken:
            return {}
        frames = {
            "SOXX": daily_frame({"2026-11-17": 90.0 if below else 110.0, "2026-11-18": 500.0}, 100.0,
                                opens={"2026-11-19": 85.0, "2026-11-20": 80.0, "2026-11-23": 95.0}),
            "SPY": daily_frame({"2026-11-17": 110.0 if spy_up else 90.0}, 100.0),
            "^VIX": daily_frame({"2026-11-17": vix}, 15.0),
            "SOXS": daily_frame({"2026-11-17": 10.0}, 10.0, opens={"2026-11-19": 12.0, "2026-11-20": 13.0, "2026-11-23": 9.0}),
            "CRWV": daily_frame({}, 100.0, opens={"2026-11-19": 90.0}),
            "ORCL": daily_frame({}, 100.0, opens={"2026-11-19": 90.0}),
            "NBIS": daily_frame({}, 100.0, opens={"2026-11-19": 90.0}),
        }
        return {k: v for k, v in frames.items() if k in tickers}
    return fn


POST_1817 = et("2026-11-17 18:00")


def hourly_fn(tickers, start):
    out = {}
    if "SOXX" in tickers:   # 11-17 regular closes at 90 (factor 1); the 18:00 ET post bar (KST 08:00) trades at 89
        out["SOXX"] = hourly_frame({"2026-11-17": 90.0}, {POST_1817: 89.0})
    if "SOXS" in tickers:
        out["SOXS"] = hourly_frame({"2026-11-17": 10.0}, {POST_1817: 10.0})
    return out


class Validation(unittest.TestCase):
    def test_rejects_bad_fields(self):
        for kw in ({"theme": "NOPE"}, {"severity": 2}, {"severity": True}, {"source_url": "http://x"},
                   {"direction": "up"}, {"time_precision": "day"}, {"et_date": "2026-13-45"},
                   {"et_date": "2026-11-18"}, {"theme": "OTHER"}, {"theme": "OTHER", "other_proxy": None},
                   {"first_public_utc": "2026-11-17T20:00:00"}, {"fav": {"1": 0.1}}):
            with self.assertRaises(shock.ShockError, msg=str(kw)):
                shock.validate_event(event(**kw), locked=False)

    def test_accepts_lowercase_z_and_other_ticker(self):
        shock.validate_event(event(first_public_utc="2026-11-17T20:00:00z"), locked=False)
        shock.validate_event(event(theme="OTHER", other_proxy="HIMS"), locked=False)
        self.assertEqual(shock.proxies(event(theme="OTHER", other_proxy=" hims ")), ["HIMS"])
        self.assertEqual(shock.norm_url("HTTPS://Ex.com/a/?utm=1#x"), "https://ex.com/a")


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
        self.assertEqual(ev["conditions_pub"]["as_of_close"], "2026-11-16")    # pub 15:00 ET, before 11-17 close
        self.assertFalse(ev["conditions_pub"]["below50"])
        self.assertEqual(ev["sha256"], shock.digest(ev))
        shock.validate(json.loads(self.path.read_text(encoding="utf-8")))

    def test_not_candidate_when_market_stressed(self):
        c = self.add(event(), daily=daily_fn_factory(vix=25.0, spy_up=False))[0]["conditions"]
        self.assertTrue(c["below50"])
        self.assertFalse(c["cand_vix"] or c["cand_spy"])

    def test_date_only_waits_for_end_of_day(self):
        ev = self.add(event(time_precision="date_only", first_public_utc="2026-11-17T12:00:00Z"),
                      now=datetime(2026, 11, 17, 15, 0, tzinfo=timezone.utc))[0]
        self.assertEqual(ev["entry_after_utc"], "2026-11-18T05:09:00+00:00")   # 23:59 ET + 10 min

    def test_refuses_duplicates_and_future(self):
        self.add(event())
        for bad in (event(),                                                     # same id
                    event(id="T-002", source_url="https://EXAMPLE.com/a/?utm_source=x"),   # same source
                    event(id="T-003", source_url="https://example.com/b", first_public_utc="2026-11-18T05:00:00Z", et_date="2026-11-18"),
                    event(id="T-004", source_url="https://example.com/c", time_precision="date_only", et_date="2026-11-18")):
            with self.assertRaises(shock.ShockError, msg=bad["id"]):
                self.add(bad)
        self.assertEqual(len(shock.read_ledger(self.path)["events"]), 1)

    def test_condition_failure_then_fill_as_of_recording(self):
        ev = self.add(event(), daily=daily_fn_factory(broken=True))[0]
        self.assertIsNone(ev["conditions"])
        self.assertIn("일봉 없음", ev["conditions_error"])
        got = shock.fill(self.path, now=NOW_SCORE, daily_fn=daily_fn_factory())
        self.assertEqual({f["kind"] for f in got}, {"conditions", "conditions_pub"})
        data = shock.read_ledger(self.path)
        self.assertEqual(shock.effective(data, data["events"][0])["as_of_close"], "2026-11-17")  # not 11-18+
        self.assertEqual(shock.fill(self.path, now=NOW_SCORE, daily_fn=daily_fn_factory()), [])
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        raw["fills"][0]["value"]["vix"] = 99
        self.path.write_text(json.dumps(raw), encoding="utf-8")
        with self.assertRaises(shock.ShockError):
            shock.read_ledger(self.path)

    def test_tamper_detected(self):
        self.add(event())
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["events"][0]["severity"] = 5
        self.path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(shock.ShockError):
            shock.read_ledger(self.path)

    def test_lock_fresh_refuses_stale_breaks(self):
        lock = self.path.with_suffix(".lock")
        lock.write_text("1 0")
        with self.assertRaises(shock.ShockError):
            self.add(event())
        old = time.time() - shock.LOCK_STALE_SEC - 60
        os.utime(lock, (old, old))
        self.add(event())
        self.assertFalse(lock.exists())


class Scoring(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "shock.json"
        self.scores = Path(self.dir.name) / "scores.json"
        shock.record({"events": [event()]}, path=self.path, now=NOW_REC, daily_fn=daily_fn_factory())
        self.sess = shock.sessions("2026-11-01", "2026-11-30")

    def tearDown(self):
        self.dir.cleanup()

    def test_entry_skips_kst_night_and_maps_post_market_to_next_session(self):
        d = daily_fn_factory()(["SOXX"], "")["SOXX"]
        k_day, px, t = shock.entry_bar(hourly_fn(["SOXX"], "")["SOXX"], d, datetime(2026, 11, 17, 22, 30, tzinfo=timezone.utc), self.sess)
        self.assertEqual(t, POST_1817)                                          # 17:00 ET bar is KST 07:00 -> skipped
        self.assertEqual(k_day, pd.Timestamp("2026-11-18"))
        self.assertAlmostEqual(px, 89.0)

    def test_dividend_factor(self):
        d = daily_fn_factory()(["SOXX"], "")["SOXX"].copy()
        d.loc[pd.Timestamp("2026-11-17"), "Close"] = 45.0                      # adjusted = half the hourly level
        _, px, _ = shock.entry_bar(hourly_fn(["SOXX"], "")["SOXX"], d, datetime(2026, 11, 17, 22, 30, tzinfo=timezone.utc), self.sess)
        self.assertAlmostEqual(px, 44.5)

    def test_bad_print_rule_keeps_real_gap(self):
        d = daily_fn_factory()(["SOXS"], "")["SOXS"].copy()
        d.loc[pd.Timestamp("2026-11-18"), "Close"] = 100.0                     # same level as the hourly bars
        bar = et("2026-11-18 09:00")
        real = hourly_frame({"2026-11-17": 10.0})
        real.loc[et("2026-11-18 08:00"), "Close"] = 69.2
        real.loc[bar] = [69.2, 69.2, 46.0, 46.4]                               # opens at the previous close, then gaps
        _, px, _ = shock.entry_bar(real, d, bar.to_pydatetime(), self.sess)
        self.assertAlmostEqual(px, 69.2)
        bad = real.copy()
        bad.loc[bar] = [20.0, 70.0, 20.0, 69.0]                                # far from both neighbours
        _, px, _ = shock.entry_bar(bad, d, bar.to_pydatetime(), self.sess)
        self.assertAlmostEqual(px, 69.0)

    def test_basket_leg_aligned_to_one_trading_day(self):
        h = {s: hourly_frame({}) for s in ("CRWV", "ORCL", "NBIS")}
        h["NBIS"] = hourly_frame({}, drop=(POST_1817, et("2026-11-17 19:00")))  # thin name: no post bars
        d = daily_fn_factory()(["CRWV", "ORCL", "NBIS"], "")
        k_day, ents = shock._leg(["CRWV", "ORCL", "NBIS"], h, d, datetime(2026, 11, 17, 22, 30, tzinfo=timezone.utc), self.sess)
        self.assertEqual(k_day, pd.Timestamp("2026-11-18"))
        self.assertTrue(all(e[0] == k_day for e in ents.values()))
        after = et("2026-11-18 06:10").to_pydatetime()                           # premarket 'after' is respected
        _, ents2 = shock._leg(["CRWV"], h, d, after, self.sess, k_target=pd.Timestamp("2026-11-18"))
        self.assertGreaterEqual(ents2["CRWV"][2], pd.Timestamp(after))

    def test_scores_freeze_and_reuse(self):
        data = shock.read_ledger(self.path)
        sc, warn = shock.score_all(data, NOW_SCORE, self.scores, hourly_fn=hourly_fn, daily_fn=daily_fn_factory())
        s = sc["T-001"]
        self.assertIsNone(warn)
        self.assertEqual(s["entry_day"], "2026-11-18")
        self.assertAlmostEqual(s["fav"]["1"], -(85 / 89 - 1) - shock.COST)    # exit 11-19 open
        self.assertAlmostEqual(s["fav"]["3"], -(95 / 89 - 1) - shock.COST)    # 11-23 (weekend skipped)
        self.assertAlmostEqual(s["inverse"]["1"], 12 / 10 - 1 - shock.COST)
        self.assertIn("T-001", shock.read_scores(self.scores)["scores"])       # frozen once all holds done
        boom = mock.Mock(side_effect=RuntimeError("blocked"))
        again, warn = shock.score_all(data, NOW_SCORE, self.scores, hourly_fn=boom, daily_fn=boom)
        self.assertAlmostEqual(again["T-001"]["fav"]["3"], s["fav"]["3"])
        boom.assert_not_called()

    def test_open_holds_not_counted_and_not_frozen(self):
        data = shock.read_ledger(self.path)
        sc, _ = shock.score_all(data, datetime(2026, 11, 19, 15, 0, tzinfo=timezone.utc), self.scores,
                                hourly_fn=hourly_fn, daily_fn=daily_fn_factory())
        self.assertIn("1", sc["T-001"]["fav"])
        self.assertNotIn("2", sc["T-001"]["fav"])                               # 11-20 open not reached yet
        self.assertFalse(self.scores.exists())

    def test_blocked_prices_warn_instead_of_crash(self):
        text = shock.report(self.path, days=30, now=NOW_SCORE, scores_path=self.scores,
                            hourly_fn=lambda *a: {}, daily_fn=lambda *a: {})
        self.assertIn("시세 수신 실패", text)

    def test_report_lists_candidate_and_inverse(self):
        text = shock.report(self.path, days=30, now=NOW_SCORE, scores_path=self.scores,
                            hourly_fn=hourly_fn, daily_fn=daily_fn_factory())
        self.assertIn("후보(둘 중 하나)", text)
        self.assertIn("SOXS", text)
        self.assertIn("1/20", text)

    def test_broad_market_proxy_keeps_its_own_ratio(self):
        c = shock.conditions(event(theme="BROAD_MARKET"), NOW_REC, daily_fn_factory(spy_up=False))
        self.assertEqual(list(c["proxy_vs_sma50"]), ["SPY"])
        self.assertTrue(c["below50"])                                           # SPY 90 vs ~100 average
        self.assertFalse(c["spy_ge50"])

    def test_nan_price_never_freezes_or_breaks_report(self):
        def nan_hourly(tickers, start):
            out = hourly_fn(tickers, start)
            out["SOXX"].loc[POST_1817, "Open"] = float("nan")                  # the entry bar has no price
            out["SOXX"].loc[POST_1817, "Close"] = float("nan")
            return out
        data = shock.read_ledger(self.path)
        sc, _ = shock.score_all(data, NOW_SCORE, self.scores, hourly_fn=nan_hourly, daily_fn=daily_fn_factory())
        self.assertTrue(all(isinstance(v, float) for v in sc["T-001"]["fav"].values()))
        self.assertEqual(sc["T-001"]["entry_bar_utc"], et("2026-11-17 19:00").isoformat())  # next clean bar
        shock.report(self.path, days=30, now=NOW_SCORE, scores_path=self.scores, hourly_fn=nan_hourly, daily_fn=daily_fn_factory())

    def test_unscorable_inverse_freezes_partial_and_stale_freezes_empty(self):
        no_inv = lambda t, s: {k: v for k, v in hourly_fn(t, s).items() if k != "SOXS"}
        data = shock.read_ledger(self.path)
        later = datetime(2026, 12, 10, 0, 0, tzinfo=timezone.utc)               # > PARTIAL_DAYS after entry
        sc, _ = shock.score_all(data, later, self.scores, hourly_fn=no_inv, daily_fn=daily_fn_factory())
        frozen = shock.read_scores(self.scores)["scores"]["T-001"]
        self.assertTrue(frozen["incomplete"])
        self.assertIn("3", frozen["fav"])                                       # 1x result kept
        self.assertEqual(frozen["sha256"], shock.digest(frozen))
        other = Path(self.dir.name) / "scores2.json"
        never = datetime(2027, 6, 1, tzinfo=timezone.utc)                       # > STALE_DAYS, prices never came
        shock.score_all(data, never, other, hourly_fn=lambda *a: {}, daily_fn=lambda *a: {})
        self.assertTrue(shock.read_scores(other)["scores"]["T-001"]["incomplete"])

    def test_hand_edited_frozen_score_is_ignored(self):
        data = shock.read_ledger(self.path)
        shock.score_all(data, NOW_SCORE, self.scores, hourly_fn=hourly_fn, daily_fn=daily_fn_factory())
        raw = json.loads(self.scores.read_text(encoding="utf-8"))
        raw["scores"]["T-001"]["fav"]["3"] = 0.5
        self.scores.write_text(json.dumps(raw), encoding="utf-8")
        sc, _ = shock.score_all(data, NOW_SCORE, self.scores, hourly_fn=hourly_fn, daily_fn=daily_fn_factory(), save=False)
        self.assertAlmostEqual(sc["T-001"]["fav"]["3"], -(95 / 89 - 1) - shock.COST)

    def test_union_review_counter(self):
        data = {"events": [], "fills": []}
        for i, (cv, cs) in enumerate(((True, False), (False, True), (False, False))):
            e = event(id=f"U-{i}")
            e["conditions"] = {"cand_vix": cv, "cand_spy": cs}
            data["events"].append(e)
        scores = {f"U-{i}": {"fav": {"3": 0.02 * (i + 1)}, "inverse": {}} for i in range(3)}
        board = shock.scoreboard(data, scores)
        self.assertEqual(board["negative|후보(둘 중 하나)"]["fav_3"]["n"], 2)
        self.assertAlmostEqual(board["negative|후보(둘 중 하나)"]["fav_3"]["median"], 0.03)
        self.assertEqual(board["negative|후보 아님"]["fav_3"]["n"], 1)

    def test_check_reports_blocked_prices(self):
        with self.assertRaises(shock.ShockError):
            shock.check(daily_fn=lambda *a: {})

    def test_cli_add_and_validate_use_patched_paths(self):
        src = Path(self.dir.name) / "in.json"
        src.write_text(json.dumps({"events": [event(id="T-009", source_url="https://example.com/z")]}), encoding="utf-8")
        target = Path(self.dir.name) / "cli.json"
        with mock.patch.object(shock, "LEDGER", target), mock.patch.object(shock, "SCORES", self.scores), \
                mock.patch.object(shock, "_yf_daily", daily_fn_factory()), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(shock.main(["add", str(src)]), 0)
            self.assertEqual(shock.main(["validate"]), 0)
            self.assertEqual(shock.main(["add", str(src)]), 1)                 # duplicate refused, no traceback
        self.assertEqual([e["id"] for e in shock.read_ledger(target)["events"]], ["T-009"])


if __name__ == "__main__":
    unittest.main()
