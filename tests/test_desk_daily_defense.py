"""§3.3 live list, ledger cutover and simulated daily profit-taking, offline."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from desk import config, daily_defense as d, daily_settlement as fills, journal, ledger, sim_account, state
from tests.test_desk_sim_account import _make_book


DAY = "2026-12-14"
PREV = "2026-12-11"
MORNING = datetime(2026, 12, 14, 9, tzinfo=config.NY)
SYMBOLS = "ABCDE"


def panel(n=8):
    universe, history = {}, {}
    for i in range(n):
        tk = chr(65 + i) if i < 26 else f"S{i}"
        universe[tk] = dict(cik=str(i), sector=f"s{i % 4}")
        history[tk] = [(100 + ((-1) ** j) * (1 + i / 20), 100 if j < 63 else 300 - i, 1e8, 100)
                       for j in range(64)]
    return universe, history


def lot(tk, vol=0.03):
    return dict(ticker=tk, weight=0.20, rank=1, volatility=vol, rate=d.profit_rate(vol), close=110)


class DailyRules(unittest.TestCase):
    def test_percentage_points_sample_sd_and_unrounded_rate(self):
        _, history = panel()
        x = history["A"]
        c = np.array(x)[-21:, 0]
        expected = np.std(np.diff(c) / c[:-1], ddof=1)
        m = d.metrics(x)
        self.assertAlmostEqual(m["volatility"], expected)
        self.assertAlmostEqual(m["rate"], expected)
        self.assertEqual(d.limit_price(100, 0.03), 103)
        self.assertEqual(d.limit_price(100.00000000000001, 0.03), 103)
        self.assertEqual(d.limit_price(100.00000001, 0.03), 103.01)
        self.assertEqual(d.limit_price(100, 0.030001), 103.01)
        self.assertEqual(d.limit_price(100, 0.008), 101)
        self.assertEqual(d.limit_price(100, 0.20), 112)
        for invalid in (0, -1, float("nan"), float("inf"), None, True):
            with self.assertRaises(d.Unavailable):
                d.limit_price(100, invalid)
            with self.assertRaises(d.Unavailable):
                d.limit_price(invalid, 0.03)

    def test_volume_lookbacks_exclude_their_signal_window(self):
        _, history = panel()
        x = history["A"]
        self.assertEqual(d.metrics(x)["rv"], 3.0)
        self.assertAlmostEqual(d.metrics(x)["pulse"], 5 / 3)
        self.assertIsNone(d.metrics(x[1:]))
        self.assertIsNone(d.metrics(x[:-1] + [(100, 500, 1e8, 9)]))
        self.assertIsNone(d.metrics([(p, v, 49_000_000, r) for p, v, _, r in x]))
        self.assertIsNone(d.metrics([(100, 100, 1e8, 100)] * 64))

    def test_issuer_sector_and_existing_cutoffs(self):
        u, _ = panel(26)
        u["B"]["cik"] = u["A"]["cik"]
        u["A"]["sector"] = u["C"]["sector"] = u["D"]["sector"] = "same"
        ranks = {tk: {"rank": i} for i, tk in enumerate(u, 1)}
        got = d.select(u, ranks, ["Y", "Z"])
        self.assertIn("Y", got)
        self.assertIn("A", got)
        self.assertNotIn("Z", got)
        self.assertNotIn("B", got)
        self.assertNotIn("D", got)
        self.assertEqual(len(got), 5)

    def test_water_filling_and_no_reweight_until_roster_changes(self):
        output = d.allocate([lot(t, v) for t, v in zip(SYMBOLS, [0.01, .02, .03, .04, .09])])
        self.assertAlmostEqual(sum(output.values()), 1)
        self.assertEqual(output["A"], .25)
        self.assertLess(output["E"], output["D"])
        u, h = panel()
        initial = d.propose(u, h)
        h["A"] = [(100 + 3 * (i % 2), v, m, raw) for i, (_, v, m, raw) in enumerate(h["A"])]
        revised = d.propose(u, h, initial)
        self.assertFalse(revised["changed"])
        self.assertEqual([r["weight"] for r in initial["names"]], [r["weight"] for r in revised["names"]])
        self.assertNotEqual(initial["names"][0]["rate"], revised["names"][0]["rate"])

    def test_missing_incumbent_or_inadequate_coverage_is_not_a_rotation(self):
        u, h = panel(50)
        old = d.propose(u, h)
        h.pop("A")
        self.assertEqual(d.propose(u, h)["available"], 49)
        with self.assertRaises(d.Unavailable):
            d.propose(u, h, old)
        h.pop("B")
        with self.assertRaises(d.Unavailable):
            d.propose(u, h)

    def test_display_prices_are_separate_cached_and_match_the_frozen_close(self):
        screen = state.Desk()
        days = ["2026-12-09", "2026-12-10", PREV]
        data = {"A": {days[0]: (108, 109), PREV: (111, 110)}, "B": {PREV: (54, 55)}}
        names = {tk: lot(tk) for tk in "AB"}
        with patch.object(state.marketdata, "_sip_basket_bars", return_value=data) as source:
            for _ in range(2):
                charts = screen._daily_chart_closes(days, names, MORNING)
                self.assertEqual(set(charts), {"A"})
                np.testing.assert_allclose(charts["A"], [109, np.nan, 110])
            source.assert_called_once_with(["A", "B"], days[0], PREV, MORNING - timedelta(minutes=16), full=True)
            self.assertIsNone(screen.book)
        with patch.object(state.marketdata, "_sip_basket_bars", side_effect=OSError()):
            self.assertEqual(screen._daily_chart_closes(days, {"C": lot("C")}, MORNING), {})

    def test_todays_sheet_stays_visible_until_actual_close(self):
        for day in (DAY, "2026-12-24", "2027-06-01"):
            cal = config.market_calendar()
            opn, end = cal.session_open(day), cal.session_close(day)
            self.assertEqual(d.order_session(opn + timedelta(minutes=25))[0], day)
            self.assertEqual(d.order_session(end - timedelta(seconds=1))[0], day)
            self.assertEqual(d.order_session(end)[0], cal.next_session(day).date().isoformat())
        self.assertEqual(d.order_session(MORNING)[1].strftime("%H:%M"), "23:30")

    def test_close_signal_and_post_market_delay(self):
        with self.assertRaises(d.Unavailable):
            d.inputs(PREV, config.market_calendar().session_close(PREV) + timedelta(minutes=19))
        with self.assertRaises(d.Unavailable):
            d.capture(DAY, "2026-12-10", MORNING, False)

    def test_no_preview_or_buyback_for_closed_lot(self):
        entries = [dict(type="deposit", amount=1500, date=DAY)]
        for price, qty in [(100, 2), (106, 1)]:
            entries.append(dict(type="buy", ticker="A", price=price, qty=qty, date=DAY))
        acct = journal.compute(entries, {"A": 101})
        rows = d.exit_rows([lot("A"), lot("B")], acct["positions"], {"B"})
        self.assertEqual(rows[0]["basis"], 102)
        self.assertEqual(rows[0]["limit"], 105.06)
        self.assertTrue(rows[1]["closed"])
        self.assertIsNone(rows[1]["limit"])
        a = state.draft_actions([lot("A"), lot("B")], acct, {"A": 101, "B": 100}, True, .02, {"B"})
        self.assertEqual([(x["ticker"], x["side"]) for x in a], [("A", "HOLD")])
        self.assertEqual(state.draft_actions([lot("A")], acct, {"A": 100}, False, 0), [])


class SignalRecords(unittest.TestCase):
    def setUp(self):
        store = tempfile.TemporaryDirectory()
        self.addCleanup(store.cleanup)
        self.base = Path(store.name)
        self.enter_patch = patch.object(d, "folder", return_value=self.base)
        self.enter_patch.start()
        self.addCleanup(self.enter_patch.stop)

    def test_immutable_signal_and_daily_refresh(self):
        with patch.object(d, "inputs", return_value=panel()) as fetch:
            record = d.capture(DAY, PREV, MORNING, False)
            self.assertTrue(record["changed"])
            self.assertFalse(record["late"])
            self.assertEqual(record, d.capture(DAY, PREV, MORNING + timedelta(hours=1), False))
            self.assertEqual(fetch.call_count, 1)
            second = d.capture("2026-12-15", DAY, MORNING + timedelta(days=1), False)
            self.assertFalse(second["changed"])
            self.assertEqual(second["effective_date"], DAY)
            self.assertEqual(len(d.tracked_through(DAY)), 5)
            switched = d.capture("2026-12-16", "2026-12-15", MORNING + timedelta(days=2), True)
            self.assertTrue(switched["changed"])
        record["names"][0]["volatility"] += .01
        (self.base / (DAY + ".json")).write_text(json.dumps(record), encoding="utf8")
        with self.assertRaises(d.Unavailable):
            d.load(DAY)

    def test_route_independent_of_legacy_monthly_input(self):
        ref = dict(close=99, sma100=100, mode="blocked", reason="missing old basket",
                   switched=False, signal_date=PREV, basket_symbols=["ZZ"])
        with patch.object(d, "inputs", return_value=panel()):
            got = d.route(ref, DAY, MORNING)
        self.assertEqual(got["mode"], "daily")
        self.assertTrue(got["order_due"])
        self.assertEqual(len(got["new_targets"]), 5)
        self.assertEqual(got["basket_symbols"], [])
        self.assertEqual(ref["basket_symbols"], ["ZZ"])
        self.assertIs(d.route(ref, PREV, MORNING), ref)
        for price in (None, 100, 121):
            other = dict(ref, close=price)
            self.assertIs(d.route(other, DAY, MORNING), other)

    def test_failed_daily_fetch_cannot_fall_back_to_monthly_or_leak_errors(self):
        ref = dict(close=99, sma100=100, mode="finviz", switched=False, signal_date=PREV,
                   order_due=True, new_targets=[lot("M")])
        with patch.object(d, "inputs", side_effect=OSError("private detail")):
            out = d.route(ref, DAY, MORNING)
        self.assertFalse(out["order_due"])
        self.assertFalse(out["new_targets"])
        self.assertEqual(out["mode"], "blocked")
        self.assertNotIn("private", out["reason"])

    def test_no_post_close_backfill_and_late_flag(self):
        with patch.object(d, "inputs", return_value=panel()):
            with self.assertRaises(d.Unavailable):
                d.capture(DAY, PREV, MORNING + timedelta(hours=8), False)
            self.assertTrue(d.capture(DAY, PREV, MORNING + timedelta(hours=1), False)["late"])

    def test_fill_record_requires_complete_market_and_matches_original_signal(self):
        info = dict(session=DAY, sha256="test", names=[lot(tk) for tk in SYMBOLS], late=False)
        data = {tk: dict(high=105, last=100, count=374) for tk in SYMBOLS}
        end = fills.window(DAY)[1]
        with patch.object(fills, "fetch", return_value=data) as fetch:
            with self.assertRaises(d.Unavailable):
                fills.settlement(info, end + timedelta(minutes=19))
            for _ in range(2):
                self.assertEqual(fills.settlement(info, end + timedelta(minutes=21)), data)
            self.assertEqual(fetch.call_count, 1)
            with self.assertRaises(d.Unavailable):
                fills.settlement(dict(info, sha256="different"), end + timedelta(minutes=25))

    def test_early_close_minute_bounds_and_incomplete_dataset(self):
        begin, end = fills.window("2026-12-24")
        self.assertEqual((end - begin).seconds // 60, 195)
        bars = [dict(t=t.isoformat(), h=h, c=100., v=1000) for t, h in
                [(begin - timedelta(minutes=1), 199), (begin, 103), (end - timedelta(minutes=1), 102), (end, 999)]]
        response = MagicMock()
        with patch.object(fills.sip, "_alpaca_credentials", return_value=("id", "key")), \
                patch.object(fills.requests, "get", return_value=response):
            response.json.return_value = {"bars": {"A": bars}}
            self.assertEqual(fills.fetch("2026-12-24", ["A"])["A"]["high"], 103)
            response.json.return_value = {"bars": {"A": bars[:2]}}
            with self.assertRaises(d.Unavailable):
                fills.fetch("2026-12-24", ["A"])


class DailyPaper(unittest.TestCase):
    def setUp(self):
        self.book = _make_book(
            lambda days: [200 if x < "2026-11-15" else 100 for x in days],
            {tk: lambda days: [100.] * len(days) for tk in "ABCDEFWX"},
            start_end=("2026-06-01", "2026-12-17"))
        self.path = SimpleNamespace(days=self.book.days, weights=[{"W US": 1.0}] * len(self.book.days),
                                    rebalances={})

    def signal(self, day):
        tks = "ABCDF" if day >= "2026-12-16" else SYMBOLS
        names = [lot(tk, .02 if tk == "B" and day == "2026-12-15" else .03) for tk in tks]
        return dict(session=day, late=False, signal_date=self.book.days[self.book.days.index(day) - 1],
                    changed=day in (DAY, "2026-12-16"), names=names)

    def prices(self, record):
        day = record["session"]
        highs = {DAY: {"A": 103.01, "B": 103.00}, "2026-12-15": {"B": 102.01}}.get(day, {})
        return {r["ticker"]: dict(high=highs.get(r["ticker"], 100), last=100) for r in record["names"]}

    def replay(self, simulate=sim_account.simulate, **kwargs):
        params = dict(load_daily=self.signal, settle_daily=self.prices, names={}, start=PREV,
                      seed_krw=1300000, load_basket=lambda day: dict(effective_date="2026-12-01", symbols=["X"]))
        return simulate(self.book, self.path, **(params | kwargs))

    def test_legacy_to_daily_one_cent_no_refill_until_changed(self):
        sim = self.replay()
        events = sim["events"]
        self.assertEqual([(e["date"], e["mode"]) for e in events[:2]], [(PREV, "finviz"), (DAY, "daily")])
        self.assertEqual([(e["date"], e["ticker"], e["price"]) for e in events if e.get("kind") == "profit"],
                         [(DAY, "A", 103), ("2026-12-15", "B", 102)])
        self.assertEqual([e["date"] for e in events if "kind" not in e], [PREV, DAY, "2026-12-16"])
        self.assertEqual({p["ticker"] for p in sim["positions"]}, set("ABCDF"))
        self.assertAlmostEqual(sim["realized"], 10.)
        self.assertAlmostEqual(sim["equity"], 1010.)
        self.assertEqual(len(sim["history"]["dates"]), len(sim["history"]["etf_krw"]))

    def test_one_lot_enters_cash_another_is_held_even_after_exact_touch(self):
        def only_day(record):
            if record["session"] != DAY:
                raise d.Unavailable("기다림")
            return self.prices(record)
        sim = self.replay(settle_daily=only_day)
        self.assertAlmostEqual(sim["cash"], 206)
        self.assertAlmostEqual(sim["reference_cash_target"], .2)
        self.assertEqual({p["ticker"] for p in sim["positions"]}, set("BCDE"))
        self.assertEqual(sim["as_of"], DAY)
        self.assertTrue(sim["paused"])

    def test_no_nav_seal_for_missing_high_or_auction(self):
        def absent(record):
            raise d.Unavailable("1분봉 대기")
        for field in ("high", "open", "sell", "split"):
            with self.subTest(case=field):
                with patch.object(self.book, "opn", self.book.opn.copy()), patch.object(self.book, "cls", self.book.cls.copy()):
                    if field == "open":
                        self.book.opn.at[DAY, "A"] = np.nan
                    if field == "sell":
                        self.book.opn.at[DAY, "X"] = np.nan
                    if field == "split":
                        self.book.cls.at[DAY, "B"] = 50
                    sim = self.replay(settle_daily=absent if field == "high" else self.prices)
                    self.assertEqual(sim["pending_since"], DAY)
                    self.assertEqual(sim["as_of"], PREV)
                    self.assertEqual([x["ticker"] for x in sim["positions"]], ["X"])
                    with tempfile.TemporaryDirectory() as tmp:
                        path = Path(tmp) / "paper.jsonl"
                        ledger.record_sim(sim, path)
                        self.assertEqual(ledger.read(path)[-1]["date"], PREV)

    def test_late_or_missing_signal_holds_instead_of_buying_old_fallback(self):
        for loader in (lambda day: None, lambda day: dict(self.signal(day), late=True)):
            never = MagicMock(side_effect=AssertionError("no fabricated opening trade"))
            sim = self.replay(load_daily=loader, settle_daily=never)
            self.assertEqual([p["ticker"] for p in sim["positions"]], ["X"])
            self.assertEqual(len(sim["events"]), 1)
            self.assertTrue(sim["paused"])
            never.assert_not_called()

    def test_paper_comparison_same_record_once_and_unchanged_draft(self):
        prices = MagicMock(side_effect=self.prices)
        account = self.replay(sim_account.dashboard, settle_daily=prices)
        comp = account.pop("exit_comparison")
        self.assertEqual(account, self.replay())
        self.assertEqual((comp["sessions"], comp["defense"], comp["skipped"]), (4, 4, 0))
        self.assertEqual(prices.call_count, 4)
        rows = {r["multiple"]: r for r in comp["rows"]}
        self.assertEqual(set(rows), {0, 0.8, 1, 1.2})
        self.assertTrue(rows[1]["active"])
        self.assertEqual(sum(r["active"] for r in rows.values()), 1)
        self.assertAlmostEqual(rows[1]["gain"], .01)
        self.assertAlmostEqual(rows[.8]["gain"], .0096)
        self.assertEqual([rows[m]["exits"] for m in (0.8, 1, 1.2, 0)], [2, 2, 0, 0])
        self.assertAlmostEqual(rows[0]["gain"], 0.)
        self.assertTrue(all(r["drawdown"] == 0 for r in rows.values()))

    def test_comparison_uses_pre_cutover_mark_and_includes_first_loss(self):
        self.book.cls.at[PREV, "X"] = 107
        account = self.replay(sim_account.dashboard)
        comp = account["exit_comparison"]
        row = next(r for r in comp["rows"] if r["multiple"] == 0)
        self.assertAlmostEqual(row["gain"], 1000 / 1010 - 1)
        self.assertAlmostEqual(row["drawdown"], row["gain"])
        self.assertAlmostEqual(next(r for r in comp["rows"] if r["active"])["gain"], 0.)

    def test_no_comparison_on_unsettled_or_future_sessions(self):
        def pending(record):
            raise d.Unavailable("마감 대기")
        s = self.replay(sim_account.dashboard, settle_daily=pending)
        self.assertEqual(s["exit_comparison"]["pending"], DAY)
        self.assertEqual(s["exit_comparison"]["rows"], [])
        with patch.object(d, "RULE", replace(d.RULE, effective="2026-12-18")):
            s = self.replay(sim_account.dashboard)
            self.assertEqual(s["exit_comparison"]["sessions"], 0)
            self.assertIsNone(s["exit_comparison"]["pending"])
            self.assertEqual(s["exit_comparison"]["rows"], [])

    def test_soxx_recovery_removes_defensive_limits(self):
        self.book.cls.loc[DAY:, "SOXX"] = 290.
        settle = MagicMock(side_effect=self.prices)
        sim = self.replay(settle_daily=settle)
        self.assertEqual(settle.call_count, 1)
        self.assertEqual(sim["mode"], "desk")
        self.assertEqual([p["ticker"] for p in sim["positions"]], ["W"])
        self.assertAlmostEqual(sim["equity"], 1006.)


if __name__ == "__main__":
    unittest.main()
