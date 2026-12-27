"""Offline checks for the five-name clock, four funded positions and historical settlement."""

from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from desk import config, daily_allocation as a, daily_defense as d, daily_settlement as fills
from desk import journal, sim_account, state
from tests.test_desk_daily_defense import panel
from tests.test_desk_sim_account import _make_book

FIRST = "2026-12-28"
NEXT = "2026-12-29"
THIRD = "2026-12-30"
LAST = "2026-12-24"
OPEN = datetime(2026, 12, 28, 9, 30, tzinfo=config.NY)


class FourOfFiveTest(unittest.TestCase):
    def setUp(self):
        store = tempfile.TemporaryDirectory()
        self.addCleanup(store.cleanup)
        self.root = Path(store.name)
        self.enterContext(patch.object(d, "folder", return_value=self.root))
        self.inputs = self.enterContext(patch.object(d, "inputs", return_value=panel()))
        self.lock = self.root / "allocations" / (FIRST + ".json")

    @staticmethod
    def route(day=FIRST, now=None, *, switched=False):
        cal = config.market_calendar()
        ref = dict(mode="finviz", signal_date=cal.previous_session(day).date().isoformat(),
                   close=90.0, sma100=100.0, switched=switched, new_targets=[{"ticker": "Z"}])
        return a.route(ref, day, now or cal.session_open(day).to_pydatetime() - timedelta(minutes=15))

    def test_sparse_ranks_are_relative_to_selected_five(self):
        names = [dict(ticker=t, rank=i) for t, i in zip("CGQKR", [12, 7, 25, 4, 13])]
        got = a.allocation(names)
        self.assertEqual([(r["ticker"], r["weight"]) for r in got],
                         [("K", .25), ("G", .25), ("C", .25), ("R", .25), ("Q", 0)])
        for bad in (names[:-1], names[:4] + [names[3]], names[:4] + [dict(ticker="R", rank=4)],
                    names[:4] + [dict(ticker="R", rank=False)]):
            with self.assertRaises(d.Unavailable):
                a.allocation(bad)

    def test_preselected_five_stay_immutable_and_only_four_enter_the_sheet(self):
        original = d.capture(FIRST, LAST, OPEN - timedelta(days=2), False)
        raw_path = self.root / (FIRST + ".json")
        frozen = raw_path.read_bytes()
        sheet = self.route()
        self.assertEqual(sheet["mode"], "daily")
        self.assertTrue(sheet["order_due"])
        self.assertEqual(sheet["new_cash_target"], 0)
        self.assertEqual(sheet["daily"]["watch"]["ticker"], "E")
        self.assertEqual(sheet["daily"]["watch"]["weight"], 0)
        self.assertEqual(sheet["daily"]["reference_sha256"], original["sha256"])
        lock = self.lock.read_bytes()
        row = a.load(FIRST)
        self.assertEqual(row["sha256"], d.signature(row))
        self.assertNotEqual(original["sha256"], row["sha256"])
        self.assertEqual(row["allocation"]["signal"], original["sha256"])
        self.assertEqual(sheet["daily"]["sha256"], row["sha256"])
        self.assertEqual([(r["ticker"], r["weight"]) for r in sheet["new_targets"]],
                         [(t, .25) for t in "ABCD"])
        self.assertEqual(len(row["allocation"]["tracked"]), 5)
        self.assertEqual(self.route(now=OPEN + timedelta(hours=1)), sheet)
        self.inputs.assert_called_once()
        self.assertEqual(raw_path.read_bytes(), frozen)
        self.assertEqual(self.lock.read_bytes(), lock)
        self.assertEqual(d.tracked_through(FIRST), set("ABCDE"))

    def test_same_five_even_if_today_the_fifth_is_first_and_volatility_changes(self):
        old = self.route()
        roster, bars = panel()
        bars["E"][-1] = (101, 700, 1e8, 100)
        bars["A"] = [(100 + 4 * (i % 2), v, m, raw) for i, (_, v, m, raw) in enumerate(bars["A"])]
        self.inputs.return_value = roster, bars
        new = self.route(NEXT)
        self.assertEqual(d.load(NEXT)["names"][0]["ticker"], "E")
        self.assertFalse(new["order_due"])
        self.assertEqual(new["effective_date"], FIRST)
        self.assertEqual(new["daily"]["allocation"], old["daily"]["allocation"])
        self.assertEqual(new["daily"]["watch"]["ticker"], "E")
        self.assertEqual([x["ticker"] for x in new["new_targets"]], list("ABCD"))
        self.assertNotEqual(new["new_targets"][0]["rate"], old["new_targets"][0]["rate"])
        self.assertNotEqual(new["daily"]["sha256"], old["daily"]["sha256"])
        self.assertEqual(list(self.lock.parent.glob("*.json")), [self.lock])

    def test_only_tracking_name_changes_still_rebalances_all_four(self):
        one = self.route()
        roster, bars = panel()
        bars["E"][-1] = (101, 200, 1e8, 9)  # ineligible, replaced by F
        self.inputs.return_value = roster, bars
        two = self.route(NEXT)
        self.assertTrue(two["order_due"])
        self.assertEqual(two["effective_date"], NEXT)
        self.assertEqual(two["daily"]["watch"]["ticker"], "F")
        self.assertEqual(two["new_targets"], one["new_targets"])
        self.assertNotEqual(two["daily"]["allocation"]["sha256"], one["daily"]["allocation"]["sha256"])

    def test_no_phantom_cash_or_reentry_and_sell_only_if_watch_is_held(self):
        sheet = self.route()
        targets = sheet["new_targets"]
        prices = {t: 100 for t in "ABCDE"}
        deposit = dict(type="deposit", amount=1000, date=LAST)
        acct = journal.compute([deposit], prices)
        orders = state.draft_actions(targets, acct, prices, True, .02)
        self.assertEqual({x["ticker"] for x in orders}, set("ABCD"))
        self.assertEqual(sum(x["amount"] for x in orders), 1000)
        acct = journal.compute([deposit, dict(date=LAST, ticker="E", type="buy", qty=2, price=100)], prices)
        after = state.draft_actions(targets, acct, prices, True, .02, {"C"})
        self.assertEqual([(x["ticker"], x["side"]) for x in after],
                         [("E", "SELL"), ("A", "BUY"), ("B", "BUY"), ("D", "BUY")])
        self.assertEqual(after[0]["qty"], 2)
        self.assertEqual(sum(x["amount"] for x in after[1:]), 750)
        exits = d.exit_rows(targets, acct["positions"], {"C"})
        self.assertEqual([x["ticker"] for x in exits], list("ABCD"))
        self.assertTrue(exits[2]["closed"])
        self.assertEqual(state.draft_actions(targets, acct, prices, False, .02), [])

    def test_corrupt_allocation_blocks_even_if_resigned(self):
        self.route()
        good = json.loads(self.lock.read_bytes())
        for change in ("signal", "weights", "date", "late", "digest"):
            row = json.loads(json.dumps(good))
            if change == "weights":
                row["tracked"][0]["weight"], row["tracked"][-1]["weight"] = 0, .25
            elif change == "date":
                row["allocated_at"] = (OPEN - timedelta(days=1)).isoformat()
            elif change == "late":
                row["late"] = True
            else:
                row["signal"] = "wrong"
            if change != "digest":
                row["sha256"] = d.signature(row)
            self.lock.write_text(json.dumps(row), encoding="utf-8")
            sheet = self.route()
            self.assertEqual(sheet["mode"], "blocked", change)
            self.assertFalse(sheet["order_due"])
            self.assertEqual(sheet["new_targets"], [])
            self.assertNotIn("daily", sheet)
            with self.assertRaises(d.Unavailable):
                a.load(FIRST)

    def test_missing_rotation_never_backfilled_or_guessed_from_later_ranks(self):
        d.capture(FIRST, LAST, OPEN - timedelta(hours=1), False)
        with self.assertRaises(d.Unavailable):
            a.load(FIRST)
        self.assertEqual(self.route(now=OPEN + timedelta(hours=7))["mode"], "blocked")
        self.assertEqual(self.route(NEXT)["mode"], "blocked")
        self.assertFalse(self.lock.exists())

    def test_preopen_list_does_not_backdate_a_late_allocation(self):
        d.capture(FIRST, LAST, OPEN - timedelta(days=1), False)
        sheet = self.route(now=OPEN)
        self.assertTrue(sheet["daily"]["late"])
        self.assertFalse(d.load(FIRST)["late"])
        self.assertTrue(self.route(NEXT)["daily"]["late"])
        self.assertFalse(self.route(THIRD, switched=True)["daily"]["late"])
        self.assertTrue(a.load(THIRD)["changed"])

    def test_old_session_and_cutover_without_rotation_keep_legacy_targets(self):
        old = self.route(LAST)
        self.assertEqual(len(old["new_targets"]), 5)
        self.assertEqual(a.load(LAST), d.load(LAST))
        self.assertEqual(a.strategy_name(LAST), d.ORDER_RULE_NAME)
        self.assertEqual(a.strategy_name(FIRST), a.ORDER_RULE_NAME)
        carry = self.route()
        self.assertEqual(carry["new_targets"], old["new_targets"])
        self.assertFalse(carry["order_due"])
        self.assertFalse(self.lock.exists())
        self.assertEqual(len(self.route(NEXT, switched=True)["new_targets"]), 4)

    def test_soxx_above_or_on_average_does_not_create_a_rotation(self):
        for price in (100, 101):
            weekly = dict(mode="desk", close=price, sma100=100)
            self.assertIs(a.route(weekly, FIRST, OPEN), weekly)
        self.inputs.assert_not_called()
        self.assertFalse(self.lock.exists())

    def test_only_funded_names_require_minutes_and_original_receipt_is_bound(self):
        self.route()
        row = a.load(FIRST)
        bars = {k: dict(high=102, last=101, count=367) for k in "ABCD"}
        with patch.object(fills, "fetch", return_value=bars) as fetch:
            settled = OPEN + timedelta(hours=7)
            self.assertEqual(fills.settlement(row, settled), bars)
            self.assertEqual(fills.settlement(a.load(FIRST), settled), bars)
            fetch.assert_called_once_with(FIRST, list("ABCD"))
            with self.assertRaises(d.Unavailable):
                fills.settlement(d.load(FIRST), settled)
        receipt = json.loads((self.root / "fills" / (FIRST + ".json")).read_bytes())
        self.assertEqual(receipt["signal"], row["sha256"])

    def test_default_simulator_and_paper_controls_never_refill_on_rank_only_day(self):
        self.route()
        self.route(NEXT)
        # The 28th uses the last completed close on the 24th, not its own close.
        book = _make_book(lambda days: [200 if t < LAST else 90 for t in days],
                          {k: lambda days: [100.] * len(days) for k in "ABCD"},
                          start_end=("2026-06-01", NEXT))
        path = SimpleNamespace(days=book.days, weights=[{}] * len(book.days), rebalances={})
        observed = []

        def settle(record):
            observed.append(record["session"])
            self.assertEqual([r["ticker"] for r in record["names"]], list("ABCD"))
            return {k: dict(high=110 if k == "A" else 100, last=100) for k in "ABCD"}

        sim = sim_account.dashboard(book, path, settle_daily=settle, start=FIRST,
                                    seed_krw=1_300_000, names={})
        self.assertIsNone(sim["pending_since"])
        self.assertEqual(observed, [FIRST, NEXT])
        self.assertEqual([x["count"] for x in sim["events"]], [4, 3])
        self.assertEqual({p["ticker"] for p in sim["positions"]}, set("BCD"))
        self.assertAlmostEqual(sim["reference_cash_target"], .25)
        self.assertEqual(len(sim["exit_comparison"]["rows"]), 4)
        self.assertEqual([x["exits"] for x in sim["exit_comparison"]["rows"]], [1, 1, 1, 0])
