"""Tests for the Nov-1 simulated strategy account (desk/sim_account.py) and UI terminology."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from desk import config, finviz_switch, sim_account


def _make_book(soxx_series, extra_prices=None, start_end=("2026-06-01", "2026-12-07")):
    cal = finviz_switch.market_calendar()
    days = list(cal.sessions_in_range(start_end[0], start_end[1]).strftime("%Y-%m-%d"))
    n = len(days)
    data = {"SOXX": np.asarray(soxx_series(days), float)}
    for tk, fn in (extra_prices or {}).items():
        data[tk] = np.asarray(fn(days), float)
    cls = pd.DataFrame(data, index=days)
    opn = cls.copy()
    fx = np.full(n, 1300.0)
    etf_idx = pd.to_datetime(days) + pd.Timedelta(days=1)
    etf = pd.Series(np.linspace(10000.0, 9000.0, n), index=etf_idx)
    return SimpleNamespace(
        days=days,
        cls=cls,
        opn=opn,
        fx=fx,
        etf=etf,
        ticker={"W US": "W", "X US": "X"},
        names={"W US": "Winner Corp", "X US": "Extra Inc."},
    )


class SimAccountTest(unittest.TestCase):
    def test_defensive_nov_and_paused_dec_holds_positions_without_liquidating(self):
        # SOXX stays below 100-day SMA from Nov onward: Nov basket buys A & B (1/7 each, 5/7 cash),
        # Dec has no basket -> §3.1 holds existing A & B + cash unchanged.
        def soxx(days):
            return [200.0 if d < "2026-10-15" else 130.0 for d in days]

        def px_a(days):
            return [100.0 if d < "2026-11-15" else 120.0 for d in days]

        def px_b(days):
            return [50.0 if d < "2026-11-15" else 55.0 for d in days]

        book = _make_book(soxx, {"A": px_a, "B": px_b})
        path = SimpleNamespace(days=book.days, weights=[{} for _ in book.days], rebalances={})
        nov_basket = {
            "effective_date": "2026-11-02",
            "signal_date": "2026-10-30",
            "symbols": ["A", "B"],
            "source": "research_reconstruction",
        }

        def loader(day):
            return nov_basket if day.startswith("2026-11") else None

        res = sim_account.simulate(
            book, path, quotes={"A": {"price": 125.0}},
            start="2026-11-01", seed_krw=10_000_000.0, load_basket=loader,
            names={"A": "Alpha", "B": "Beta"},
        )
        self.assertIsNotNone(res)
        self.assertEqual(res["first_trade_date"], "2026-11-02")
        self.assertEqual(res["mode"], "finviz")
        self.assertTrue(res["paused"])
        self.assertIn("12월", res["pause_reason"])
        self.assertEqual([p["ticker"] for p in res["positions"]], ["A", "B"])
        self.assertEqual(res["positions"][0]["name"], "Alpha")
        # A rose 100 -> 125 (+25%), B rose 50 -> 55 (+10%), 5/7 cash (0%) => (1.25 + 1.10 + 5) / 7 - 1
        expected_usd_ret = (1.25 + 1.10 + 5.0) / 7.0 - 1.0
        self.assertAlmostEqual(res["pnl_usd_pct"], expected_usd_ret, places=6)
        self.assertAlmostEqual(res["pnl_krw_pct"], expected_usd_ret, places=6)  # flat FX=1300
        self.assertEqual(res["history"]["dates"][0], "2026-11-01")
        self.assertEqual(res["history"]["krw"][0], 10_000_000.0)
        self.assertEqual(len(res["reference_targets"]), 2)
        self.assertAlmostEqual(res["reference_cash_target"], 5.0 / 7.0, places=6)

    def test_switch_from_defensive_to_weekly_desk_rebalances_at_open(self):
        # SOXX below 100d in early Nov -> buys A (1/7); SOXX jumps above 100d on Nov 12 -> switches to W (100%) on Nov 13.
        def soxx(days):
            return [200.0 if d < "2026-10-15" else (120.0 if d < "2026-11-12" else 260.0) for d in days]

        def px_a(days):
            return [100.0 if d < "2026-11-10" else 110.0 for d in days]

        def px_w(days):
            return [50.0 if d < "2026-11-20" else 60.0 for d in days]

        book = _make_book(soxx, {"A": px_a, "W": px_w})
        weights = [{"W US": 1.0} for _ in book.days]
        path = SimpleNamespace(days=book.days, weights=weights, rebalances={})
        nov_basket = {"effective_date": "2026-11-02", "signal_date": "2026-10-30", "symbols": ["A"]}

        res = sim_account.simulate(
            book, path, quotes={},
            start="2026-11-01", seed_krw=10_000_000.0,
            load_basket=lambda d: nov_basket if d.startswith("2026-11") else None,
        )
        self.assertEqual(res["mode"], "desk")
        self.assertFalse(res["paused"])
        self.assertEqual([p["ticker"] for p in res["positions"]], ["W"])
        # Leg 1 (Nov 2 -> Nov 13): (1.10 + 6)/7; Leg 2 (Nov 13 -> Dec 7): 60/50 = 1.20
        expected = ((1.10 + 6.0) / 7.0) * 1.20 - 1.0
        self.assertAlmostEqual(res["pnl_usd_pct"], expected, places=6)
        self.assertGreater(res["realized"], 0.0)
        self.assertEqual(len(res["events"]), 2)
        self.assertEqual(res["events"][1]["mode"], "desk")

    def test_basket_symbols_since_collects_from_start_month_onward(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "2026-10.json").write_text(json.dumps({"symbols": ["OLD"]}), encoding="utf-8")
            (folder / "2026-11.json").write_text(json.dumps({"symbols": ["EW", "WAT"]}), encoding="utf-8")
            (folder / "2026-12.json").write_text(json.dumps({"symbols": ["CBOE"]}), encoding="utf-8")
            got = sim_account.basket_symbols_since("2026-11-01", directory=folder)
            self.assertEqual(got, {"EW", "WAT", "CBOE"})

    def test_ui_has_no_awkward_evacuation_basket_wording(self):
        self.assertEqual(sim_account.DEFAULT_SEED_KRW, 70_000_000.0)
        for name in ("index.html", "app.js", "season.js", "erules.js"):
            text = (config.STATIC / name).read_text(encoding="utf-8")
            self.assertNotIn("대피 바스켓", text, f"{name} still contains '대피 바스켓'")
            self.assertNotIn("바스켓", text, f"{name} still contains '바스켓'")


if __name__ == "__main__":
    unittest.main()
