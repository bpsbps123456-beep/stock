"""Unit tests for the FINVIZ-independent US full-universe defensive screener."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from desk import (
    config,
    defensive_screener as ds,
    finviz_basket as basket,
    finviz_score as score,
    finviz_trend as trend,
)


def _ny(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp).replace(tzinfo=config.NY)


def _rising_bars(sessions: list[str], *, start: float = 50.0, step: float = 0.2,
                 vol: float = 1_000_000.0, last_vol: float = 2_000_000.0) -> dict[str, tuple[float, float, float]]:
    out = {}
    for i, day in enumerate(sessions):
        c = start + i * step
        v = last_vol if i == len(sessions) - 1 else vol
        out[day] = (c, c, v)
    return out


def _sec_profile(
    state: str = "CA",
    *,
    filed: str = "2026-11-05",
    period: str = "2026-09-30",
    ca: float = 400.0,
    cl: float = 200.0,
    eq: float = 1000.0,
    debt: float = 300.0,
    shares: float = 100_000_000.0,
) -> dict:
    return {
        "cik": 1001,
        "entity_name": "Test Corp",
        "business_state": state,
        "fetched_date": "2026-12-08",
        "statements": [{
            "filed": filed,
            "accession": "0001-26-000001",
            "period": period,
            "share_date": period,
            "shares": shares,
            "facts": {
                "Assets": 2000.0,
                "AssetsCurrent": ca,
                "LiabilitiesCurrent": cl,
                "StockholdersEquity": eq,
                "LongTermDebt": debt,
            },
        }],
    }


class TestDefensiveScreenerMath(unittest.TestCase):
    def test_wilder_rsi_matches_pandas_ewm_seed(self):
        rng = np.random.default_rng(42)
        closes = 100.0 + np.cumsum(rng.normal(0.1, 1.5, size=220))
        got = ds.wilder_rsi(closes, 14)

        # Reference formula from finviz_rotation_20261119/technicals.py
        s = pd.Series(closes)
        chg = s.diff().dropna()
        gain, loss = chg.clip(lower=0), (-chg).clip(lower=0)
        avgs = []
        for ser in (gain, loss):
            ser = ser.copy()
            ser.iloc[13] = ser.iloc[:14].mean()
            avgs.append(ser.iloc[13:].ewm(alpha=1 / 14, adjust=False).mean())
        ref = float((100 * avgs[0] / (avgs[0] + avgs[1])).iloc[-1])
        self.assertIsNotNone(got)
        self.assertAlmostEqual(got, ref, places=10)

    def test_debt_ratio_variants_and_upper_bound(self):
        self.assertEqual(ds.debt_ratio({"StockholdersEquity": 0})[0], None)
        r, m = ds.debt_ratio({"StockholdersEquity": 1000, "DebtLongtermAndShorttermCombinedAmount": 400})
        self.assertAlmostEqual(r, 0.4)
        self.assertEqual(m, "reported_borrowings")

        r2, m2 = ds.debt_ratio({"StockholdersEquity": 1000, "LongTermDebtNoncurrent": 250,
                                "LongTermDebtCurrent": 50, "FinanceLeaseLiability": 100})
        self.assertAlmostEqual(r2, 0.4)
        self.assertEqual(m2, "reported_borrowings")

        r3, m3 = ds.debt_ratio({"StockholdersEquity": 1000, "Liabilities": 350})
        self.assertAlmostEqual(r3, 0.35)
        self.assertEqual(m3, "liabilities_upper_bound")

        r4, m4 = ds.debt_ratio({"StockholdersEquity": 1000, "Liabilities": 1200})
        self.assertIsNone(r4)
        self.assertEqual(m4, "missing_debt")

    def test_evaluate_technicals_distinguishes_current_and_30_40_175(self):
        cal = config.market_calendar()
        sessions = cal.sessions_in_range(cal.session_offset("2026-11-30", -249), "2026-11-30").strftime("%Y-%m-%d").tolist()

        # Full 250-day uptrend passes both
        both = ds.evaluate_technicals(_rising_bars(sessions), sessions)
        self.assertIsNotNone(both)
        self.assertTrue(both["pass_current"])
        self.assertTrue(both["pass_sma30_40_175"])
        self.assertAlmostEqual(both["rel_vol"], 2.0, places=6)

        # 185-day history passes 30/40/175 only (too short for SMA200)
        short = ds.evaluate_technicals(_rising_bars(sessions[-185:]), sessions)
        self.assertIsNotNone(short)
        self.assertFalse(short["pass_current"])
        self.assertTrue(short["pass_sma30_40_175"])

        # Volume <= 500k or rel_vol <= 1.0 or price <= 10 rejected
        self.assertIsNone(ds.evaluate_technicals(_rising_bars(sessions, vol=400_000), sessions))
        self.assertIsNone(ds.evaluate_technicals(_rising_bars(sessions, last_vol=1_000_000), sessions))
        self.assertIsNone(ds.evaluate_technicals(_rising_bars(sessions, start=5.0, step=0.01), sessions))

        # Split adjustment restores as-traded price & volume units
        post_split = ds.evaluate_technicals(_rising_bars(sessions, start=4.0, step=0.01, vol=2_000_000, last_vol=4_000_000),
                                            sessions, split_mult=2.0)
        self.assertIsNotNone(post_split)
        self.assertGreater(post_split["close"], 10.0)
        self.assertAlmostEqual(post_split["avg_vol"], 1_000_000.0, places=3)

    def test_evaluate_fundamentals_enforces_strict_filing_cutoff_us_domicile_and_freshness(self):
        ok = ds.evaluate_fundamentals(_sec_profile(filed="2026-11-29", period="2026-09-30"), "2026-11-30", 50.0)
        self.assertIsNotNone(ok)
        self.assertAlmostEqual(ok["current_ratio"], 2.0)
        self.assertAlmostEqual(ok["debt_equity"], 0.3)

        # Filing on signal_date itself is excluded (prevents after-hours lookahead)
        self.assertIsNone(ds.evaluate_fundamentals(_sec_profile(filed="2026-11-30", period="2026-09-30"), "2026-11-30", 50.0))
        # Foreign SEC business address (Ireland L2) excluded
        self.assertIsNone(ds.evaluate_fundamentals(_sec_profile(state="L2"), "2026-11-30", 50.0))
        # Stale balance sheet (>170 days) excluded
        self.assertIsNone(ds.evaluate_fundamentals(_sec_profile(filed="2026-08-01", period="2026-03-31"), "2026-11-30", 50.0))
        # Market cap <= $2B excluded
        self.assertIsNone(ds.evaluate_fundamentals(_sec_profile(shares=10_000_000), "2026-11-30", 50.0))

    def test_extract_sec_statements_skips_duration_and_old_comparatives(self):
        raw = {
            "facts": {
                "us-gaap": {
                    "Assets": {"units": {"USD": [
                        {"form": "10-Q", "filed": "2026-11-05", "end": "2026-09-30", "accn": "A1", "val": 5000},
                        {"form": "10-Q", "filed": "2026-11-05", "end": "2025-12-31", "accn": "A1", "val": 4500},
                        # Duration row (has 'start') should be ignored
                        {"form": "10-Q", "filed": "2026-11-05", "start": "2026-07-01", "end": "2026-09-30", "accn": "A1", "val": 999},
                    ]}},
                    "AssetsCurrent": {"units": {"USD": [
                        {"form": "10-Q", "filed": "2026-11-05", "end": "2026-09-30", "accn": "A1", "val": 2000},
                    ]}},
                    "LiabilitiesCurrent": {"units": {"USD": [
                        {"form": "10-Q", "filed": "2026-11-05", "end": "2026-09-30", "accn": "A1", "val": 1000},
                    ]}},
                    "StockholdersEquity": {"units": {"USD": [
                        {"form": "10-Q", "filed": "2026-11-05", "end": "2026-09-30", "accn": "A1", "val": 3000},
                    ]}},
                },
                "dei": {
                    "EntityCommonStockSharesOutstanding": {"units": {"shares": [
                        {"form": "10-Q", "filed": "2026-11-05", "end": "2026-10-31", "accn": "A1", "val": 80_000_000},
                    ]}},
                },
            },
        }
        rows = ds.extract_sec_statements(raw)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["period"], "2026-09-30")
        self.assertEqual(rows[0]["shares"], 80_000_000.0)
        self.assertEqual(rows[0]["facts"]["Assets"], 5000.0)


class TestDefensiveScreenerIntegration(unittest.TestCase):
    def test_screen_both_ranks_filters_dedups_and_freezes_without_finviz_window_expiry(self):
        cal = config.market_calendar()
        signal = "2026-11-30"
        sessions = cal.sessions_in_range(cal.session_offset(signal, -249), signal).strftime("%Y-%m-%d").tolist()

        # Build synthetic universe:
        # - TIGHT1 (rv=4.0, D/E=0.2) -> both
        # - DUP_A, DUP_B (rv=3.5, 3.4, same CIK=20, D/E=0.1) -> both in ranked, only DUP_A held (1 cash slot)
        # - LOOSE1 (rv=3.0, D/E=0.8) -> sma30_40_175 only
        # - LOWINST (rv=5.0, inst=0.2) -> excluded by inst > 0.40
        # - FOREIGN (rv=6.0, state=L2) -> excluded by US domicile
        uni = {k: {"name": k, "country": "United States", "market_cap": 10e9}
               for k in ("TIGHT1", "DUPA", "DUPB", "LOOSE1", "LOWINST", "FOREIGN")}
        ciks = {"TIGHT1": 10, "DUPA": 20, "DUPB": 20, "LOOSE1": 30, "LOWINST": 40, "FOREIGN": 50}
        vols = {"FOREIGN": 6e6, "LOWINST": 5e6, "TIGHT1": 4e6, "DUPA": 3.5e6, "DUPB": 3.4e6, "LOOSE1": 3e6}
        profiles = {
            10: _sec_profile(debt=200),
            20: _sec_profile(debt=100),
            30: _sec_profile(debt=800),
            40: _sec_profile(debt=100),
            50: _sec_profile(state="L2", debt=100),
        }
        insts = {"TIGHT1": 0.85, "DUPA": 0.90, "DUPB": 0.90, "LOOSE1": 0.75, "LOWINST": 0.20, "FOREIGN": 0.80}

        def fake_bars(symbols, first, last, cutoff, *, adjustment="split", **kwargs):
            return {s: _rising_bars(sessions, last_vol=vols[s]) for s in symbols if s in vols}

        # Captured 8 days AFTER month-end (would have been rejected by old FINVIZ 04:00 window!)
        capture_time = _ny("2026-12-08T09:00:00")
        results = ds.screen_both(
            signal,
            capture_time,
            universe=uni,
            ticker_to_cik=ciks,
            bars_fetcher=fake_bars,
            profile_loader=lambda cik, sig: profiles[cik],
            inst_loader=lambda s: insts[s],
        )

        self.assertEqual(results["current"]["ranked_symbols"], ["TIGHT1", "DUPA", "DUPB"])
        self.assertEqual(results["current"]["symbols"], ["TIGHT1", "DUPA"])
        self.assertEqual(results["current"]["cash_slots"], 5)

        self.assertEqual(results["sma30_40_175"]["ranked_symbols"], ["TIGHT1", "DUPA", "DUPB", "LOOSE1"])
        self.assertEqual(results["sma30_40_175"]["symbols"], ["TIGHT1", "DUPA", "LOOSE1"])
        self.assertEqual(results["sma30_40_175"]["cash_slots"], 4)

        # Freeze and reload via finviz_basket.load_basket with strict variant separation
        with TemporaryDirectory() as tmp:
            cur_dir = Path(tmp) / "cur"
            alt_dir = Path(tmp) / "alt"
            saved = ds.capture_missing(
                capture_time,
                current_dir=cur_dir,
                trend_dir=alt_dir,
                screener=lambda sig, now: results,
            )
            self.assertEqual(set(saved), {"2026-12:current", "2026-12:sma30_40_175"})

            # Second call is a zero-work no-op
            calls = []
            self.assertEqual(
                ds.capture_missing(capture_time, current_dir=cur_dir, trend_dir=alt_dir,
                                   screener=lambda sig, now: calls.append(sig)),
                {},
            )
            self.assertEqual(calls, [])

            loaded_cur = basket.load_basket("2026-12-10", cur_dir)
            self.assertEqual(loaded_cur["symbols"], ["TIGHT1", "DUPA"])
            self.assertEqual(loaded_cur["source"], ds.SOURCE)

            loaded_alt = basket.load_basket("2026-12-10", alt_dir,
                                            screen_url=trend.SCREEN_URL, live_source=trend.SOURCE)
            self.assertEqual(loaded_alt["symbols"], ["TIGHT1", "DUPA", "LOOSE1"])

            # Cross-loading alt basket with current screen_url still raises BasketError
            with self.assertRaises(basket.BasketError):
                basket.load_basket("2026-12-10", alt_dir)

    def test_self_source_still_rejects_capture_before_signal_close_window(self):
        rec = {
            "source": ds.SOURCE,
            "signal_date": "2026-11-30",
            "effective_date": "2026-12-01",
            "captured_at": _ny("2026-11-30T16:10:00").isoformat(),  # before 16:25 close+25m
            "screen_url": basket.SCREEN_URL,
            "ranked_symbols": ["ABC"],
            "symbols": ["ABC"],
            "cash_slots": 6,
        }
        with self.assertRaises(basket.BasketError):
            basket._check(rec, "2026-11-30", "2026-12-01", basket.SCREEN_URL, "finviz_close")

    def test_due_months_handles_mid_month_catchup_and_month_end_close(self):
        # Mid-month Dec 8 -> only 2026-12 is due (2027-01 signal 2026-12-31 has not closed)
        self.assertEqual(ds.due_months(_ny("2026-12-08T10:00:00")), [("2026-11-30", "2026-12-01")])
        # Dec 31 16:30 NY -> both 2026-12 and upcoming 2027-01 are due
        self.assertEqual(
            ds.due_months(_ny("2026-12-31T16:30:00")),
            [("2026-11-30", "2026-12-01"), ("2026-12-31", "2027-01-04")],
        )
        # Dec 31 16:10 NY -> 2027-01 not due yet (before 16:25)
        self.assertEqual(ds.due_months(_ny("2026-12-31T16:10:00")), [("2026-11-30", "2026-12-01")])

    def test_finviz_score_invalidates_cache_when_new_month_appears(self):
        with TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "score.json"
            stale = {
                "months": [{"month": "2026-11"}],
                "completed": "2026-12-07",
                "epoch": 9e12,  # far future epoch so TTL alone would return stale cache
            }
            cache_path.write_text(json.dumps(stale), encoding="utf-8")
            with unittest.mock.patch.object(score, "load_months", return_value=[
                {"month": "2026-11", "forward": False, "effective": "2026-11-02", "baskets": {"current": [], "sma30_40_175": []}},
                {"month": "2026-12", "forward": True, "effective": "2026-12-01", "baskets": {"current": [], "sma30_40_175": []}},
            ]), unittest.mock.patch.object(score, "fetch_prices", return_value={}), \
                    unittest.mock.patch("desk.state.last_completed_session", return_value="2026-12-07"):
                out = score.payload(force=False, path=cache_path)
            self.assertEqual([m["month"] for m in out["months"]], ["2026-11", "2026-12"])


if __name__ == "__main__":
    unittest.main()
