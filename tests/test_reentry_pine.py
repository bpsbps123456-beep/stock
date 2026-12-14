"""Contract and synthetic transition tests. No market cache or network is required."""
import importlib.util
from pathlib import Path
import unittest

import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "data/derived/analysis/reentry_20261214/pine"
SPEC = importlib.util.spec_from_file_location("reentry_pine_qa", HERE / "verify_indicator.py")
qa = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qa)


class ReentryIndicatorTests(unittest.TestCase):
    def setUp(self):
        self.vol = [100] * 20

    def test_yellow_to_green_is_latched_until_exit(self):
        cases = [
            (11, 9, 10, 119, qa.YELLOW),
            (9.5, 10, 9, 200, qa.YELLOW),  # Between the two lines.
            (11, 9, 10, 120, qa.GREEN),
            (11, 9, 10, 40, qa.GREEN),
            (9, 9, 10, 70, qa.GREEN),  # Strictly below, not equal.
            (8.99, 9, 10, 200, qa.RED),
            (9.4, 10, 9, 200, qa.RED),
            (11, 9, 10, 101, qa.YELLOW),
            (8.5, 9, 10, 80, qa.RED),
        ]
        state = qa.RED
        for close, fast, slow, volume, expected in cases:
            state, _, _ = qa.advance(state, close, fast, slow, volume, self.vol)
            self.assertEqual(state, expected)

    def test_either_confirmation_allows_direct_green(self):
        for fast, slow, vol, reason in [(9, 10, 120, 2), (10, 9, 90, 1), (10, 9, 145, 3)]:
            state, ratio, got = qa.advance(qa.RED, 11, fast, slow, vol, self.vol)
            self.assertEqual((state, got), (qa.GREEN, reason))
            self.assertAlmostEqual(ratio, vol / 100)

    def test_no_close_above_no_promotion(self):
        for p in [qa.RED, qa.YELLOW]:
            for close in [9, 9.5, 10]:
                self.assertEqual(qa.advance(p, close, 10, 9, 200, self.vol)[0], p)
        self.assertEqual(qa.advance(qa.RED, 11, 10, 10, 119, self.vol)[0], qa.YELLOW)

    def test_missing_volume_has_its_own_status(self):
        for prior, vol in [(self.vol, 0), (self.vol, None), (self.vol, float("nan")),
                           (self.vol[:-1], 180), (self.vol[:-1]+[0], 180),
                           (self.vol[:-1]+[None], 180)]:
            self.assertEqual(qa.advance(qa.RED, 11, 9, 10, vol, prior), (qa.YELLOW, None, 0))
            self.assertEqual(qa.advance(qa.RED, 11, 10, 9, vol, prior), (qa.GREEN, None, 1))
        self.assertEqual(qa.advance(qa.RED, 11, 9, 10, 120, [None] + self.vol), (qa.GREEN, 1.2, 2))

    def test_close_signal_next_open_once_and_no_lookahead(self):
        # A falling baseline, weak recovery, strong volume, continued hold, exit.
        c = list(range(140, 109, -1)) + [122, 123, 121, 95, 94]
        bars = pd.DataFrame({"c": c, "o": [p+0.15 for p in c], "volume": [100]*len(c)},
                            index=pd.bdate_range("2026-07-01", periods=len(c)))
        bars.iloc[-4, 2] = 120
        z = qa.trace(bars)
        self.assertEqual(z.alert.iloc[-5:].tolist(), [1, 2, 0, -1, 0])
        self.assertEqual(z.mark.iloc[-5:].tolist(), [0, 1, 2, 0, -1])
        self.assertEqual(z.why.iloc[-3], 2)
        self.assertEqual(z["first"].iloc[-3], bars.o.iloc[-3])
        pd.testing.assert_frame_equal(qa.trace(bars.iloc[:-2]), z.iloc[:-2])

    def test_html_is_standalone_and_contains_exact_pine(self):
        self.assertGreater(qa.package(), 0)
        page = qa.PAGE.read_text(encoding="utf-8")
        self.assertNotIn("<script src=", page)
        self.assertIn("navigator.clipboard.writeText(pine.value)", page)
        self.assertIn('new Blob([pine.value]', page)
        self.assertNotIn("fetch(", page)

    def test_pine_request_and_alert_contract(self):
        script = qa.PINE.read_text(encoding="utf-8")
        self.assertTrue(script.startswith("//@version=6\n"))
        self.assertEqual(script.count("request."), 2)
        self.assertIn("session.regular, adjustment.splits", script)
        self.assertIn("ta.sma(volume[1], volLen)", script)
        self.assertIn("ta.barssince(above and (aligned or surge))", script)
        self.assertIn("barstate.isconfirmed", script)
        self.assertNotIn("strategy.", script)
        self.assertNotIn("모의", script)
        self.assertEqual(script.count("alertcondition("), 4)
        self.assertIn("volMult  = input.float(1.2,", script)
        self.assertIn("volLen   = input.int(20,", script)
        self.assertIn("eventAtOpen == dayAtOpen", script)
        self.assertIn("bool flip = live", script)
        self.assertIn("bool newMark = live", script)
