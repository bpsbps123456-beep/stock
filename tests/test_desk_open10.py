"""Small deterministic checks for the opening-window desk study. No data downloads."""

from __future__ import annotations

from contextlib import ExitStack
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / "data" / "derived" / "analysis" / "desk_open10_20261214"


class DeskOpeningWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The historical research code uses sibling imports. Keep those isolated.
        with ExitStack() as context:
            context.enter_context(patch.object(sys, "path", [str(SOURCE), *sys.path]))
            context.enter_context(patch.dict(os.environ))
            context.enter_context(patch.dict(sys.modules))
            context.enter_context(patch.object(sys, "dont_write_bytecode", True))
            for name, module in list(sys.modules.items()):
                filename = getattr(module, "__file__", None)
                if filename and Path(filename).is_relative_to(SOURCE.parent):
                    sys.modules.pop(name, None)
            import capture31
            import signals31
            import ledger31
            import study31
            import speed31

            cls.speed = speed31

            cls.cap, cls.sig, cls.ledger, cls.study = capture31, signals31, ledger31, study31
            cls.addClassCleanup(context.pop_all().close)

    def test_predeclared_grid_and_score(self):
        self.assertEqual(len(self.ledger.TESTS), 144)
        self.assertEqual(len(self.ledger.GRID), 153)
        rows = [
            dict(name=k, score=v)
            for k, v in [
                ("cash_100", 9.0),
                ("time_50", 0.92),
                ("now", 0.095),
                ("Op100_100", 0.10),
                ("Op100_25", 0.096),
            ]
        ]
        self.assertEqual(self.study.pick(rows), "now")
        rows[2]["score"] = 0.09
        self.assertEqual(self.study.pick(rows), "Op100_25")

    def test_minute_vs_regular_print(self):
        def good(*codes, reg=True):
            return self.cap.qualifies(dict(c=codes, z="C", p=100, s=1), reg)

        self.assertFalse(good("@", "T"))
        self.assertTrue(good("@", "T", reg=False))
        self.assertFalse(good("@", "O", "I"))
        self.assertTrue(good("@", "O", "X"))
        self.assertFalse(good("4"))

    def test_sixty_second_window_and_duplicate_timestamp(self):
        # A quote at the lower boundary is visible. One nanosecond later it rolls off.
        s = self.sig.NS
        t = np.array([0, 0, 2 * s, 60 * s, 60 * s + 1, 121 * s])
        px = np.array([101, 104, 99, 97, 98, 110]) * 10_000
        got = self.speed.previous_minute(t, px)
        np.testing.assert_array_equal(got, [0, 0, 104, 104, 99, 0])

    def test_order_delay_cent_and_cutoff(self):
        s = self.sig
        times = np.array([1, 4, 5, 599, 600]) * s.NS
        asks = np.array([980000, 990000, 989901, 989900, 980000])
        x = s.first_hit(times, asks, 9900, 4 * s.NS)
        self.assertEqual(x["ns"], 599 * s.NS)
        self.assertEqual(x["limit"], 99.0)
        self.assertFalse(x["slow5"])
        self.assertIsNone(s.first_hit(times, asks, 9900, 599 * s.NS + 1))

    def test_first_poll_does_not_retry(self):
        s = self.sig
        times = np.array([5, 10, 11, 20]) * s.NS
        asks = np.array([989900, 990100, 989900, 990000])
        x = s.first_hit(times, asks, 9900, 4 * s.NS)
        self.assertEqual((x["slow5"], x["slow15"]), (0, 1))

    def test_high_is_known_strictly_before_and_after_regular_open(self):
        s = self.sig
        q = s.unpack(
            np.array(
                [
                    [0, 1500000, 1500100],
                    [4, 1000000, 1000100],
                    [4, 985000, 985100],
                    [5, 1000000, 999000],
                    [6, 980000, 980100],
                    [7, 1100000, 1100100],
                ]
            )
        )
        _, t, ask, levels = next(r for r in s.barriers(q, 3, 100, 102, 0.03) if r[0] == "Hp100")
        self.assertEqual(levels.tolist(), [0, 0, 9900, 9900])
        self.assertEqual(s.first_hit(t, ask, levels, 3)["ns"], 6)

    def test_fixed_budget_and_old_shares(self):
        replace = self.ledger.replacement
        self.assertEqual(replace(2.0, 100.0, 200.0, 100.0, 1.0, 0.0), (2.0, 100.0, 200.0))
        self.assertEqual(replace(0.0, 0.0, 100.0, 100.0, 1.0, 0.0), (0.0, 0.0, 100.0))
        shares, basis, free = replace(3.0, 105.0, 200.0, 100.0, 0.5, 95.0)
        self.assertAlmostEqual(shares, 3.0 + 1.0 + 100.0 / 95)
        self.assertAlmostEqual(shares * basis, 3 * 105 + 200)
        self.assertEqual(free, 0.0)

    def _account(self, level, **kw):
        arr = np.ones((4, 1))
        p = SimpleNamespace(
            july=1,
            t=4,
            off=[False, True, True, True],
            op=arr * 100,
            cl=arr * 100,
            scale=arr,
            fx_ret=np.zeros(4),
            terminal={},
        )
        # One entry on day 1. No new roster on days 2 or 3.
        win = {(i, 0, 15): SimpleNamespace(high=level, confirmed=100.0) for i in range(1, 4)}
        x = SimpleNamespace(risk=arr * 0.03)
        e = SimpleNamespace(plan=lambda *_: {1: {0: 1.0}}, tape=win, select=SimpleNamespace(x=x))
        tape = SimpleNamespace(p=p, env=e, price=lambda *_: (0.0, -1.0))
        return self.ledger.play(tape, audit=True, **kw)

    def test_no_fallback_and_no_next_day_refill(self):
        for name, left in (("Op100_100", 0.0), ("Op100_50", 0.5), ("now", 1.0)):
            z = self._account(101.0, name=name)
            np.testing.assert_allclose(z.exposure[1:], [left] * 3)
            np.testing.assert_allclose(z.turn, [0.0, left, 0.0, 0.0])
            self.assertEqual(len(z.orders), 1)
            self.assertEqual(sum(z.bought), 0)

    def test_no_rebuy_after_profit_or_change_in_mode(self):
        w = self._account(103.01, name="Op100_50", schedule={2: "now"})
        self.assertEqual(sum(w.exits), 1)
        self.assertAlmostEqual(w.usd[1], 0.015)
        self.assertEqual(w.count[2:].tolist(), [0.0, 0.0])
        self.assertEqual(sum(self._account(103.0, name="now").exits), 0)
        self.assertEqual(sum(self._account(103.01, name="now", strict=True).exits), 0)


if __name__ == "__main__":
    unittest.main()
