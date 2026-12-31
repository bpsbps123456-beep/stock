"""옛 주도 업종의 재등장과 사후 관찰 기간을 분리해 검증한다."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from data.derived.analysis.sector_etf_20261231 import study
from data.derived.analysis.sector_etf_20261231.rebound import analyze
from gbrc import manifest


class ReboundTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        local = Path(analyze.HERE)
        manifest.verify(local / "inputs_manifest.json")
        cls.cat = pd.read_csv(local.parent / "catalog.csv", keep_default_na=False)
        cls.close = pd.read_csv(
            local.parent / "closes.csv", index_col="date", float_precision="round_trip"
        )
        cls.book, cls.returns = study.boards(cls.cat, cls.close)
        cls.rows = analyze.events(cls.book, cls.returns, cls.close)

    def test_first_only_no_trailing_move_no_follow_up_inside_five(self):
        ix = pd.bdate_range("2026-04-15", periods=90).strftime("%Y-%m-%d")
        r5 = pd.DataFrame(1.0, index=ix, columns=["X"])
        rank5 = pd.DataFrame(4.0, index=ix, columns=["X"])
        rank5.iloc[[60, 61, 63, 65, 66, 68, 71, 72, 74, 75, 80, 85]] = 3
        rank20 = pd.DataFrame(4.0, index=ix, columns=["X"])
        rank20.iloc[71:73] = 3
        r5.iloc[74:76] = -1
        spy = pd.Series(0.0, index=ix)
        spy.iloc[80] = 1
        lead = pd.DataFrame({"leader": "Y"}, index=ix)
        lead.iloc[[0, 85]] = "X"
        board = {"returns": {5: r5}, "ranks": {5: rank5, 20: rank20}, "trails": {(20, 3): lead}}
        self.assertEqual(
            list(analyze.starts(board, spy)), [(60, "X", "Y", ix[0]), (65, "X", "Y", "")]
        )

    def test_freeze_signal_and_original_reference_on_close(self):
        before = self.close.loc[:"2026-12-16"]
        book, daily = study.boards(self.cat, before)
        earlier = analyze.events(book, daily, before)
        signals = list(earlier.columns[: earlier.columns.get_loc("end5")])
        pd.testing.assert_frame_equal(
            earlier[signals].reset_index(drop=True),
            self.rows.loc[self.rows.date <= before.index[-1], signals].reset_index(drop=True),
        )
        event = earlier.query("date=='2026-12-16' and id=='semis'").iloc[0]
        self.assertEqual(event.leader, "cyber")
        self.assertTrue(pd.isna(event.fwd5) and pd.isna(event.led20))
        final = self.rows.query("date=='2026-12-16' and id=='semis'").iloc[0]
        self.assertEqual(final.end5, "2026-12-23")
        self.assertTrue(pd.isna(final.led20))
        self.assertGreater(final.fwd5, 0)
        self.assertLess(final["diff"], 0)
        self.assertEqual(final.fell_behind, 0)

    def test_all_forward_medians_and_complete_windows(self):
        ix = self.close.index
        for row in self.rows.itertuples(index=False):
            b = self.book[row.panel]
            i = ix.get_loc(row.date)
            self.assertEqual(pd.notna(row.end5), i + 5 < len(ix))
            self.assertEqual(pd.notna(row.end20), i + 20 < len(ix))
            if pd.notna(row.end5):
                for key, expected in [(row.id, row.fwd5), (row.leader, row.leader_fwd5)]:
                    block = self.close.loc[row.date : row.end5, b["members"][key]].dropna(axis=1)
                    self.assertEqual(len(block), 6)
                    raw = (block.iloc[-1] / block.iloc[0] - 1) * 100
                    self.assertAlmostEqual(expected, np.median(raw))
            if pd.notna(row.end20):
                r = b["ranks"][20].loc[: row.end20, row.id]
                lead = r.eq(1).rolling(3).sum().eq(3).iloc[-20:]
                self.assertEqual(bool(row.led20), bool(lead.any()))

    def test_date_limits_are_checked_separately(self):
        t = self.rows.query("panel=='theme' and former")
        a = analyze.summary(t, "2026-12-01", "2026-12-22")
        b = analyze.summary(t, "2026-12-01", "2026-12-23")
        self.assertEqual((a["signals"], a["n5"], a["n20"]), (1, 0, 0))
        self.assertEqual((b["signals"], b["n5"], b["n20"]), (1, 1, 0))
