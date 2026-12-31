"""미국 업종 ETF 관찰 도구의 상태·일자·계산 검증."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.derived.analysis.sector_etf_20261231 import collect as cf, monitor, study


class SectorETFRotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cat, cls.close, cls.flow, cls.tag = cf.read_study()
        cls.book, cls.indiv = study.boards(cls.cat, cls.close)

    def test_representatives_do_not_redefine_holdings(self):
        import watchlist

        c = self.cat
        self.assertEqual(set(c[c.sector != ""].ticker), set(watchlist.ROTATION_SECTORS))
        self.assertEqual(set(c[c.industry != ""].ticker), set(watchlist.ROTATION_INDUSTRIES))
        self.assertTrue(set(c[c.kind == "theme"].key).issubset(watchlist.ROTATION_THEMES))
        self.assertEqual((len(c), len(self.close.loc[cf.START :])), (670, 127))
        self.assertFalse(set(watchlist.ROTATION_SECTORS) & set(watchlist.TICKER_TO_SECTOR))

    def test_leader_waits_and_does_not_backdate(self):
        x = "AAABBABBBAAA"
        r = pd.DataFrame(
            {"A": [1 if v == "A" else 2 for v in x], "B": [2 if v == "A" else 1 for v in x]}
        )
        track = study.path(r, 3)
        self.assertTrue(track.leader.iloc[:2].isna().all())
        self.assertEqual("".join(track.leader.iloc[2:]), "AAAAAABBBA")
        self.assertEqual(list(track.index[track.change]), [8, 11])
        stats = study.switches(track, 1, 11)[0]
        self.assertEqual((stats["gaps"], stats["median"], stats["age"]), (1, 3, 1))
        self.assertEqual(study.switches(track, 9, 11)[0]["gaps"], 0)

    def test_ties_and_gaps(self):
        a = study.ranking(pd.DataFrame({"AA": [1.0, 0], "A": [1 + 1e-15, np.nan]}))
        self.assertEqual(a.A.iloc[0], 1)
        self.assertEqual(a.AA.iloc[1], 1)
        prices = pd.DataFrame({"x": [2, 3, np.nan, 3, 4, 5, 6, 7, 8]})
        five = study.calculate_returns(prices)[5].x
        self.assertTrue(five.iloc[:8].isna().all())
        self.assertAlmostEqual(five.iloc[8], 100 * (8 / 3 - 1))

    def test_causal_history(self):
        for end in ("2026-09-14", "2026-11-30"):
            cut, _ = study.boards(self.cat, self.close.loc[:end])
            for key in study.TITLES:
                for k, series in cut[key]["trails"].items():
                    pd.testing.assert_frame_equal(series, self.book[key]["trails"][k].loc[:end])
                pd.testing.assert_frame_equal(
                    cut[key]["ranks"][20], self.book[key]["ranks"][20].loc[:end]
                )

    def test_known_dates_and_medians(self):
        sector = self.book["sector"]["trails"][20, 3]
        self.assertEqual(
            list(sector.loc[cf.START :].query("change").index),
            [
                "2026-07-15",
                "2026-07-22",
                "2026-08-17",
                "2026-09-02",
                "2026-09-21",
                "2026-10-20",
                "2026-11-09",
                "2026-11-24",
                "2026-12-01",
            ],
        )
        for key, n, m in [("sector", 9, 12), ("industry", 11, 8.5), ("theme", 16, 6)]:
            record = study.switches(self.book[key]["trails"][20, 3], cf.START, cf.SNAPSHOT)[0]
            self.assertEqual((record["changes"], record["gaps"], record["median"]), (n, n - 1, m))
        self.assertEqual(self.book["sector"]["trails"][20, 1].age.iloc[-1], 17)
        self.assertEqual(sector.age.iloc[-1], 21)
        self.assertEqual(self.book["theme"]["ranks"][5].loc["2026-09-14", "cyber"], 1)
        self.assertEqual(self.book["theme"]["ranks"][20].loc["2026-09-14", "cyber"], 13)

    def test_second_price_source(self):
        folder = cf.HERE / "checks" / "price"
        cf.manifest.verify(folder / "inputs_manifest.json")
        y = pd.read_csv(folder / "yahoo.csv", index_col="date")
        alt = study.calculate_returns(y)
        sectors = self.book["sector"]
        path = study.path(study.ranking(alt[20][sorted(sectors["names"])]), 3)
        for key in ("change", "leader"):
            self.assertListEqual(
                path.loc[cf.START :, key].tolist(),
                sectors["trails"][20, 3].loc[cf.START :, key].tolist(),
            )
        last = study.compare(alt).query("date==@cf.SNAPSHOT")
        self.assertEqual(last.streak.tolist(), [53, 53, 61])
        gap = (alt[20] - self.indiv[20][y.columns]).abs().loc[cf.START :]
        self.assertLess(gap.max().max(), 0.022)

    def test_churn_and_latest_pair(self):
        observed = study.churn(study.tops(self.book["sector"]), cf.START, cf.SNAPSHOT, 20)[0]
        self.assertEqual((observed["changed"], observed["n"]), (81, 107))
        z = study.compare(self.indiv)
        self.assertEqual(z.query("date==@cf.SNAPSHOT").streak.tolist(), [53, 53, 61])
        self.assertTrue(z.query("date==@cf.SNAPSHOT").above.all())

    def test_theme_quorum_and_missing_flow(self):
        board = self.book["theme"]
        self.assertTrue(board["ranks"][20].isna().equals(board["nums"][20].lt(3)))
        self.assertEqual(board["winners"][20].cyber.iloc[-1], 9)
        self.assertEqual(board["winners"][20].semis.iloc[-1], 1)
        gap = self.flow.query("key=='ev' and window=='1M'").iloc[0]
        self.assertTrue(pd.isna(gap.usd))
        self.assertTrue((self.flow.usd == 0).any())
        self.assertTrue(
            cf.flow_data(
                {"asOf": "2026-12-31"}, {"asOf": "2026-12-31"}, self.cat, cf.SNAPSHOT
            ).empty
        )

    def test_missing_core_price_prevents_partial_ranking(self):
        p = self.close.copy()
        p.loc[cf.SNAPSHOT, "XLB"] = np.nan
        with self.assertRaises(ValueError):
            cf.validate(self.cat, p, self.flow, cf.SNAPSHOT)

    def test_no_future_return_in_payload(self):
        d = monitor.payload(self.cat, self.close, self.flow, self.tag, [])
        self.assertEqual(d["days"][0], cf.START)
        self.assertEqual(len(d["prices"]), len(d["days"]) + 60)
        signals = d["panels"]["theme"]["series"]["cyber"]
        self.assertEqual((signals["p20"][-1], signals["n20"][-1], signals["b20"][-1]), (1, 9, 9))
        self.assertNotIn(
            "</script><script>alert", monitor.render({"x": "</script><script>alert(1)"})
        )

    def test_failed_update_does_not_erase_last_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "monitor.html"
            path.write_bytes(b"last complete")
            with (
                patch.object(cf, "download", side_effect=ValueError("incomplete")),
                self.assertRaises(ValueError),
            ):
                monitor.update(path)
            self.assertEqual(path.read_bytes(), b"last complete")

    def test_close_and_early_close_guard(self):
        self.assertEqual(cf.sa.timing("2026-12-24 13:19:00-05:00")["decision"], "2026-12-23")
        self.assertEqual(cf.sa.timing("2026-12-24 13:20:00-05:00")["decision"], "2026-12-24")
        self.assertEqual(cf.sa.timing("2026-12-31 15:59:00-05:00")["decision"], "2026-12-30")


if __name__ == "__main__":
    unittest.main()
