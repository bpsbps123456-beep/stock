"""이전 주도 업종의 상대강도 신고가 연구. 시점과 집계 단위를 독립 대조한다."""

import json
import unittest
import numpy as np
import pandas as pd

from data.derived.analysis.sector_etf_20261231.relative_high import (
    analyze as a,
    diagnostic as diag,
    page,
)


class RelativeHighTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tag, cls.cat, cls.px, cls.alt, cls.old = a.load()
        cls.book, cls.df = a.make_data(cls.cat, cls.px)
        cls.stats = a.aggregate(cls.df)
        cls.info = diag.compute(cls.book, cls.px, cls.df)
        cls.t = cls.df[(cls.df.panel == "theme") & (cls.df["sample"] == "screen")]

    def test_same_cohort_and_last_bar(self):
        a.check_prior(self.df, self.old)
        self.assertEqual((len(self.px.loc[a.START :]), self.px.index[-1]), (128, "2026-12-31"))
        self.assertEqual((len(self.t), self.t.day.nunique(), self.t.led.count()), (24, 22, 23))
        self.assertEqual(self.t.led.sum(), 3)
        self.assertEqual(self.t.loc[self.t.led == 1, "return_day"].nunique(), 2)
        self.assertEqual(self.t.loc[self.t.led.isna(), "day"].tolist(), ["2026-12-16"])

    def test_breakout_is_strict_and_excludes_current_day(self):
        series = pd.Series([12.0] + [10.0] * 19 + [12.0, 12.5, 13.0])
        gaps = a.above(series)
        self.assertTrue(gaps[:20].isna().all())
        self.assertEqual(gaps.iloc[20], 0)
        self.assertAlmostEqual(gaps.iloc[21], 100 * (12.5 / 12 - 1))
        series.iloc[4] = np.nan
        self.assertTrue(a.above(series).iloc[21:].isna().all())

    def test_hold_above_original_high_not_three_records(self):
        p = np.array([10] * 20 + [12, 11, 10.5, 10, 13, 10.5])
        q = np.ones(26)
        flags = [False] * 6
        self.assertEqual(
            a.decisions(p, q, flags, 5), dict(start=0, price=0, ratio=0, both=0, hold=2)
        )
        self.assertNotIn("hold", a.decisions(p, q, flags, 1))
        p[21] = 10
        self.assertNotIn("hold", a.decisions(p, q, flags, 5))
        flags[2] = True
        self.assertNotIn("hold", a.decisions(p, q, flags, 5))

    def test_same_day_confirmation_is_not_an_advance_alert(self):
        p = np.array([10] * 21 + [13] * 5)
        q = np.ones(26)
        self.assertEqual(
            a.decisions(p, q, [False, True, False, False, False, False], 5), {"start": 0}
        )
        q[20:] = 0.7
        hit = a.decisions(p, q, [False] * 6, 5)
        self.assertEqual((hit["price"], hit["ratio"], hit["both"]), (1, 0, 1))

    def test_decisions_are_independent_of_future(self):
        truncated = self.px.loc[:"2026-12-17"]
        _, df = a.make_data(self.cat, truncated)
        seen = ["panel", "sample", "day", "id", "base", "last_lead", "p0", "rs0"]
        existing = self.df[self.df.day <= truncated.index[-1]].reset_index(drop=True)
        pd.testing.assert_frame_equal(existing[seen], df[seen])
        for rule in a.RULES:
            x = rule + "_seen"
            want = existing[x].fillna("")
            self.assertListEqual(
                want.where(want <= truncated.index[-1], "").tolist(), df[x].fillna("").tolist()
            )
        semi = df[(df.day == "2026-12-16") & (df.id == "semis")].iloc[0]
        self.assertEqual(semi.price_seen, "2026-12-17")
        self.assertTrue(pd.isna(semi.led) and pd.isna(semi.price_r5))
        self.assertLess(semi.price_rs_gap, 0)

    def test_independent_highs_and_each_forward_observation(self):
        ix = self.px.index
        for v in self.df.itertuples(index=False):
            board = self.book[v.panel]
            i = ix.get_loc(v.day)
            lv = board["level"]
            trace = board["trails"][20, 3].leader
            end = min(len(ix), i + (6 if v.sample == "screen" else 1))
            flags = {"start": i}
            for j in range(i, end):
                if trace.iat[j] == v.id:
                    break
                # 독립 판정. 오늘/과거의 가격 배수를 전날부터 20일 각각 비교한다.
                t = lv[v.id].iat[j] / lv[v.id].iloc[j - 20 : j]
                u = lv[v.base].iat[j] / lv[v.base].iloc[j - 20 : j]
                yes = (t > 1).all()
                rs = (t > u).all()
                if yes:
                    flags.setdefault("price", j)
                if rs:
                    flags.setdefault("ratio", j)
                if yes and rs:
                    flags.setdefault("both", j)
            for rule in ("start", "price", "ratio", "both"):
                when = getattr(v, rule + "_seen")
                self.assertEqual(pd.notna(when), rule in flags)
                if rule not in flags:
                    continue
                self.assertEqual(when, ix[flags[rule]])
                if flags[rule] + 5 >= len(ix):
                    self.assertTrue(pd.isna(getattr(v, rule + "_r5")))
                    continue
                for key, metric in ((v.id, "r5"), (v.base, "base5")):
                    prices = self.px.loc[when : ix[flags[rule] + 5], board["members"][key]].dropna(
                        axis=1
                    )
                    value = (prices.iloc[-1] / prices.iloc[0] - 1).median() * 100
                    self.assertAlmostEqual(value, getattr(v, rule + "_" + metric))

    def test_denominators_and_lead_dates(self):
        q = self.stats.query(
            "panel=='theme' & sample=='screen' & period=='7월 이후' & method=='watch'"
        ).set_index("rule")
        self.assertEqual((q.at["price", "n5"], q.at["price", "n20"]), (12, 11))
        self.assertEqual((q.at["price", "true20"], q.at["price", "distinct_return_days"]), (2, 1))
        self.assertEqual((q.at["both", "n20"], q.at["both", "miss20"]), (0, 3))
        self.assertTrue(pd.isna(q.at["both", "avg_gap5"]))
        f = self.info["wait"].query("panel=='theme' & ref=='fixed'").set_index("day")
        self.assertEqual(f.at["2026-10-02", "ratio_lead"], -5)
        self.assertEqual(f.at["2026-11-18", "both_result"], "same")
        self.assertEqual(f.at["2026-12-16", "both_result"], "pending")

    def test_actual_recoveries_count_each_date_once(self):
        reco = self.info["recoveries"].query("panel=='theme'")
        daily = self.info["observations"].query("panel=='theme'")
        self.assertEqual((len(reco), reco.day.nunique()), (7, 7))
        for row in reco.itertuples():
            sel = daily.loc[
                (daily.id == row.id) & daily.day.between(row.start5, row.day, inclusive="left")
            ]
            self.assertEqual(row.both_early, ",".join(sel.loc[sel.both, "day"]))
        self.assertEqual(reco.both_early.ne("").sum(), 2)
        self.assertTrue(daily.loc[daily.both & (daily.led5 == 1), "top"].all())
        self.assertEqual(int((daily.both & (daily.led5 == 1)).sum()), 2)

    def test_first_day_of_top_and_unselected_pair_events(self):
        daily = self.info["observations"]
        for row in daily[daily.top].itertuples(index=False):
            rank = self.book[row.panel]["ranks"][20][row.id]
            i = rank.index.get_loc(row.day)
            self.assertEqual(row.new_top, rank.iat[i - 1] != 1)
            if pd.notna(row.confirmed):
                self.assertTrue(row.new_top)
                self.assertEqual(row.confirmed, int(rank.iloc[i : i + 3].eq(1).all()))
        sm = (
            self.info["opportunities"].query("panel=='theme' & kind=='new_top'").set_index("period")
        )
        self.assertEqual((sm.at["7월 이후", "alerts"], sm.at["7월 이후", "confirmed"]), (11, 7))
        pairs = self.info["pair_first"]
        for key, g in pairs.groupby("id"):
            p = self.px[key]
            expected = []
            for i in range(21, len(p)):
                if p.iat[i] <= max(p.iloc[i - 20 : i]) or p.iat[i - 1] > max(
                    p.iloc[i - 21 : i - 1]
                ):
                    continue
                if not expected or i - expected[-1] >= 5:
                    expected.append(i)
            self.assertEqual(
                g.day.tolist(), [p.index[i] for i in expected if p.index[i] >= a.START]
            )
            for row in g.itertuples():
                prices = self.alt.loc[: row.day]
                ratio = (prices[key] / prices[row.base]).tail(21)
                self.assertEqual(row.both, ratio.iloc[-1] > max(ratio.iloc[:-1]))
                if row.end5:
                    self.assertAlmostEqual(row.r5, 100 * (p.at[row.end5] / p.at[row.day] - 1))
                else:
                    self.assertTrue(pd.isna(row.up_win))

    def test_all_signal_days_and_no_late_training(self):
        src = self.df[self.df["sample"] == "all"]
        for row in src.itertuples():
            self.assertGreater(row.p0, 0)
            lv = self.book[row.panel]["level"][row.id]
            self.assertLessEqual(a.above(lv).at[lv.index[lv.index.get_loc(row.day) - 1]], 0)
        for _, g in src.groupby(["panel", "id"]):
            self.assertTrue((np.diff(self.px.index.get_indexer(g.day)) >= 5).all())
        first = a.walk(self.df)
        d = self.df.copy()
        d.loc[d.complete5 >= "2026-11-01", "price_success"] = 1
        second = a.walk(d)
        pd.testing.assert_frame_equal(
            first[first.month <= 11][["month", "fit_both_good", "fit_price_good", "chosen"]],
            second[second.month <= 11][["month", "fit_both_good", "fit_price_good", "chosen"]],
        )
        self.assertTrue((first.train_end < first.start).all())
        self.assertTrue((first.included + first.avoided_bad + first.lost_good == first.test).all())

    def test_real_pair_two_directions_alternate_prices(self):
        t = a.pair(self.px, self.alt)
        for row in t.itertuples():
            s = self.alt.loc[: row.date, [row.first, row.second]].tail(21)
            p = s.iloc[:, 0]
            r = p / s.iloc[:, 1]
            self.assertEqual(row.gap > 0, p.iloc[-1] > p.iloc[:-1].max())
            self.assertEqual(row.rs_gap > 0, r.iloc[-1] > r.iloc[:-1].max())
        sel = t.query("date=='2026-12-17' & first=='SOXX'").iloc[0]
        self.assertAlmostEqual(sel.rs_gap, -9.714, places=3)
        self.assertAlmostEqual(sel.next5, -4.7184, places=4)

    def test_review_data_by_session(self):
        records = page.records(self.tag, self.px, self.book, {"events": self.df})
        html = (a.HERE / "review.html").read_text(encoding="utf-8")
        src = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
        self.assertEqual(records, json.loads(src))
        self.assertEqual(len(records["cases"]), 52)
        for c in records["cases"]:
            i = self.px.index.get_loc(c["day"])
            self.assertEqual(c["dates"], self.px.index[i - 20 : i + 21].tolist())
            self.assertEqual(len(c["result"]), len(c["dates"]) - 20)
            for j, ob in enumerate(c["result"]):
                self.assertEqual(ob["date"], c["dates"][20 + j])
                if i + j + 5 < len(self.px):
                    self.assertEqual(ob["until"], self.px.index[i + j + 5])
                else:
                    self.assertNotIn("a", ob)
                    self.assertNotIn("b", ob)
            if c["kind"] == "pair":
                self.assertAlmostEqual(c["result"][0]["a"], (c["p"][25] / c["p"][20] - 1) * 100)
                continue
            if c["kind"] == "both":
                self.assertEqual(c["end"], c["dates"][25])
                self.assertTrue(all(c[name][20] > max(c[name][:20]) for name in ("p", "r")))
                continue
            z = self.df[
                (self.df.panel == "theme")
                & (self.df["sample"] == c["kind"])
                & (self.df.name == c["num"])
                & (self.df.day == c["day"])
            ]
            self.assertEqual(len(z), 1)
            v = z.iloc[0]
            for key, ref in (("p", v.p0), ("r", v.rs0)):
                self.assertAlmostEqual(100 * (c[key][20] / max(c[key][:20]) - 1), ref)
            self.assertEqual((c["end"], c["ret"]), (v.complete20, v.return_day))
            if pd.notna(v.price_seen):
                p = c["result"][int(v.price_delay)]
                self.assertEqual(p["date"], v.price_seen)
                self.assertAlmostEqual(p["a"] - p["b"], v.price_gap5)
