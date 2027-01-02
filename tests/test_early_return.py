"""ETF 주도권 후속 검증. 재현 입력, 관찰일, 중복, 구간 경계와 가격 경로."""

import json
import unittest

import numpy as np
import pandas as pd
from data.derived.analysis.sector_etf_20261231.early_return.flow import compare as money

from data.derived.analysis.sector_etf_20261231.early_return import audit, engine as e, research as r


def read(stem):
    return pd.read_csv(e.HERE / (stem + ".csv"), low_memory=False)


class ReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tag, cls.cat, cls.px, cls.op, cls.turn = e.load()
        cls.ix = cls.px.index
        cls.books, cls.ind = e.study.boards(cls.cat, cls.px)
        cls.b = cls.books["theme"]
        cls.fields = e.day_fields(cls.px, cls.turn, cls.ind)
        cls.frame = e.signals("theme", cls.b, cls.px, cls.ind, cls.fields)
        cls.a = e.select(cls.frame, cls.ix, e.RULES)
        cls.daily = read("daily")
        cls.saved = read("alerts")
        cls.cases = read("audit_events")
        cls.first = cls.cases.query("panel=='theme' and sample=='first'")
        cls.main = cls.saved.query("panel=='theme' and old and rule=='main'")

    def test_inputs(self):
        self.assertEqual(self.tag, "c7890b728963")
        self.assertEqual(len(json.loads(e.src.META.read_text(encoding="utf-8"))["files"]), 11)
        self.assertEqual(len(self.ix[self.ix >= e.START]), 128)
        self.assertEqual(self.ix[-1], e.END)
        self.assertEqual(self.op.count().sum(), 74150)
        self.assertEqual(self.turn.count().sum(), 74115)
        self.assertTrue((self.op.isna() | self.px.notna()).all().all())

    def test_reproduce_prior_cases(self):
        e.reconcile(self.daily, read("actual"))
        self.assertEqual(len(read("rebounds").query("panel=='theme'")), 24)
        self.assertEqual(len(self.first.query("pool=='former'")), 11)
        self.assertEqual(len(read("actual").query("panel=='theme'")), 7)

    def test_future_is_not_needed_for_signals_or_selection(self):
        cut = "2026-09-30"
        x = self.px.loc[:cut]
        books, ind = e.study.boards(self.cat, x)
        f = e.day_fields(x, self.turn.loc[:cut], ind)
        before = e.signals("theme", books["theme"], x, ind, f)
        pd.testing.assert_frame_equal(before, self.frame[self.frame.day <= cut])
        brief = e.select(before, x.index, e.RULES)
        pd.testing.assert_frame_equal(brief, self.a[self.a.day <= cut].reset_index(drop=True))
        self.assertFalse(
            set(["reach", "sustained", "joint", "end5", "kept", "future"]) & set(brief.columns)
        )

    def test_virtual_rank_with_frozen_eligible_members(self):
        # F+1, F+2, F+5의 가격을 고정한 수익률을 원 종가로 직접 대조한다.
        for d in self.first.day.tolist() + ["2026-11-23", "2026-12-17"]:
            i = self.ix.get_loc(d)
            price = self.px.iloc[i - 20 : i + 1]
            ready = price.notna().all()
            grouped = self.cat.query("kind=='theme'").set_index("ticker").key
            rows = self.frame[self.frame.day == d].set_index("id")
            for j in (1, 2, 5):
                ret = ((price.iloc[-1] / price.iloc[j] - 1) * 100).where(ready)
                group = ret.reindex(grouped.index).groupby(grouped)
                numbers = group.median().where(group.count() >= 3).round(10)
                rank = numbers.rank(ascending=False, method="first")
                np.testing.assert_equal(
                    rows["project" + str(j)].to_numpy(), rank.loc[rows.index].to_numpy()
                )

    def test_confirmation_uses_raw_dates_and_no_lookahead(self):
        for obs in self.first.itertuples():
            i = self.ix.get_loc(obs.day)
            actual = self.b["ranks"][20][obs.id].iloc[i : i + 3]
            self.assertEqual(obs.kept, int(actual.eq(1).all()))
            self.assertEqual(obs.flat_confirm, min(obs.margin1, obs.margin2) > 0)
        old = self.first[self.first.pool == "former"]
        self.assertEqual((old.flat_confirm.sum(), old.kept.sum()), (9, 7))
        self.assertEqual(old.query("day>='2026-10-01' and flat_confirm and kept==1").shape[0], 6)

    def test_beta_and_lagged_turnover(self):
        i = self.ix.get_loc("2026-12-17")
        for key in ["CIBR", "SOXX"]:
            returns = (
                self.px[[key, "SPY"]].iloc[i - 70 : i - 9].pct_change(fill_method=None).dropna()
            )
            self.assertEqual(len(returns), 60)
            slope = np.polyfit(returns.SPY, returns[key], 1)[0]
            self.assertAlmostEqual(self.fields["beta"].iloc[i][key], slope, places=9)
            level = self.turn[key]
            ratio = level.iloc[i - 5 : i].mean() / level.iloc[i - 25 : i - 5].mean()
            self.assertAlmostEqual(ratio, self.fields["volume_ratio"].iloc[i][key], places=9)
        d = self.frame.query("day=='2026-12-17' & id=='semis'").iloc[0]
        self.assertEqual((d["rank"], d.rank5, d.project5), (12, 2, 7))
        self.assertAlmostEqual(
            d.old_roll + d.recent + d.composition,
            d.r20past - self.b["returns"][20].iloc[i - 5]["semis"],
        )

    def test_max_day_exclusion_synchronizes_spy(self):
        x = pd.DataFrame({"a": [-3, 4, 1, 4, 2], "b": [2, 3, 4, 5, np.nan]})
        other = pd.Series([1, 2, 3, 4, 5])
        y, m, top = e.days_ex_best(x, other)
        self.assertAlmostEqual(y.a.iloc[-1], (0.97 * 1.01 * 1.04 * 1.02 - 1) * 100)
        self.assertAlmostEqual(m.a.iloc[-1], (1.01 * 1.03 * 1.04 * 1.05 - 1) * 100)
        self.assertTrue(np.isnan(top.b.iloc[-1]))
        self.assertEqual(top.a.iloc[-1], 4)

    def test_repeated_signals(self):
        for _, g in self.saved.groupby(["panel", "rule", "pool", "id"]):
            self.assertTrue((np.diff(self.ix.get_indexer(g.day)) > 12).all())
        frame = self.frame[self.frame.id == "cyber"].iloc[:34].copy()
        frame["scope"] = True
        frame["main"] = True
        frame["pool"] = "former"
        ix = pd.Index(frame.day)
        sig = e.select(frame, ix, ["main"])
        self.assertEqual(ix.get_indexer(sig.day).tolist(), [0, 13, 26])
        frame["main"] = False
        self.assertTrue(e.select(frame, ix, ["main"]).empty)

    def test_first_day_endpoints_and_delayed_confirmation(self):
        for obs in self.first.itertuples():
            i = self.ix.get_loc(obs.day)
            tickers = self.b["members"][obs.id]
            fixed = self.px[tickers].iloc[i - 20 : i + 1].notna().all()
            for name, left, right, source in [
                ("after5", 3, 8, self.px),
                ("after_open", 3, 8, self.op),
                ("late10", 6, 16, self.px),
                ("late_open", 6, 16, self.op),
                ("future", 1, 11, self.px),
            ]:
                reported = getattr(obs, name)
                if i + right >= len(self.ix):
                    self.assertTrue(np.isnan(reported))
                    continue
                x = source[tickers].iloc[i + left : i + right + 1]
                values = 100 * (x.iloc[-1] / x.iloc[0] - 1)
                self.assertAlmostEqual(values[fixed & x.notna().all()].median(), reported, places=6)
        row = self.first.query("day=='2026-12-22'").iloc[0]
        self.assertEqual((row.end5, row.end6), ("2026-12-30", "2026-12-31"))
        self.assertTrue(np.isnan(row.late10))
        self.assertEqual(row.sign, "positive")

    def test_base_price_and_rank_are_distinct_targets(self):
        alerts = self.main[self.main.end12.notna()]
        self.assertEqual(
            (len(alerts), alerts.reach.sum(), alerts.sustained.sum(), alerts.joint.sum()),
            (8, 3, 2, 2),
        )
        self.assertEqual(set(alerts[alerts.joint == 1].id), {"cyber"})
        self.assertTrue((alerts["rank"] > 1).all())
        for obs in alerts.itertuples():
            i = self.ix.get_loc(obs.day)
            raw = self.b["trails"][20, 3].raw
            dates = [t for t in range(i + 1, i + 11) if raw.iloc[t : t + 3].eq(obs.id).all()]
            self.assertEqual(bool(dates), bool(obs.reach))
            if dates:
                self.assertEqual(obs.first_day, self.ix[dates[0]])
                self.assertEqual(obs.recovery, self.ix[dates[0] + 2])
            self.assertEqual(obs.sustained, obs.future > max(0, obs.spy10, obs.med10))

    def test_repeated_control_is_separate(self):
        h = self.main[self.main.end12.notna()]
        self.assertEqual(h.query("id!=paired_id").day.tolist(), ["2026-09-28"])
        self.assertEqual((h.paired_reach.sum(), h.paired_recovery.nunique()), (4, 3))
        rows = audit.blocks(self.saved, self.daily, self.ix).query(
            "panel=='theme' and end12==end12"
        )
        self.assertEqual((rows.control_reach.sum(), rows.control_recovery.nunique()), (3, 3))
        self.assertEqual(rows.control_joint.sum(), 3)
        self.assertAlmostEqual(rows.control_excess.mean(), 0.348542, places=5)
        for _, g in rows.groupby("control_id"):
            self.assertTrue((np.diff(self.ix.get_indexer(g.day)) > 12).all())

    def test_mature_vs_pending(self):
        cases = read("hits").query("panel=='theme' and rule=='main' and alert==alert")
        self.assertEqual((len(cases), cases.mature.sum(), cases.attributed.sum()), (4, 3, 3))
        self.assertEqual(cases[~cases.mature].day.tolist(), ["2026-12-24"])
        self.assertEqual(len(self.main), 9)
        self.assertEqual(self.main.joint.isna().sum(), 1)
        self.assertEqual(self.main.dropna(subset="joint").query("day>='2026-10-01'").shape[0], 3)

    def test_month_choice_respects_completion(self):
        months = read("walk").query("policy=='rolling'")
        for m in months.itertuples():
            live = self.saved[(self.saved.old) & (self.saved.panel == m.panel)]
            train = live[live.day.ge(m.from_day) & live.end12.lt(m.first_day)]
            scores = {}
            for method in e.CHOICES:
                h = train[train.rule == method]
                self.assertEqual(getattr(m, "train_" + method), len(h))
                self.assertEqual(getattr(m, "good_" + method), h.joint.sum())
                if len(h) >= 3:
                    scores[method] = h.joint.mean()
            self.assertEqual(m.chosen, max(scores, key=scores.get) if scores else "base")
        self.assertEqual(months[months.panel == "theme"].chosen.tolist(), ["base"] * 4)

    def test_block_sampling(self):
        draws = r.draw_dates(116)
        self.assertEqual(draws.shape, (5000, 116))
        self.assertTrue((np.diff(draws[:, :12], axis=1) % 116 == 1).all())
        x = read("intervals").query("rule=='main' & period=='7월 이후' & field=='joint'").iloc[0]
        self.assertEqual(x.valid + x["empty"], 5000)
        self.assertEqual(x["empty"], 5)
        self.assertEqual((x.observed, x.lo, x.hi), (0.25, 0, 0.75))

    def test_case_audit_and_censored_returns(self):
        h = self.first[self.first.pool == "former"]
        score = h.query("kept==1 and after5==after5")
        self.assertEqual(
            (len(score), score.strong_after5.sum(), score.strong_after_open.sum()), (6, 0, 0)
        )
        recent = self.cases.query("panel=='theme' & sample=='rebound'")
        self.assertEqual(len(recent), 24)
        for side, n, beat in [(1, 8, 2), (0, 16, 4)]:
            part = recent[recent.beat_day1 == side]
            self.assertEqual((len(part), part.beat_rest4.sum()), (n, beat))
        row = recent.query("day=='2026-12-16'").iloc[0]
        self.assertAlmostEqual(row.day1, 8.241, places=3)
        self.assertAlmostEqual(row.rest4, -3.658, places=3)
        self.assertTrue(pd.isna(row.late10))
        mature = self.first.dropna(subset=["late10"])
        self.assertEqual(
            mature.groupby("sign").strong_late10.sum().to_dict(),
            {"nonpositive": 9, "positive": 4, "missing": 1},
        )

    def test_different_membership_does_not_change_direction(self):
        h = self.cases.query("panel=='theme'").dropna(
            subset=["fixed5", "fixed_base5", "r5", "base5"]
        )
        self.assertEqual(len(h), 55)
        win = (h.fixed5 > 0) & (h.fixed5 > h.fixed_base5)
        lose = (h.fixed5 < 0) & (h.fixed5 < h.fixed_base5)
        self.assertTrue(h.up5.eq(win).all())
        self.assertTrue(h.fade.eq(lose).all())
        main = h.query("sample=='rebound'")
        self.assertEqual(int(((main.r5 - main.fixed5).abs() > 1e-6).sum()), 3)

    def test_case_view_uses_only_frozen_prices(self):
        html = (e.HERE / "review.html").read_text(encoding="utf-8")
        self.assertNotIn("__TAG__", html)
        self.assertIn(self.tag, html)
        blob = html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
        sections = json.loads(blob)
        self.assertEqual(
            {k: len(v) for k, v in sections.items()}, dict(rebound=24, former=11, other=20, main=9)
        )
        for group in sections.values():
            for row in group:
                i = self.ix.get_loc(row["day"])
                self.assertEqual(len(row["trace"]), min(17, len(self.ix) - i))
                self.assertEqual(row["trace"][0][1:4], [0.0, 0.0, 0.0])
                self.assertAlmostEqual(row["trace"][5][1], row["fixed5"], places=5)
                self.assertAlmostEqual(row["trace"][5][2], row["fixed_base5"], places=5)
                for point in row["trace"]:
                    self.assertLessEqual(point[0], e.END)
                    self.assertAlmostEqual(
                        point[3],
                        (self.px.SPY.at[point[0]] / self.px.SPY.at[row["day"]] - 1) * 100,
                        places=5,
                    )
        self.assertEqual(sections["main"][-1]["found"], "2026-12-24")
        self.assertIsNone(sections["main"][-1]["joint"])

    def test_flow_inputs_and_common_dates(self):
        self.assertEqual(money.lock(), "9bbe4f3bc180")
        table = read("flow/windows")
        self.assertEqual((table.day.nunique(), len(table)), (20, 126))
        pair = money.matched(table)
        summary = pair.query("span=='five' and period=='7월 이후'").iloc[0]
        self.assertEqual(
            (summary.n, summary.count_hits, summary.nav_hits, summary.changed), (9, 5, 3, 2)
        )
        for name in ["SOXX", "CIBR"]:
            self.assertLess((table[name + "_price"] - table[name + "_check"]).abs().max(), 0.006)

    def test_flow_count_lags_and_split_periods(self):
        clean = money.parse_flows(self.ix)
        h = clean[clean.symbol == "HACK"]
        i = self.ix.get_loc("2026-12-17")
        self.assertTrue(np.isnan(money.subtotal(h, i, i)))
        self.assertEqual(money.subtotal(h, i - 1, i), 116.0)
        self.assertTrue(np.isnan(money.subtotal(h, i + 1, i + 1)))
        self.assertEqual(money.subtotal(h, i + 1, i + 2), 40.0)
        self.assertEqual(money.decode("−$1.9bn"), (-1900.0, 1, False))
        self.assertEqual(money.decode("$0 covers 2 trading days"), (0.0, 2, False))
        x = read("flow/windows").query("day=='2026-12-16'").set_index(["stamp", "span"])
        self.assertEqual(x.loc[("count", "first"), ["SOXX", "CIBR"]].tolist(), [787.0, 173.0])
        self.assertEqual(x.loc[("prior_nav", "first"), ["SOXX", "CIBR"]].tolist(), [-112.0, 692.0])
        self.assertEqual(x.loc[("prior_nav", "five"), ["SOXX", "CIBR"]].tolist(), [-5109.0, 491.8])
        self.assertEqual(
            x.loc[("prior_nav", "five"), ["display_from", "display_to"]].tolist(),
            ["2026-12-18", "2026-12-24"],
        )

    def test_thinned_members_are_determined_by_june(self):
        _, f = e.thin_list(self.cat, self.px.loc[:"2026-06-30"])
        saved = read("thin_universe")
        self.assertEqual((len(f), f.ready.sum(), f.kept.sum()), (434, 383, 355))
        pd.testing.assert_frame_equal(f[["id", "ticker", "kept"]], saved[["id", "ticker", "kept"]])
        self.assertTrue((f.loc[f.similar != "", "corr"] >= 0.98).all())


if __name__ == "__main__":
    unittest.main()
