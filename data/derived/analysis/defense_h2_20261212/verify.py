"""Independent checks for this study. Run after the five stages listed in report.md."""
import json
import unittest

import numpy as np
import pandas as pd

from engine import HERE, Panel, check, run, stats
from scores import Liquid, Signals, make_plan
from execution import cross
from paper import select, signal_window, settle, extend, read_history
from desk.config import market_calendar


def reference_selection(p, start, switched=False):
    # Raw observations only up to each signal; adjust only actions already effective.
    raw_v = pd.read_csv(HERE/"volume.csv", index_col=0)[p.roster.index].to_numpy()
    cf = pd.read_csv(HERE/"actions.csv")
    out, prev = {}, []
    for i in range(start, p.t):
        if switched and not p.off[i]:
            prev = []
            continue
        prices = p.raw[i-64:i, :p.n].copy()
        vol = raw_v[i-64:i].copy()
        turnover = prices*vol
        for e in cf.itertuples():
            k = p.days.get_loc(e.day)
            if e.ticker in p.roster.index and i-64 < k < i:
                j = p.id[e.ticker]
                prices[:k-(i-64), j] /= e.factor
                if e.event == "split":
                    vol[:k-(i-64), j] *= e.factor
        liquidity = np.median(turnover[-20:], axis=0)
        sigma = (prices[-20:]/prices[-21:-1]-1).std(axis=0, ddof=1)
        elig = (p.large & (liquidity >= 5e7) & (prices[-1] >= 10) & (sigma >= .006)
                & np.isfinite(prices[-61:]).all(axis=0) & np.isfinite(vol).all(axis=0))
        rv = vol[-1]/vol[:-1].mean(axis=0)
        ids = sorted(np.where(elig)[0], key=lambda j: (-round(rv[j], 11), p.tickers[j]))
        chosen = [j for j in ids[:35] if j in prev]
        for j in ids:
            if len(chosen) == 7:
                break
            if sum(p.sector[k] == p.sector[j] for k in chosen) == 2:
                continue
            if any(p.issuer[k] == p.issuer[j] for k in chosen):
                continue
            chosen.append(j)
        assert len(chosen) == 7
        if set(prev) != set(chosen):
            out[i] = set(chosen)
        prev = chosen
    return out


def segment_nav(p, plan, start):
    # Value each purchase cohort directly from its entry and the next liquidation.
    factor = 1.
    nav = []
    changes = sorted(plan)
    for a, b in zip(changes, changes[1:]+[p.t]):
        ids = [j for j in sorted(plan[a]) if np.isfinite(p.op[a, j])]
        relative = np.where(np.isfinite(p.cl[a:b, ids]), p.cl[a:b, ids], p.maturity[a:b, ids])
        piece = ((relative/p.op[a, ids]).sum(axis=1) + 7-len(ids))/7
        nav.extend(factor*piece)
        if b < p.t:
            factor *= ((p.maturity[b, ids]/p.op[a, ids]).sum() + 7-len(ids))/7
    return np.array(nav)*p.fx[start:]/p.fx[start-1]


class Validate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Panel()
        cls.liq = Liquid(cls.p)
        cls.s = cls.liq.volume_scores()
        cls.compare = pd.read_csv(HERE/"comparison.csv")

    def test_existing(self):
        self.assertTrue(check(self.p))
        self.assertEqual(self.p.digest, "09f1d78e55ca")
        self.assertEqual((self.p.t-self.p.july, self.p.off[self.p.july:].sum()), (115, 62))
        self.assertTrue(self.p.off[self.p.nov:].all())

    def test_no_future(self):
        # Recompute after radically changing every observation after the September cut.
        p = self.p
        other = Panel()
        s = Signals(p)
        for v in (other.raw, other.op, other.cl, other.vol, other.dollars, other.maturity):
            v[p.oct:] *= np.linspace(.6, 1.8, p.t-p.oct)[:, None]
        alt = Signals(other)
        for pool, ranks in s.ranks.items():
            for k, values in ranks.items():
                np.testing.assert_allclose(values[:p.oct], alt.ranks[pool][k][:p.oct], atol=1e-11, rtol=0)
        for name in ("large", "both"):
            np.testing.assert_allclose(s.weights[name][:p.oct], alt.weights[name][:p.oct])

    def test_causal_reference(self):
        p = self.p
        for start, switched in [(p.july, False), (p.july, True), (p.oct, False),
                                (p.nov, False), (p.dec, False)]:
            name_sets = reference_selection(p, start, switched)
            plan = make_plan(p, self.s, start=start, switched=switched)
            actual = {i: set(x) for i, x in plan.items() if not switched or p.off[i]}
            self.assertEqual(name_sets, actual)
            if not switched:
                nav = np.cumprod(1+run(p, plan).krw[start:])
                np.testing.assert_allclose(nav, segment_nav(p, name_sets, start), atol=1e-11, rtol=0)

    def test_missing(self):
        p = self.p
        rr = run(p, make_plan(p, self.s, start=p.nov))
        self.assertEqual(rr.events, [(p.nov, p.id["KVUE"], "unfilled")])
        self.assertEqual(rr.count[p.nov], 6)
        self.assertEqual(rr.count[p.nov+1:].min(), 7)
        self.assertTrue(np.isfinite(rr.krw).all())

    def test_fx_contrib_and_ledger(self):
        x = self.compare
        np.testing.assert_allclose((1+x.usd)*(1+x.fx), 1+x.krw, atol=2e-9, rtol=0)
        group = ["origin", "model", "window"]
        part = pd.read_csv(HERE/"attribution.csv").groupby(group).contribution.sum()
        np.testing.assert_allclose(part, x.set_index(group).loc[part.index].krw, atol=1e-9, rtol=0)
        self.assertTrue((x.mdd <= 0).all())
        sub = x[(x.origin == "desk") & x.window.eq("q4")]
        self.assertGreater(sub[sub.model=="rv63"].krw.item(), sub[sub.model=="20s"].krw.item())

    def test_choices(self):
        g = pd.read_csv(HERE/"grid.csv")
        self.assertEqual((len(g), g.phases.sum()), (144, 528))
        out = json.loads((HERE/"summary.json").read_text(encoding="utf8"))
        for label, names in out["chosen"].items():
            self.assertEqual(g.groupby("family")[label].median().nlargest(3).index.tolist(), names)
        self.assertEqual(out["trial_count"], 180)
        self.assertEqual(g.nlargest(1, "fixed").family.item(), "volume")
        a = pd.read_csv(HERE/"neighbors.csv")
        self.assertEqual(len(a.query("window=='recent' and kind=='neighbor'")), 36)

    def test_spreads(self):
        shares, cash, _ = cross({}, 100., {0: 1.}, {0: (99., 101.)})
        self.assertAlmostEqual(shares[0], 100./101.)
        self.assertAlmostEqual(cash, 0.)
        stays, cash, paid = cross(shares, cash, {0: 1.}, {0: (99., 101.)})
        self.assertAlmostEqual(paid, 0.)
        _, cash, _ = cross(stays, cash, {}, {0: (99., 101.)})
        self.assertAlmostEqual(cash, 9900./101.)

    def test_paper_record(self):
        history = read_history()
        first = history[0]
        self.assertEqual(first["session"], "2026-12-14")
        self.assertIsNone(first["through_signal"])
        self.assertEqual(first["symbols"], select(self.p)[0])
        opening = market_calendar().session_open(first["session"])
        self.assertEqual(signal_window(opening-pd.Timedelta(seconds=1)), ("2026-12-11", "2026-12-14"))
        with self.assertRaises(ValueError):
            signal_window(opening)
        with self.assertRaises(ValueError):
            signal_window(pd.Timestamp("2026-12-11 17:00", tz="America/New_York"))
        from paper import check_selection, RECORDS
        changed = dict(first, symbols=sorted(["CIEN"]+first["symbols"][1:]))
        with self.assertRaises(ValueError):
            check_selection(changed, RECORDS/first["session"], None, self.p)

    def test_missed_dates(self):
        from mechanism import disrupted
        from scores import rank_order
        p = self.p
        skip = p.dec+1
        plan = disrupted(p, self.s, rank_order(self.s), p.dec, {skip})
        after = run(p, plan, detail=True)
        self.assertEqual(set(after.holdings[p.dec]), set(after.holdings[skip]))
        self.assertEqual(after.turn[skip], 0.)
        ref = pd.read_csv(HERE/"missed_days.csv")
        recent = ref.query("window=='recent' and test=='once1'")
        self.assertEqual(len(recent), 29)
        missed = ref.query("window=='dec' and test=='once1' and skipped=='2026-12-02'")
        self.assertAlmostEqual(missed.krw.item(), stats(after.krw[p.dec:])[0])
        self.assertEqual(len(ref.query("test=='weekday'")), 20)

    def test_screen_data(self):
        from render import bundle
        page = bundle()
        self.assertEqual(len(page["observed"]), 7)
        self.assertEqual(len(page["losses"]), 7)
        self.assertEqual(sorted(x[0] for x in page["observed"]), page["paper"]["symbols"])
        for origin, data in page["data"].items():
            for model, vals in data["series"].items():
                if origin == "active":
                    continue
                key = {"july":"h2","oct":"q4","desk":"h2","nov":"recent","dec":"dec"}[origin]
                expected = self.compare.query("origin==@origin and model==@model and window==@key").iloc[0]
                r, _, turn = np.array(vals).T
                self.assertAlmostEqual(stats(r)[0], expected.krw)
                self.assertAlmostEqual(stats((1+r)*(1-.0025*turn)-1)[0], expected.cost25)

    def test_forward_replay(self):
        # Restart on the last four already-observed sessions, then append unadjusted bars
        # one session at a time, as the manual forward recorder would do. No future fixture.
        p, short = self.p, Panel()
        start = p.t-4
        for key in ("op", "cl", "vol", "raw", "dollars", "days", "fx", "fx_ret"):
            setattr(short, key, getattr(short, key)[:start].copy())
        short.t = start
        rec, prior = [], []
        main = run(p, make_plan(p, self.s, start=start), detail=True)
        for i in range(start, p.t):
            selection, _ = select(short, prior)
            self.assertEqual(set(selection), {p.tickers[j] for j in main.holdings[i]})
            rec.append(dict(session=p.days[i], signal=p.days[i-1], symbols=selection))
            prior = selection
            ids = np.isfinite(p.cl[i])
            rows = pd.DataFrame(dict(day=p.days[i], symbol=p.tickers[ids], open=p.op[i, ids],
                                     close=p.cl[i, ids], volume=p.vol[i, ids], split=1., factor=1., fx=p.fx[i]))
            extend(short, rows)
            out = settle(short, rec)
            self.assertEqual(out["count"], i-start+1)
            self.assertAlmostEqual(out["results"]["model"]["krw"], stats(main.krw[start:i+1])[0])
        self.assertEqual(settle(short, [rec[0], rec[-1]])["count"], 1)
        self.assertIsNone(settle(short, rec[:-1]))

    def test_real_times(self):
        x = pd.read_csv(HERE/"execution.csv")
        self.assertEqual(set(x.delay), {5, 15, 25})
        for key, temp in x.groupby(["case", "window", "delay"]):
            returns = temp.set_index("method").krw
            # For a portfolio held since inception, crossing the spread can only lose to midpoint.
            if key[0] == key[1] or key[:2] == ("desk", "h2"):
                self.assertLessEqual(returns["cross"], returns["mid"]+1e-9)
        self.assertTrue(np.isfinite(x.krw).all())

    def test_defense_bridge(self):
        p = self.p
        ep = pd.read_csv(HERE/"episodes.csv")
        desk = self.compare.query("origin == 'desk' and window == 'h2'").set_index("model").krw
        for name, g in ep.groupby("model"):
            self.assertEqual(g.n.sum(), p.off[p.july:].sum())
            self.assertEqual(len(g), 4)
            # The same attack sleeve cancels, including each entry and exit gap.
            self.assertAlmostEqual(np.prod(1+g.usd), (1+desk[name])/(1+desk["cash"]), places=8)
        a = pd.read_csv(HERE/"active_daily.csv")
        for name, g in a.groupby("model"):
            self.assertEqual(len(g), 43)
            self.assertAlmostEqual(stats(g.krw.to_numpy())[0],
                                   ep[ep.model.eq(name) & ep.exit.isna()].krw.item(), places=8)

    def test_alt_feed_and_causality(self):
        from feed import alternate
        p = self.p
        x = alternate(p, self.liq)
        first = make_plan(p, x["sip"], start=p.nov)
        other = make_plan(p, x["other"], start=p.nov)
        self.assertEqual(first, other)
        for plan in (first, other):
            for i, w in plan.items():
                self.assertTrue(self.liq.valid[i-1, list(w)].all())
                self.assertEqual(len({p.issuer[j] for j in w}), 7)
                self.assertLessEqual(np.bincount(p.sector[list(w)]).max(), 2)

    def test_paper_archive(self):
        from gbrc import manifest
        from execution import observations
        from pathlib import Path
        import tempfile
        p = self.p
        tape, _ = observations(p)
        self.assertEqual(len(tape), 6633)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            # A changed observation must fail even if it has the expected row count.
            (root/"f.csv").write_text("42\n")
            obj = manifest.build([root/"f.csv"])
            obj["files"][0]["path"] = "f.csv"
            lock = root/"m.json"
            lock.write_text(json.dumps(obj))
            manifest.verify(lock, root)
            (root/"f.csv").write_text("43\n")
            with self.assertRaises(manifest.ManifestMismatch):
                manifest.verify(lock, root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
