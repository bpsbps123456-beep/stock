"""Desk replay. Run from the repository root. No changes to production records."""
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from desk import strategies as S, sim_account
from gbrc import manifest, overfit

WARM = HERE.parent / "bottom_zone_20261111/news/v2/prices/SOXX_full.csv"
BASKET = ROOT / "data/normalized/desk_finviz"
FUNDS = ["456600", "2ETFQ1"]
NAMES = ["TIME", "KoAct", "Union"]
GATES = [100, 40, 70, 150]
CURRENT, ALT = "20s", "30l"
BASE = "TIME_100_20s"
LAST = "2026-12-11"
HISTORY = "2026-11-30"
START = "2026-01-02"


def saved(kind, month):
    directory = BASKET if kind == CURRENT else BASKET / "sma30_40_175"
    return directory / f"2026-{month}.json"


def inputs():
    lock = HERE / "inputs_manifest.json"
    if lock.exists():
        m = manifest.verify(lock)
    else:
        files = [HERE / f"{k}.csv" for k in ("open", "close", "adj_close", "screen", "record")]
        files += [saved(k, m) for k in (CURRENT, ALT) for m in (11, 12)]
        files += [WARM, ROOT / "watchlist.py", ROOT / "desk/strategies.py", ROOT / "desk/config.py",
                  ROOT / "gbrc/etf/market.py", ROOT / "desk/sim_account.py"]
        files += [p for fund in FUNDS for p in (ROOT / "data/normalized/etf_holdings").glob(f"2026-*_{fund}.json")
                  if p.name[:10] <= "2026-12-04"]
        m = manifest.write(lock, files, provider="Desk 2026-12-12 KST, Yahoo, GBRC normalized PDFs and frozen screens")
    print("manifest", manifest.sha12(m))
    snaps = {fund: {} for fund in FUNDS}
    for entry in m["files"]:
        p = ROOT / entry["path"]
        if p.parent.name == "etf_holdings":
            snap = json.loads(p.read_text(encoding="utf-8"))
            snaps[snap["fund_id"]][snap["as_of_date"]] = snap
    assert sorted(snaps[FUNDS[0]]) == sorted(snaps[FUNDS[1]])
    return snaps


def books(snaps):
    adj, op, cl = [pd.read_csv(HERE / f"{n}.csv", index_col=0)
                   for n in ("adj_close", "open", "close")]
    days = list(adj.QQQ.dropna().index)
    assert days[-1] == LAST
    fx = adj["KRW=X"].ffill().loc[days].values
    a, b = [snaps[k] for k in FUNDS]
    union = {d: {"holdings": a[d]["holdings"] + b[d]["holdings"]} for d in a}
    out = {}
    for name, raw in zip(NAMES, [a, b, union]):
        keys = sorted({k for snap in raw.values() for k in S.us_weights(snap)})
        ticker = {k: S.yahoo_ticker(k) for k in keys}
        assert not set(ticker.values()).difference(adj.columns)
        out[name] = S.Book(days, adj.loc[days], op.loc[days], cl.loc[days], fx, raw, sorted(raw),
                           keys, ticker, {}, {k: S.sector_of(k, t) for k, t in ticker.items()},
                           adj["456600.KS"].dropna().rename(index=pd.Timestamp))
    return out, adj


def screens():
    f = pd.read_csv(HERE / "screen.csv", float_precision="round_trip")
    assert (f.signal_close < f.trade_open).all() and (f.filed < f.signal_close).all()
    baskets = {}
    for (s, m, l), (suffix, debt) in product([(20, 50, 200), (30, 40, 175), (40, 70, 150)],
                                            [("s", .5), ("l", 1)]):
        tag = f"{s}{suffix}"
        valid = f[(f.debt_equity < debt) & (f[f"sma{s}"] > f[f"sma{m}"])
                  & (f.close > f[f"sma{m}"]) & (f.close > f[f"sma{l}"])]
        ranked = valid.sort_values(["trade_open", "rv", "col"], ascending=[True, False, True])
        sets = {}
        for day, group in ranked.groupby("trade_open"):
            top = group.head(7)
            names = top.loc[top.tradable == 1, "symbol"].tolist()
            assert len(set(names)) == len(names)
            sets[day[:7]] = names
        assert len(sets) == 11
        if tag in (CURRENT, ALT):
            for month in [11, 12]:
                rec = json.loads(saved(tag, month).read_text(encoding="utf-8"))
                if month == 11:
                    assert rec["symbols"] == sets["2026-11"]
                sets[f"2026-{month}"] = rec["symbols"]
        baskets[tag] = sets
    return baskets


def gate_lines(book, days):
    x = book.cls.SOXX
    warm = pd.read_csv(WARM, index_col=0).Close.loc["2025-01":]
    x = pd.concat([warm.loc[warm.index < x.index[0]].tail(5), x])
    signals = {}
    for n in GATES:
        line = x.rolling(n).mean()
        assert line.shift().loc[days].notna().all()
        signals[n] = x.ge(line).shift().loc[days].to_numpy(bool)
    q = book.cls.QQQ
    signals["qqq"] = q.ge(q.rolling(100).mean()).shift().loc[days].to_numpy(bool)
    return signals


class Replay:
    def __init__(self, funds, baskets):
        self.book = book = funds["TIME"]
        self.paths = {name: S.run_model(b) for name, b in funds.items()}
        self.days = pd.Index(self.paths["TIME"].days)
        self.k = book.days.index(START)
        self.fx = book.fx[self.k:] / book.fx[self.k-1]
        self.lines = gate_lines(book, self.days)
        self.op = book.opn.iloc[self.k:].to_dict("records")
        self.cl = book.cls.iloc[self.k:].to_dict("records")
        self.baskets = baskets
        self.week = {}
        for name, path in self.paths.items():
            assert path.days == list(self.days)
            b = funds[name]
            for i, day in enumerate(self.days):
                if day in path.rebalances or i == 0:
                    w = path.weights[i]
                else:
                    w = S._drift(path.weights[i-1], S._intraday(b, path.weights[i-1], self.k+i-1))[0]
                self.week[name, i] = {b.ticker[key]: v for key, v in w.items()}

    def plan(self, fund, n, rule, confirm=None):
        # Each decision reads at most yesterday's close. None means leave shares alone.
        orders = {}
        previous = None
        for i, day in enumerate(self.days):
            if day > HISTORY and rule not in (CURRENT, ALT, "weekly", "half", "cash", "dual"):
                break
            month = day[:7]
            if i == 0 or month != self.days[i-1][:7]:
                first = i
            if rule == "weekly" or self.lines[n][i]:
                mode = "week"
                if previous != mode or day in self.paths[fund].rebalances:
                    orders[i] = self.week[fund, i]
            elif (rule == "cash" or (rule == "dual" and not self.lines["qqq"][i])
                  or (confirm and not self.lines[confirm][i])):
                mode = "cash"
                if previous != mode:
                    orders[i] = {}
            else:
                mode = "basket"
                if previous != mode or first == i:
                    names = self.baskets[CURRENT if rule in ("half", "dual") else rule][month]
                    ratios = {t: 1 if first == i else self.cl[i-1][t] / self.op[first][t] for t in names}
                    total = sum(ratios.values()) + 7 - len(names)
                    scale = .5 if rule == "half" else 1.
                    orders[i] = {t: scale * v / total for t, v in ratios.items()}
            previous = mode
        return orders

    def run(self, orders, end=LAST, lag=0):
        shares, cash = {}, 1.
        results = []
        for i, day in enumerate(self.days):
            if day > end:
                break
            op, cl = self.op[i], self.cl[i]
            target = orders.get(i-lag)
            turn = 0.
            if target is not None:
                assert all(np.isfinite(op[t]) and op[t] > 0 for t in shares.keys() | target.keys()), (day, target, shares)
                value = cash + sum(q * op[t] for t, q in shares.items())
                turn = sum(abs(shares.get(t, 0.) * op[t] / value - target.get(t, 0.))
                           for t in sorted(shares.keys() | target.keys()))
                cash = value * (1 - sum(target.values()))
                assert cash > -1e-8
                shares = {t: w * value / op[t] for t, w in target.items()}
            usd = cash + sum(q * cl[t] for t, q in shares.items())
            assert np.isfinite(usd) and usd > 0, (day, shares)
            results.append((usd, usd * self.fx[i], turn, len(shares)))
        return pd.DataFrame(results, index=self.days[:len(results)], columns=["usd", "krw", "turn", "count"])


def returns(nav):
    return nav.div(nav.shift().fillna(1)) - 1


def stats(r):
    nav = np.r_[1, (1+r).cumprod()]
    return nav[-1]-1, (nav/np.maximum.accumulate(nav)-1).min()


def run_grid(r):
    plans, daily, lagged, spread = {}, {}, {}, {}
    rows = {}
    designs = list(product(NAMES, GATES, [CURRENT, ALT, "cash", "half", "dual", "20l", "30s", "40s", "40l"]))
    designs += [(f, 0, "weekly") for f in NAMES]
    tests = [(f, n, kind, None) for f, n, kind in designs]
    tests += [("TIME", 100, kind, c) for kind, c in product([CURRENT, ALT], [40, 70, 150])]
    for f, n, kind, c in tests:
        key = f"{f}_{n}_{kind}" + (f"_and{c}" if c else "")
        plan = r.plan(f, n, kind, c)
        plans[key] = plan
        end = LAST if kind in [CURRENT, ALT, "weekly", "cash", "half", "dual"] else HISTORY
        path = r.run(plan, end)
        daily[key] = returns(path.krw)
        lagged[key] = returns(r.run(plan, end, lag=1).krw)
        spread[key] = returns(path.krw * (1-.0025*path.turn).cumprod())
        row = {"days": len(path), "turn": path.turn.sum(), "avg_count": path["count"].mean(),
               "off_days": int((~r.lines[n][:len(path)]).sum()) if n else 0}
        for label, start, stop in [("h1", START, "2026-06-30"), ("h2", "2026-07", HISTORY),
                                   ("q3", "2026-07", "2026-09-30"), ("q4", "2026-10", HISTORY),
                                   ("year", START, HISTORY), ("nov", "2026-11", HISTORY),
                                   ("full", START, LAST), ("recent", "2026-11", LAST),
                                   ("q4_full", "2026-10", LAST), ("h2_full", "2026-07", LAST)]:
            if stop > end:
                continue
            for suffix, data in [("", daily), ("_lag", lagged), ("_25bp", spread)]:
                ret, dd = stats(data[key].loc[start:stop])
                row[label+suffix] = ret
                if not suffix:
                    row[label+"_dd"] = dd
        rows[key] = row
    table = pd.DataFrame(rows).T
    table.to_csv(HERE / "grid.csv", float_format="%.9f")
    panel = pd.DataFrame(daily)
    panel.to_csv(HERE / "returns.csv", float_format="%.10f")
    return plans, panel, table


def rolling(r, plans, panel):
    # Select after last month's close. Keep overnight P&L on old positions.
    # Reset to this month's basket or the weekly model at the next open.
    rows = []
    names = panel.columns[:111]
    eligible = panel[names].dropna(axis=1).columns
    for pool, last, choices in [("common", 11, names), ("extended", 12, eligible)]:
        orders = {}
        for m in range(4, last+1):
            start, month = f"2026-{m-3:02}", f"2026-{m:02}"
            train = panel.loc[(panel.index >= start) & (panel.index < month), choices]
            assert not train.isna().any().any()
            scores = (1+train).prod() - 1
            key = scores.index[scores >= scores.max()-1e-10][0]
            ids = np.flatnonzero(r.days.str.startswith(month))
            plan = plans[key]
            for i in ids:
                if i in plan:
                    orders[i] = plan[i]
                elif i == ids[0]:
                    f, n, kind = key.split("_")
                    orders[i] = r.week[f, i] if kind == "weekly" or r.lines[int(n)][i] else {}
            path = r.run(orders, r.days[ids[-1]])
            rows.append(dict(pool=pool, month=month, choice=key, train=scores[key],
                             ret=stats(returns(path.krw).loc[month:])[0],
                             base=stats(panel[BASE].iloc[ids])[0]))
    pd.DataFrame(rows).to_csv(HERE / "rolling.csv", index=False, float_format="%.10f")


def audit(r, plans, panel, adj):
    day = "2026-11-02"
    start = r.days.get_loc(day)
    dec = r.days.get_loc("2026-12-01")
    for n in GATES:
        assert not r.lines[n][start:].any()
    for f, model in r.paths.items():
        np.testing.assert_allclose(r.run(plans[f+"_0_weekly"]).usd, model.close, atol=1e-10)
    nav = pd.read_csv(HERE / "record.csv", index_col=0)
    def loader(d):
        return json.loads(saved(CURRENT, int(d[5:7])).read_text(encoding="utf-8"))
    sim = sim_account.simulate(r.book, r.paths["TIME"], load_basket=loader)
    gap = sim["history"]["usd"] - nav.nav_usd
    assert list(gap[gap.abs() > 1e-5].index) == ["2026-12-10"]
    np.testing.assert_allclose(gap.at["2026-12-10"], 3.38131652, atol=1e-5)
    assert [e["date"] for e in sim["events"]] == [day, "2026-12-01"]
    fresh = {}
    for key, plan in plans.items():
        if pd.isna(panel[key].iloc[-1]):
            continue
        orders = {i: w for i, w in plan.items() if i >= start}
        if key.endswith("weekly"):
            orders[start] = r.week[key.split("_")[0], start]
        path = r.run(orders)
        fresh[key] = path.krw.iloc[start:] / r.fx[start-1]
        if key == BASE:
            np.testing.assert_allclose(fresh[key], np.array(sim["history"]["krw"][1:])/nav.nav_krw.iloc[0])
            np.testing.assert_allclose(path.usd.iloc[start:], np.array(sim["history"]["usd"][1:])/sim["seed_usd"])
    # What if a November holder never rebalanced on the missed Dec 1 auction?
    comparison = []
    for kind in [CURRENT, ALT]:
        first = plans[f"TIME_100_{kind}"][start]
        fresh["keep_"+kind] = r.run({start: first}).krw.iloc[start:] / r.fx[start-1]
        basket = json.loads(saved(kind, 12).read_text(encoding="utf-8"))
        captured = pd.Timestamp(basket["captured_at"])
        assert captured.hour < 9 and captured.date().isoformat() == "2026-12-08"
        k = r.days.get_loc("2026-12-08")
        drift = sim_account._drifted_basket_weights(r.book, basket, r.days[k-1])
        assert drift is not None
        for tag, changes in [("retro", {dec: plans[f"TIME_100_{kind}"][dec]}),
                             ("catchup", {k: drift}), ("hold", {})]:
            schedule = {i: w for i, w in plans[f"TIME_100_{kind}"].items() if i < dec}
            schedule.update(changes)
            fresh[tag+"_"+kind] = r.run({start: first, **changes}).krw.iloc[start:] / r.fx[start-1]
            series = returns(r.run(schedule).krw)
            comparison.append(dict(basket=kind, timing=tag, nov_start=fresh[tag+"_"+kind].iloc[-1]-1,
                                   h2=stats(series.loc["2026-07":])[0], q4=stats(series.loc["2026-10":])[0],
                                   year=stats(series)[0]))
    pd.DataFrame(comparison).to_csv(HERE / "timing.csv", index=False, float_format="%.10f")
    for tk in ["456600.KS", "0015B0.KS"]:
        px = adj[tk].dropna()
        idx = px.index.searchsorted(r.days[start-1:], side="right")
        fresh[tk] = pd.Series(np.r_[px.values, np.nan][idx[1:]] / px.iloc[idx[0]], index=r.days[start:])
    fresh["ledger"] = nav.nav_krw.iloc[1:]/nav.nav_krw.iloc[0]
    fresh["ledger_usd"] = nav.nav_usd.iloc[1:]/nav.nav_usd.iloc[0]
    cols = [BASE, "TIME_100_30l", "TIME_100_half", "TIME_100_cash", "TIME_100_30l_and150",
            "TIME_0_weekly", "KoAct_0_weekly", "Union_0_weekly", "keep_20s", "keep_30l",
            "catchup_20s", "catchup_30l", "456600.KS", "0015B0.KS", "ledger", "ledger_usd"]
    pd.DataFrame(fresh)[cols].to_csv(HERE / "november.csv", float_format="%.10f")
    items = []
    for kind in [CURRENT, ALT]:
        for m, i, j in [(11, start, dec-1), (12, dec, len(r.days)-1)]:
            for tk in r.baskets[kind][f"2026-{m}"]:
                change = r.cl[j][tk] / r.op[i][tk] - 1
                items.append(dict(month=m, basket=kind, ticker=tk, usd=change, contribution=change/7))
    pd.DataFrame(items).to_csv(HERE / "attribution.csv", index=False, float_format="%.10f")
    for n, gen in [(111, 7), (117, 8)]:
        sample = panel.loc[:HISTORY].iloc[:, :n]
        best = (1+sample).prod().idxmax()
        print(best, overfit.report_line(sample.values, sample.columns.get_loc(best), gen))


if __name__ == "__main__":
    funds, adj = books(inputs())
    r = Replay(funds, screens())
    plans, panel, table = run_grid(r)
    rolling(r, plans, panel)
    audit(r, plans, panel, adj)
