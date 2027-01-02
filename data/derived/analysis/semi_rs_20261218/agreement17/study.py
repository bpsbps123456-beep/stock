"""Four correlated down votes against N100. All outputs are percent or percentage points."""
import csv
from collections import defaultdict
import json
import math
from statistics import fmean, median

import numpy as np
import pandas as pd

from capture import A, B, D, N, S, INPUT, PRICES, FUNDS, manifest, sa
from desk.experiments import _cum, _drawdown

STAMP = "2225a757ef70"
METHODS = ("main", "all_years", "change", "end")
GROUPS = (*FUNDS, "BOTH")
BOOT = 20_000


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(name, rows):
    pd.DataFrame(rows).to_csv(D / f"{name}.csv", index=False, float_format="%.10f", lineterminator="\n")


def fills():
    old = defaultdict(list)
    for x in read(N / "input.csv"):
        if int(x["rank"]) <= 3:
            old[x["e"]].append((int(x["rank"]), x["ticker"], float(x["open"]),
                                float(x["next"]), x["t"], x["exit"]))
    paper = json.loads((B / "paper.json").read_text(encoding="utf8"))
    locked, overlap = set(), 0
    cal = sa.config.market_calendar()
    for item in paper:
        t, e, u = (item[k + "_date"] for k in ("decision", "entry", "exit"))
        assert cal.session_close(t) + sa.MEMBERS_AFTER <= pd.Timestamp(item["locked_at"]) < cal.session_open(e)
        assert cal.session_open(u) <= pd.Timestamp(item["recorded_at"])
        assert all(p["exit_type"] == "open" for p in item["picks"])
        new = [(i, p["ticker"], p["entry"], p["exit"], t, u)
               for i, p in enumerate(item["picks"], 1)]
        if e in old:
            assert sorted(old[e]) == new
            overlap += 1
        old[e] = new
        locked.add(e)
    assert overlap == 3 and len(locked) == 7 and len(old) == 127
    return old, locked


def side(x):
    return {-1: "D", 0: ".", 1: "U"}[int(x)]


def build():
    assert manifest.sha12(manifest.verify(INPUT)) == STAMP
    src = json.loads((B / "history.json").read_text(encoding="utf8"))
    assert src["inputs"] == "27af9790806b"
    dates = list(sa.config.market_calendar().sessions_in_range(
        "2026-06-30", "2026-12-31").strftime("%Y-%m-%d"))
    assert [x["entry"] for x in src["rows"]] == dates[1:-1]
    book, locked = fills()
    prices = {(x["date"], x["symbol"]): float(x["close"]) for x in read(PRICES)}
    signals = {(x["date"], x["fund"]): x for x in read(A / "daily.csv")}
    assert len(signals) == 256 and len(prices) == 381 + 2 * 129
    revised = {x["e"]: float(x["k3"]) for x in read(S / "feed_changes.csv")}
    assert len(revised) == 4 and set(revised) == {x["e"] for x in read(S / "parity.csv") if x["equal"] == "False"}
    days, positions, example = [], [], []
    for i, d in enumerate(dates[1:], 1):
        t = dates[i-1]
        flags = {}
        for f in FUNDS:
            a = signals[d, f]
            assert a["through"] == t
            votes = "".join(side(a[m]) for m in METHODS)
            actual = (prices[d, f] / prices[t, f] - 1) * 100
            flags.update({f + "_pattern": votes, f + "_votes": votes.count("D"), f + "_pct": actual})
            if d == dates[-1]:
                assert not a["actual"]
                continue
            h = src["rows"][i-1]
            assert h[f]["side"] == int(a["main"]) and int(float(a["actual"])) == np.sign(actual)
            assert abs(actual - 100 * h[f]["ret"]) < 1e-8
        if d == dates[-1]:
            example.append(dict(decision=t, entry=d, **flags))
            continue
        u = dates[i+1]
        holdings = sorted(book[d])
        assert [p[0] for p in holdings] == [1, 2, 3]
        assert [p[1] for p in holdings] == h["tickers"] and len(set(h["tickers"])) == 3
        assert (t, d, u, d in locked) == (h["decision"], h["entry"], h["exit"], h["locked"])
        for rank, ticker, entry_px, next_px, prev, after in holdings:
            assert (prev, after) == (t, u) and min(entry_px, next_px) > 0
            close = prices[d, ticker]
            r = 100 * (next_px / entry_px - 1)
            positions.append(dict(decision=t, entry=d, exit=u, rank=rank, ticker=ticker,
                                  entry_px=entry_px, close=close, exit_px=next_px,
                                  day_pct=100 * (close / entry_px - 1), ret_pct=r, contribution_pp=r/3))
        k3, intra = [fmean(p[k] for p in positions[-3:]) for k in ("ret_pct", "day_pct")]
        assert abs(k3 - h["k3"] * 100) < 1e-9
        days.append(dict(decision=t, entry=d, exit=u, **flags, names=" ".join(h["tickers"]),
                         locked=d in locked, k3=k3, intraday=intra, overnight_pp=k3-intra,
                         ew=100 * h["ew"], revised=revised.get(d, k3)))
    assert len(days) == 127 and len(positions) == 381 and len(example) == 1
    return days, positions, example[0]


def periods(days):
    for name, month in (("Jul+", "07"), ("Q4", "10"), ("Nov+", "11"), ("Dec", "12")):
        yield name, [r for r in days if r["entry"][5:7] >= month]
    yield "last20", days[-20:]
    yield "Jul-Oct", days[:86]
    for month in range(7, 13):
        label = f"2026-{month:02d}"
        yield label, [r for r in days if r["entry"].startswith(label)]


def targets(group):
    return FUNDS if group == "BOTH" else (group,)


def votes(r, group):
    return min(r[f + "_votes"] for f in targets(group))


def down(r, group):
    return all(r[f + "_pct"] < 0 for f in targets(group))


def prior20(days):
    for i, r in enumerate(days):
        known = [x for x in days[:i] if x["exit"] <= r["decision"]][-20:]
        assert not known or known[-1]["exit"] == r["decision"]
        r["last_known_exit"] = known[-1]["exit"] if known else ""
        for g in GROUPS:
            yes = [x["k3"] for x in known if votes(x, g) >= 3]
            no = [x["k3"] for x in known if votes(x, g) < 3]
            active = bool(len(known) == 20 and yes and no and fmean(yes) < min(0, fmean(no)))
            r[g + "_prior_n"] = len(yes)
            r[g + "_skip20"] = active and votes(r, g) >= 3


def cum(pct):
    return 100 * _cum(np.array(pct) / 100)


def dd(pct):
    return 100 * _drawdown(np.array(pct) / 100)


def avg(seq):
    return fmean(seq) if seq else None


def rate(k, n):
    return 100 * k / n if n else None


def measure(window, z, group, rule, flag):
    ev = [x for x in z if flag(x)]
    off = [x for x in z if not flag(x)]
    n, total = len(ev), len(z)
    base = sum(down(x, group) for x in z)
    hits = sum(down(x, group) for x in ev)
    r = [x["k3"] for x in ev]
    b = [x["k3"] for x in off]
    all_r = [x["k3"] for x in z]
    assert n + len(off) == total
    loss = sum(x < 0 for x in r)
    assert math.isclose(1+cum(all_r)/100, (1+cum(r)/100)*(1+cum(b)/100), rel_tol=1e-12)
    return dict(window=window, group=group, rule=rule, days=total, base_down=base, base_pct=rate(base,total),
                n=n, hits=hits, hit_pct=rate(hits,n), lift_pp=rate(hits,n)-rate(base,total) if n else None,
                recall_pct=rate(hits,base), q_down=sum(down(x, "QQQ") for x in ev),
                s_down=sum(down(x, "SOXX") for x in ev), q_avg=avg([x["QQQ_pct"] for x in ev]),
                s_avg=avg([x["SOXX_pct"] for x in ev]), losses=loss, loss_pct=rate(loss,n),
                hit_gain=sum(down(x, group) and x["k3"]>0 for x in ev),
                hit_avg=avg([x["k3"] for x in ev if down(x,group)]),
                miss_avg=avg([x["k3"] for x in ev if not down(x,group)]),
                k3_avg=avg(r), k3_med=median(r) if r else None, off_avg=avg(b), all_avg=avg(all_r),
                intraday=avg([x["intraday"] for x in ev]), overnight_pp=avg([x["overnight_pp"] for x in ev]),
                excess_pp=avg([x["k3"] - x["ew"] for x in ev]), event_cum=cum(r) if r else None,
                full=cum(all_r), skip=cum(b), delta_pp=cum(b)-cum(all_r), dd_full=dd(all_r), dd_skip=dd(b))


def diagnostics(window, z, g, ix, positions):
    """Resample the same adjacent five-day blocks across all rules and assets."""
    mask = np.array([votes(x,g) >= 3 for x in z])
    real = np.array([down(x,g) for x in z])
    k3 = np.array([x["k3"] for x in z])
    other = np.array([x["revised"] for x in z])
    ev = [x for x,m in zip(z,mask) if m]
    fw = [x for x in z if not x[g+"_skip20"]]
    fw_r = [x["k3"] for x in fw]
    out = dict(window=window, group=g, n=len(ev), skip20_n=len(z)-len(fw), skip20_cum=cum(fw_r),
               skip20_dd=dd(fw_r), skip20_delta_pp=cum(fw_r)-cum(k3), alt_avg=avg(other[mask].tolist()),
               alt_full=cum(other), alt_skip=cum(other[~mask]), alt_gap_pp=cum(other[~mask])-cum(other))
    if len(ev) > 1:
        for name, fn in (("best", max), ("worst", min)):
            x = fn(ev, key=lambda a:a["k3"])
            keep = [a["k3"] for a in ev if a is not x]
            out.update({name+"_date":x["entry"], name+"_k3":x["k3"], "ex_"+name+"_avg":fmean(keep),
                        "ex_"+name+"_cum":cum(keep)})
    if len(ev) >= 5:
        sel = mask[ix]
        sizes = sel.sum(axis=1)
        ok = sizes > 0
        acc = (sel & real[ix]).sum(axis=1)[ok] / sizes[ok]
        base = real[ix].mean(axis=1)[ok]
        pairs = {"lift":100*(acc-base), "hit":100*acc,
                 "avg":(sel*k3[ix]).sum(axis=1)[ok]/sizes[ok]}
        out["valid_boot"] = int(ok.sum())
        for title, values in pairs.items():
            out[title+"_lo"], out[title+"_hi"] = np.percentile(values, [2.5,97.5])
    dates = {x["entry"] for x in ev}
    by_name = defaultdict(list)
    for p in positions:
        if p["entry"] in dates:
            by_name[p["ticker"]].append(p["contribution_pp"])
    attrs = [dict(window=window, group=g, ticker=s, entries=len(v), contribution_pp=sum(v)/len(ev))
             for s,v in by_name.items()]
    if ev:
        assert math.isclose(sum(p["contribution_pp"] for p in attrs), k3[mask].mean(), abs_tol=1e-10)
    return out, sorted(attrs, key=lambda item:item["contribution_pp"], reverse=True)


def compute():
    days, positions, case = build()
    prior20(days)
    summary, controls, test, attr, patterns = [], [], [], [], []
    for w,z in periods(days):
        rng = np.random.default_rng(20270102)
        starts = rng.integers(len(z), size=(BOOT, (len(z)+4)//5))
        ix = ((starts[:,:,None] + np.arange(5)) % len(z)).reshape(BOOT,-1)[:,:len(z)]
        for g in GROUPS:
            for threshold in (2,3,4):
                summary.append(measure(w,z,g,f"ge{threshold}",lambda r:votes(r,g) >= threshold))
            for j in range(5):
                controls.append(measure(w,z,g,f"eq{j}",lambda r:votes(r,g) == j))
            for j, method in enumerate(METHODS):
                controls.append(measure(w,z,g,method,
                                        lambda r:all(r[f+"_pattern"][j]=="D" for f in targets(g))))
            diag, names = diagnostics(w,z,g,ix,positions)
            test.append(diag)
            attr.extend(names)
            patterns.append(measure(w,z,g,"Dec31_like",
                                    lambda r:all(r[f+"_pattern"]==case[f+"_pattern"] for f in targets(g))))
    return dict(daily=days, positions=positions, summary=summary, controls=controls,
                diagnostics=test, contributions=attr, case_only=[case], pattern_check=patterns)


if __name__ == "__main__":
    for name, items in compute().items():
        save(name, items)
        print(name, len(items))
