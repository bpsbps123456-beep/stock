"""Fresh vs carry, rolling fits, controls and the SOXX defense substitution."""

from __future__ import annotations

from collections import Counter
import numpy as np
import pandas as pd

import grid20 as g
import history as h
import largecap as c
import blend
from evidence import exposures
from verify import close

SWITCH = {
    "desk": "desk",
    "pair6": "pair6",
    **{a.name: h.u.PRIOR[k].name for k, a in g.BASES.items()},
}
MODES = ("open", "quote", "lag")


def shortlist(picks=None):
    picks = g.info() if picks is None else picks
    out = [*c.MAIN4, *c.PRICE4, c.D, c.B]
    out += [c.Spec.parse(z["name"]) for pick in (picks, g.info(21)) for z in pick.values()]
    # Post-hoc diagnostics for every November winner, including the fixed-rank
    # and two-slot controls. Nothing in this list enters fitting or the gate.
    gate = h.read("gate_open")
    out += [c.Spec.parse(n) for n in gate.loc[gate.new11_delta_ret > 1e-10, "name"]]
    return list(dict.fromkeys(out))


def walk(s, picks):
    """One continuous path. An unchanged choice never triggers a monthly reset."""
    p = s.p
    blocks = []
    for m in range(9, 13):
        a = c.Spec.parse(picks["fit" + str(m)]["name"])
        if not blocks or a != blocks[-1][1]:
            blocks.append((p.first[m], a))
    out = {}
    for k, (lo, a) in enumerate(blocks):
        hi = blocks[k + 1][0] if k + 1 < len(blocks) else p.t
        target = s.plan(a, lo, hi)
        assert lo in target and not out.keys() & target.keys()
        out.update(target)
    return out


def windows(p, start):
    if start in (p.nov, p.dec):
        return g.sw.scenarios(p)[start]
    return {
        k: p.windows[k]
        for k in ("H2", "Q3", "Sep+", "Q4", "Nov+", "Dec", "Jul", "Aug", "Sep", "Oct", "Nov")
        if p.windows[k][0] >= (start or p.july)
    }


def roster(s, picks, x, duo):
    p = s.p
    cases = shortlist(picks)
    plans = blend.strategies()
    for start, group in [
        (None, "carry"),
        (p.nov, "fresh11"),
        (p.dec, "fresh12"),
        (p.first[9], "fresh9"),
        (p.oct, "fresh10"),
    ]:
        if group in ("fresh9", "fresh10"):
            compare = [c.A, c.B, c.MAIN, c.PRICE_MAIN]
            if group == "fresh9":
                yield group, "rolling", start, walk(s, picks)
                yield group, "rolling21", start, walk(s, g.info(21))
            else:
                compare.append(c.Spec.parse(picks["Q3"]["name"]))
                compare.append(c.Spec.parse(g.info(21)["Q3"]["name"]))
        else:
            compare = cases
        for a in dict.fromkeys(compare):
            yield group, a.name, start, s.plan(a, start)
        for symbol in ("SPY", "RSP", "USMV", "QQQ", "SPLV", "cash", "20s"):
            yield (
                group,
                ("monthly" if symbol == "20s" else symbol),
                start,
                p.control(symbol, start=start),
            )
        yield group, "pair6", start, duo.plan(plans["all_pairRisk6"], start)
        if group in ("carry", "fresh11", "fresh12"):
            yield group, "time5", start, x.plan(h.T.pair.designs()["TIME_down"], start=start)
    yield "switch", "desk", None, p.old
    yield "switch", "pair6", None, duo.plan(plans["switch_pairRisk6"])
    for a in cases:
        yield "switch", a.name, None, s.plan(a, switch=True)


def history_check(table):
    """Verify all matched recurring and fresh TIME accounts and prior defense account anchors."""
    prior = h.T.table("defense").set_index(["name", "method", "period"])
    time = (
        pd.read_csv(h.T.pair.OUT / "summary.csv")
        .query("model=='time5'")
        .set_index(["start", "method", "window"])
    )
    n = 0
    for r in table.itertuples():
        if r.group == "switch" and r.name in SWITCH:
            idx = (SWITCH[r.name], r.method, r.period)
            if idx not in prior.index:
                continue
            ref = prior.loc[idx]
            names = ("ret", "dd", "turn", "trades", "fee10", "fee25")
        elif r.name == "time5":
            key = {"carry": "carry", "fresh11": "2026-11-02", "fresh12": "2026-12-01"}[r.group]
            window = {"new11": "end", "new12": "end", "first11": "Nov", "from11": "Dec"}.get(
                r.period, r.period
            )
            idx = (key, r.method, window)
            if idx not in time.index:
                continue
            ref = time.loc[idx]
            names = ("ret", "dd", "turn", "fee10", "fee25")
        else:
            continue
        for col in names:
            close(getattr(r, col), ref[col])
            n += 1
    assert n >= 5 * 7 * 2 * 6 + 9 * 2 * 5, n
    return n


def holdings(p, path, start):
    for i in range(start, p.t):
        positions = path.holdings[i]
        ids = sorted(positions)
        yield dict(
            day=p.days[i],
            signal_day=p.days[i - 1],
            off=int(p.off[i]),
            stocks=" ".join(p.tickers[ids]),
            weights=" ".join(f"{positions[j]:.9f}" for j in ids),
            trades=path.trades[i],
            turn=path.turn[i],
            usd=path.usd[i],
            exposure=path.exposure[i],
            count=len(ids),
            reviewed=int(i in path.targets),
        )


def record(s, picks, x, duo):
    p = s.p
    rows, curves, parts, log = [], [], [], []
    burden = []
    for group, name, start, plan in roster(s, picks, x, duo):
        left = start or p.july
        tag = dict(group=group, name=name)
        daily = [dict(**tag, day=p.days[i]) for i in range(left, p.t)]
        for mode in MODES:
            paths = g.rp.results(s, plan, mode, audit=True)
            if mode == "open":
                log.extend(dict(**tag, **entry) for entry in holdings(p, paths[0], left))
            for key, (lo, hi) in windows(p, start).items():
                m = g.rp.metrics(paths, lo, hi)
                rows.append(
                    dict(
                        **tag,
                        method=mode,
                        period=key,
                        first=p.days[lo],
                        last=p.days[hi - 1],
                        n=hi - lo,
                        **m,
                    )
                )
                if mode == "lag" or key not in {"Q4", "Nov+", "Dec", "new11", "new12", "from11"}:
                    continue
                if mode == "open":
                    path = paths[0]
                    trading = path.trades[lo:hi]
                    origin = Counter()
                    for (_, _, leg), v in exposures(s, path, lo, hi).items():
                        origin[leg] += v
                    close(sum(origin.values()), m["ret"])
                    burden.append(
                        dict(
                            **tag,
                            period=key,
                            ret=m["ret"],
                            overnight=origin["gap"],
                            intraday=origin["day"],
                            fx=origin["currency"],
                            mean_trades=trading.mean(),
                            max_trades=trading.max(),
                            active=int((trading > 0).sum()),
                            ten_or_more=int((trading >= 10).sum()),
                            busiest=p.days[lo + np.argmax(trading)] if trading.max() else "",
                            high_turn=float(path.turn[lo:hi].max()),
                            days=hi - lo,
                        )
                    )
                for symbol, val in h.T.pair.attribution(p, paths, lo, hi):
                    parts.append(
                        dict(**tag, method=mode, period=key, symbol=symbol, contribution=val)
                    )
            for i, entry in enumerate(daily, left):
                if mode == "quote":
                    entry.update(
                        {"m" + str(m): r.krw[i] for m, r in zip(h.T.CLOCKS, paths, strict=True)}
                    )
                else:
                    entry[mode] = paths[0].krw[i]
        curves.extend(daily)
    z = pd.DataFrame(rows)
    assert not z.duplicated(["name", "group", "period", "method"]).any()
    checks = history_check(z)
    print("replayed TIME, desk and previous switches", checks, flush=True)
    h.save("focus", z)
    h.save("curves", curves)
    h.save("contribution", parts)
    h.save("positions", log)
    h.save("workload", burden)
    return z


def overview(s, x, duo):
    """Check previous selector ordering over all dates and all eligible symbols."""
    p = s.p
    rows = []
    for i in range(p.july - 1, p.t - 1):
        mask = s.x.valid[i] & p.large
        for key, old in (("rv", "rv"), ("sector", "unique"), ("pulse", "pulse"), ("pair", "pair")):
            prior = duo.orders[old, i] if key == "pair" else x.ordered["large", old][i]
            assert s.orders[key][i] == prior, (i, key)
        rows.append(
            dict(
                day=p.days[i + 1],
                signal_day=p.days[i],
                eligible=int(mask.sum()),
                firms=len(set(p.issuer[mask])),
                off=int(p.off[i + 1]),
                fx=p.fx_ret[i + 1],
                soxx=p.cl[i, p.id["SOXX"]],
            )
        )
    print("ordering", 4 * len(rows), "missing", s.missing, flush=True)
    h.save("eligibility", rows)
    h.dump("missing", s.missing)


def run():
    p = h.market()
    s = c.Research(p)
    x = h.T.pair.Features(p)
    duo = blend.Blended(x)
    overview(s, x, duo)
    record(s, g.info(), x, duo)


if __name__ == "__main__":
    run()
