"""Post-hoc diagnostics of the three strategies with a return edge across all clocks."""

import argparse
import tempfile
from pathlib import Path

import regime22 as reg
from regime22 import ANCHOR, BASE, HERE, NAMES, c, close, g, h, np, read
from review22 import save
import uncertainty20
import focus20
import defense_stress as days

CONTEST = tuple(c.Spec.parse(n) for n in [ANCHOR, "pair.D.04.two", "pair.D.05.main"])


def exclusions(s):
    p = s.p
    issuers = np.unique(p.issuer[p.large])
    assert len(issuers) == 500
    for num in issuers:
        names = p.tickers[: p.n][(p.issuer == num) & p.large]
        yield "firm", "/".join(names), frozenset([num])
    for num in np.unique(p.sector[p.large]):
        yield "sector", p.sectors[num], frozenset(p.issuer[(p.sector == num) & p.large].tolist())


def signature(plan):
    return tuple((day, tuple(sorted(w.items()))) for day, w in sorted(plan.items()))


def omit(s, root):
    p = s.p
    periods = ("Q4", "Nov+", "Dec")
    raw = {m: read(m).set_index(["name", "period"]) for m in ("open", "quote")}
    cache = {}

    def test(a, excluded):
        plan = s.plan(a, switch=True, excluded=excluded)
        assert all(plan[i] == w for i, w in p.attack.items())
        assert all(s.issuer[j] not in excluded for i, w in plan.items() if p.off[i] for j in w)
        key = signature(plan)
        if key not in cache:
            values = {}
            for m in raw:
                paths = g.rp.results(s, plan, m)
                for period in periods:
                    v = g.rp.metrics(paths, *p.windows[period])
                    values[m, period] = (v["ret"], v["dd"])
            cache[key] = values
        return cache[key]

    b = c.A
    for x in (*CONTEST, b):
        for (mode, period), pair in test(x, frozenset()).items():
            close(pair, raw[mode].loc[(x.name, period), ["ret", "dd"]].to_numpy(float))
    out = []
    for kind, label, exclude in exclusions(s):
        tb = test(b, exclude)
        for a in CONTEST:
            ta = test(a, exclude)
            for (mode, period), (ret, dd) in ta.items():
                reference, rdd = tb[mode, period]
                out.append(
                    dict(
                        name=a.name,
                        test=kind,
                        removed=label,
                        mode=mode,
                        period=period,
                        ret=ret,
                        dd=dd,
                        ref=reference,
                        ref_dd=rdd,
                        edge=ret - reference,
                        dd_edge=dd - rdd,
                        ahead=ret > reference + 1e-10,
                        both=ret > reference + 1e-10 and dd >= rdd - 1e-10,
                    )
                )
    z = save(root, "leave_out", out)
    assert not z.duplicated(["name", "test", "removed", "period", "mode"]).any()
    summary = []
    for (name, kind, mode, period), rows in z.groupby(["name", "test", "mode", "period"]):
        assert len(rows) == (500 if kind == "firm" else 11)
        ref = raw[mode].at[(name, period), "ret"] - raw[mode].at[(BASE, period), "ret"]
        idx = rows.edge.idxmin()
        summary.append(
            dict(
                name=name,
                test=kind,
                mode=mode,
                period=period,
                total=len(rows),
                baseline=ref,
                count_changed=int(((rows.edge - ref).abs() > 1e-10).sum()),
                ahead=int(rows.ahead.sum()),
                both=int(rows.both.sum()),
                worst=rows.at[idx, "removed"],
                low=rows.edge.min(),
                highest=rows.at[rows.edge.idxmax(), "removed"],
                high=rows.edge.max(),
            )
        )
    save(root, "leave_summary", summary)
    print("leave one out", len(out), "distinct plans", len(cache), flush=True)


def blocks(p, root):
    daily = read("daily").set_index("day")[NAMES]
    data = []
    for period in ("H2", "Q4", "Nov+"):
        lo, hi = p.windows[period]
        frame = daily.iloc[lo - p.july : hi - p.july]
        data.extend(
            uncertainty20.paired(
                frame, period, [*[a.name for a in CONTEST], "sector.A.07.main", c.B.name]
            )
        )
    z = save(root, "resample", data)
    assert len(z) == 45 and z.trials.eq(12000).all()
    print("paired resamples", len(z), flush=True)


def dates(s, root):
    """Omit common calendar dates on observed holdings, separate from fresh starts."""
    p = s.p
    book = []
    out = []
    table = {m: read(m).set_index(["name", "period"]) for m in reg.MODES}
    targets = {a.name: s.plan(a, switch=True) for a in (c.A, *CONTEST)}
    # Report all names that beat the baseline on both periods under all three
    # price conventions, independent of drawdown. No refitting or new grid.
    expected = set(NAMES)
    for mode, records in table.items():
        for period in ("Q4", "Nov+"):
            t = records.xs(period, level="period")
            expected &= set(t[t.ret > t.at[BASE, "ret"] + 1e-10].index)
    assert expected == set(targets) - {BASE}
    for m in reg.MODES:
        streams = {k: g.rp.results(s, v, m, audit=True) for k, v in targets.items()}
        if m == "open":
            for k, paths in streams.items():
                book.extend(dict(name=k, **row) for row in focus20.holdings(p, paths[0], p.july))
        for period in ("Q4", "Nov+", "Dec"):
            lo, hi = p.windows[period]
            y = {k: np.array([u.krw[lo:hi] for u in paths]) for k, paths in streams.items()}
            for test, idx in days.cases(hi - lo):
                ret = {k: days.omit(v, idx) for k, v in y.items()}
                if test == "all":
                    for k, v in ret.items():
                        close(v[0], table[m].at[(k, period), "ret"])
                for k in targets:
                    if k == BASE:
                        continue
                    diff = ret[k] - ret[BASE]
                    worst = int(diff.argmin())
                    out.append(
                        dict(
                            name=k,
                            period=period,
                            mode=m,
                            omit=test,
                            trials=len(diff),
                            ahead=int((diff > 1e-10).sum()),
                            low=diff[worst],
                            median=np.median(diff),
                            worst_dates=" ".join(p.days[lo + idx[worst]]),
                            first=diff[0],
                            first_dates=" ".join(p.days[lo + idx[0]]),
                        )
                    )
    save(root, "omitted_dates", out)
    save(root, "book", book)
    print("day removal", len(out), flush=True)


def run(root):
    print("locked", reg.lock(), flush=True)
    s = c.Research(h.market())
    dates(s, root)
    blocks(s.p, root)
    omit(s, root)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Use normal mode for checks")
    if args.write:
        run(HERE)
    else:
        with tempfile.TemporaryDirectory(prefix="gbrc_leave22_") as d:
            root = Path(d)
            run(root)
            reg.compare(root, [f.name for f in root.iterdir()])
