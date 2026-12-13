"""Post-hoc sensitivity of the preidentified eight-stock defense strategy."""

import argparse
import tempfile
from pathlib import Path

import regime22 as reg
from regime22 import ANCHOR, BASE, HERE, NAMES, c, close, g, h, np, read
from review22 import save
import uncertainty20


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

    a, b = c.Spec.parse(ANCHOR), c.A
    for x in (a, b):
        for (mode, period), pair in test(x, frozenset()).items():
            close(pair, raw[mode].loc[(x.name, period), ["ret", "dd"]].to_numpy(float))
    out = []
    for kind, label, exclude in exclusions(s):
        ta, tb = test(a, exclude), test(b, exclude)
        for (mode, period), (ret, dd) in ta.items():
            reference, rdd = tb[mode, period]
            out.append(
                dict(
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
    assert not z.duplicated(["test", "removed", "period", "mode"]).any()
    summary = []
    for (kind, mode, period), rows in z.groupby(["test", "mode", "period"]):
        assert len(rows) == (500 if kind == "firm" else 11)
        ref = raw[mode].at[(ANCHOR, period), "ret"] - raw[mode].at[(BASE, period), "ret"]
        idx = rows.edge.idxmin()
        summary.append(
            dict(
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
        data.extend(uncertainty20.paired(frame, period, [ANCHOR, "sector.A.07.main", c.B.name]))
    z = save(root, "resample", data)
    assert len(z) == 27 and z.trials.eq(12000).all()
    print("paired resamples", len(z), flush=True)


def run(root):
    print("locked", reg.lock(), flush=True)
    s = c.Research(h.market())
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
