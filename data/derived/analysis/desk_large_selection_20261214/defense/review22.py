"""Follow-up analysis. The 33 previously inspected strategies stay identified."""

from pathlib import Path
import argparse
import tempfile
import regime22 as reg
from regime22 import (
    HERE,
    ROOT,
    MODES,
    NAMES,
    BASE,
    ANCHOR,
    PERIODS,
    CONTROLS,
    c,
    g,
    h,
    close,
    read,
    pd,
    np,
)

import bias20
import focus20
from gbrc import overfit


def save(root, key, values, *, structured=False):
    prev = h.TARGET
    try:
        h.TARGET = root
        if structured:
            h.dump(key, values)
        else:
            return h.save(key, values)
    finally:
        h.TARGET = prev


def scored(z, prior):
    vals = {}
    specs = read("specs", ROOT)
    t = specs.set_index("name")
    t["already_seen"] = t.index.isin(prior)
    for mode in MODES:
        b = z[mode]
        idx = mode + "_"
        for period, tag in (("Q4", "q4"), ("Nov+", "nov"), ("Dec", "dec")):
            view = b.xs(period, level="period")
            ref = view.loc[BASE]
            view = view.loc[NAMES]
            for col in ("ret", "dd"):
                vals[idx + tag + "_" + col] = view[col]
            vals[idx + tag + "_edge"] = view.ret - ref.ret
            vals[idx + tag + "_safer"] = view.dd - ref.dd
            vals[idx + tag + "_trades"] = view.trades
            vals[idx + tag + "_turn"] = view.turn
            vals[idx + tag + "_both"] = (view.ret > ref.ret + 1e-10) & (view.dd >= ref.dd - 1e-10)
        vals[mode] = vals[idx + "q4_both"] & vals[idx + "nov_both"] & (vals[idx + "dec_ret"] >= 0)
    t = t.join(pd.DataFrame(vals), validate="one_to_one")
    assert t.index.to_list() == NAMES and t.notna().all().all()
    t["both"] = t.open & t["quote"]
    t["three"] = t.both & t.lag
    return t


def verify(p, z):
    daily = read("daily").set_index("day")
    keys = [*CONTROLS, *NAMES]
    assert daily.index.tolist() == p.days[p.july :].tolist()
    assert daily.columns.tolist() == keys
    checks = 0
    for k in PERIODS:
        lo, hi = p.windows[k]
        x = daily.iloc[lo - p.july : hi - p.july]
        v = np.vstack([np.ones(len(keys)), np.cumprod(1 + x.to_numpy(), axis=0)])
        y = z["open"].xs(k, level="period").loc[keys]
        close(v[-1] - 1, y.ret)
        close((v / np.maximum.accumulate(v, axis=0) - 1).min(axis=0), y.dd)
        q = z["quote"].xs(k, level="period")
        close(q[["m5", "m15", "m25"]].mean(axis=1), q.ret)
        checks += 3 * len(keys)
    # Trade dates after re-entry can still differ at the first open after defense.
    # On later, regular attack days the normalized account returns must coincide.
    clean = (~p.off[p.july :]) & (~p.off[p.july - 1 : -1])
    y = daily.to_numpy()[clean]
    assert np.max(np.ptp(y, axis=1)) < 1e-10
    return daily[NAMES], checks, int(clean.sum())


def fit_checks(p, daily):
    t = read("fit")
    selected = {}
    for tag, (lo, hi) in g.sw.fits(p).items():
        d = t[t.fit == tag].set_index("name").loc[NAMES]
        assert d["last"].eq(p.days[hi - 1]).all()
        v = np.vstack(
            [
                np.ones(len(NAMES)),
                np.cumprod(1 + daily.to_numpy()[lo - p.july : hi - p.july], axis=0),
            ]
        )
        scores = v[-1] - 1 + (v / np.maximum.accumulate(v, axis=0) - 1).min(axis=0)
        close(scores, d.score)
        row = g.choose(d.reset_index())
        assert row["eligible"] == 1080
        selected[tag] = dict(
            last=p.days[hi - 1], days=hi - lo, defense=int(p.off[lo:hi].sum()), **row
        )
    return selected


def rolling(s, picks, base=False):
    p = s.p
    start = p.first[9]
    assert p.off[start]
    plan = {i: w for i, w in p.attack.items() if i >= start}
    seq = []
    for m in range(9, 13):
        a = c.A if base else c.Spec.parse(picks[f"fit{m}"]["name"])
        if not seq or a != seq[-1][1]:
            seq.append((p.first[m], a))
    for j, (lo, a) in enumerate(seq):
        hi = seq[j + 1][0] if j + 1 < len(seq) else p.t
        # Restart the stock plan once per contiguous defense spell. An
        # unchanged choice at a month boundary left the spell intact above.
        edges = np.flatnonzero(np.diff(np.r_[False, p.off[lo:hi], False])) + lo
        targets = {}
        for begin, end in edges.reshape(-1, 2):
            part = s.plan(a, start=int(begin), stop=int(end))
            assert min(part) == begin and max(part) < end and p.off[begin:end].all()
            targets.update(part)
        assert (not p.off[lo] or lo in targets) and not (plan.keys() & targets.keys())
        plan.update(targets)
    assert min(plan) == start
    return dict(sorted(plan.items()))


def walk(s, picks, z):
    p = s.p
    out = []
    for base in (True, False):
        plan = rolling(s, picks, base)
        for method in MODES:
            paths = g.rp.results(s, plan, method)
            for rec in reg.summarize(
                p,
                paths,
                BASE if base else "moving",
                ("Sep", "Oct", "Nov", "Dec", "Q4", "Nov+", "Sep+"),
            ):
                if base and rec["period"] in ("Q4", "Nov+", "Dec") and method == "open":
                    close(rec["ret"], z[method].at[(BASE, rec["period"]), "ret"])
                out.append(dict(method=method, **rec))
    for tag, item in (("Q3_base", BASE), ("Q3_pick", picks["Q3"]["name"])):
        for method in MODES:
            for period in ("Q4", "Nov+", "Dec"):
                pt = z[method].loc[(item, period), :].dropna().to_dict()
                out.append(dict(method=method, period=period, name=tag, **pt))
    return out


def compare_entry(s, z, models, known, root):
    p = s.p
    dates = np.flatnonzero(p.off & ~np.roll(p.off, 1))
    start = dates[-1]
    assert p.days[start] == "2026-10-13" and p.off[start:].all()
    old = read("starts", ROOT)
    old = old[(old.width == 0) & old["first"].between(p.days[start], p.days[p.nov])].set_index(
        ["name", "method", "first"]
    )
    obs = []
    for i in range(start, p.nov + 1):
        for key in models:
            plan = s.plan(c.Spec.parse(key), start=i)
            for mode in ("open", "quote"):
                paths = g.rp.results(s, plan, mode)
                stats = g.rp.metrics(paths, i, p.t)
                if i == start:
                    for period in ("Nov+", "Dec"):
                        v = g.rp.metrics(paths, *p.windows[period])
                        for k in ("ret", "dd", "trades", "turn"):
                            close(v[k], z[mode].at[(key, period), k])
                if key in known:
                    close(stats["ret"], old.at[(key, mode, p.days[i]), "ret"])
                obs.append(dict(name=key, method=mode, first=p.days[i], **stats))
    data = save(root, "entry", obs)
    summary = []
    for mode, b in data.groupby("method"):
        t = b[b.name == BASE].set_index("first")
        for key, row in b.groupby("name"):
            y = row.set_index("first")
            assert len(y) == 15 and y.index.equals(t.index)
            delta = y.ret - t.ret
            summary.append(
                dict(
                    name=key,
                    method=mode,
                    starts=len(y),
                    ahead=int((delta > 1e-10).sum()),
                    both=int(((delta > 1e-10) & (y.dd >= t.dd - 1e-10)).sum()),
                    positive=int((y.ret > 0).sum()),
                    median=y.ret.median(),
                    worst=y.ret.min(),
                    median_edge=delta.median(),
                    low_edge=delta.min(),
                    high_edge=delta.max(),
                    worst_day=delta.idxmin(),
                    best_day=delta.idxmax(),
                )
            )
    save(root, "entry_summary", summary)


def bias(daily, models, p):
    old = bias20.prior_grid()
    main = read("daily", ROOT).set_index("day").drop(columns=[a.name for a in g.BASES.values()])
    joined = pd.concat([old, main, daily.add_prefix("switch.")], axis=1)
    assert joined.shape == (115, 9156) and joined.columns.is_unique
    result = g.sw.describe(daily, joined, 22, ANCHOR, {n: daily[n] for n in models})
    # A short common-date diagnostic for the previous 78 fund universe checks.
    other = bias20.prior_diagnostic()
    extra = pd.concat([joined.loc[other.index], other], axis=1)
    assert extra.columns.is_unique and np.isfinite(extra.to_numpy()).all()
    for tag, mat, k in [
        ("defense_days", daily.loc[p.off[p.july :]], ANCHOR),
        ("inc19", extra, "switch." + ANCHOR),
    ]:
        arr = mat.to_numpy()
        row = overfit.report_line(arr, int(mat.columns.get_loc(k)), 22)
        result[tag] = dict(
            line=row, days=len(mat), **overfit.cscv_pbo(arr), eff=overfit.effective_trials(arr)
        )
        print(tag, row, flush=True)
    return result


def sizes(z):
    rows = []
    main = read("specs", ROOT).query("control=='main'")
    for mode, b in z.items():
        for period in ("H2", "Q4", "Nov+", "Dec"):
            u = b.xs(period, level="period")
            for n, group in main.groupby("n"):
                five = [c.Spec(row.signal, row.rule, 5).name for row in group.itertuples()]
                a = u.loc[group.name].reset_index(drop=True)
                ref = u.loc[five].reset_index(drop=True)
                assert len(a) == 108
                rows.append(
                    dict(
                        method=mode,
                        period=period,
                        n=n,
                        ret=a.ret.median(),
                        dd=a.dd.median(),
                        edge=(a.ret - ref.ret).median(),
                        dd_edge=(a.dd - ref.dd).median(),
                        ahead=int((a.ret > ref.ret + 1e-10).sum()),
                        safer=int((a.dd > ref.dd + 1e-10).sum()),
                        both=int(((a.ret > ref.ret + 1e-10) & (a.dd >= ref.dd - 1e-10)).sum()),
                    )
                )
    return rows


def run(root):
    digest = reg.lock()
    s = c.Research(h.market())
    p = s.p
    z = {m: read(m).set_index(["name", "period"]).sort_index() for m in MODES}
    prior = [a.name for a in focus20.shortlist()]
    gate = scored(z, prior)
    save(root, "screen", gate.reset_index())
    winners = gate[gate.both].index.to_list()
    # Include the union for entry-date and DSR diagnostics. The primary gate
    # above and the decision log below still report the intersection.
    audited = gate[gate.open | gate["quote"]].index.to_list()
    names = list(dict.fromkeys(prior + audited))
    assert len(prior) == 33 and set(names) <= set(NAMES)
    print(
        "pass", gate[["open", "quote", "lag", "both", "three"]].sum().to_dict(), winners, flush=True
    )
    daily, checks, clean = verify(p, z)
    sel = fit_checks(p, daily)
    save(root, "choices", sel, structured=True)
    print("fit", [(k, v["name"]) for k, v in sel.items()], flush=True)
    save(root, "walk", walk(s, sel, z))
    save(root, "by_size", sizes(z))
    compare_entry(s, z, names, set(prior), root)
    save(root, "bias", bias(daily, names, p), structured=True)
    save(
        root,
        "checks",
        dict(
            input_hash=digest,
            replayed=len(NAMES),
            prior_checks=34 * len(PERIODS) * (10 + 13 + 10),
            verified_stats=checks,
            attack_days_equal=clean,
            prior=prior,
            diagnostics=names,
            open_and_quote=winners,
        ),
        structured=True,
    )
    print("verified", checks, clean, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Use normal mode for checks")
    if args.write:
        run(HERE)
    else:
        with tempfile.TemporaryDirectory(prefix="gbrc_check22_") as folder:
            path = Path(folder)
            run(path)
            reg.compare(path, [item.name for item in path.iterdir()])
