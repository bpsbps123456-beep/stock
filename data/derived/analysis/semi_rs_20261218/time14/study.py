"""Run after capture.py and context_data.py. Files are relative to this directory."""

from collections import OrderedDict

import numpy as np
import pandas as pd

from prices import (
    SRC,
    CLOCKS,
    PRE,
    DAY,
    ZONES,
    aligned,
    book,
    kst,
    minute,
    output,
    quotes,
    read,
    read_inputs,
    manifest,
    LOCK,
    PATH,
)
from signals import predict, exits
from wallet import Legs, run, ledger, grid, usable
from performance import (
    apply,
    as_frame,
    attribution,
    BASE,
    T1,
    forward_summary,
    groups,
    paired,
    periods,
    scores,
    selections,
    stats,
    total,
    dd,
)

# All clocks belong to the fixed grid. This shortlist is for diagnostics after seeing the data.
EXAMPLES = [
    BASE,
    T1,
    "OPEN_HOLD",
    "C0405_F23",
    "C0500_F23",
    "C0830_F23",
    "ZP1_F23",
    "C0405_F20",
    "M0500_F23",
    "C2100_F23",
    "C0000_F23",
    "R0945_F23",
    "R0953_F23",
    "OPEN_F20",
    "OPEN_F23at27",
    "OPEN_F27",
]
MODES = OrderedDict(
    [
        ("mid", {}),
        ("ask", {"mode": "ask"}),
        ("cross", {"mode": "cross"}),
        ("print", {"mode": "print"}),
        ("delay", {"mode": "delay"}),
        ("settle", {"mode": "settle"}),
        ("ask05", {"mode": "ask", "cap": 0.005}),
        ("ask20", {"mode": "ask", "cap": 0.02}),
        ("replay", {"live": True}),
        ("replayAsk", {"live": True, "mode": "ask"}),
        ("replayCross", {"live": True, "mode": "cross"}),
    ]
)


def baseline(b, data):
    r = read(SRC / "flow23/rank1_daily.csv").set_index("entry")
    actual = data.loc[r.index]
    for k, v in [(BASE, "model"), (T1, "T1"), ("OPEN_HOLD", "hold")]:
        np.testing.assert_allclose(actual[k], r[v], atol=6e-11, rtol=0)
    target = pd.read_csv(SRC / "comparison.csv", index_col=0)
    np.testing.assert_allclose(data[T1].to_numpy(), target.loc[data.index, "K1_T1"], atol=1e-9, rtol=0)
    assert b.a.ticker.iloc[41:].tolist() == r.ticker.tolist()


def key(clock, move=False):
    if clock == "OPEN":
        return BASE
    if minute(clock) < 0:
        return ("M" if move else "C") + clock + "_F23"
    return "R" + clock + "_F23"


def clocks(b, menu, views):
    dates = b.a.e
    rows = []
    for c in CLOCKS:
        s = key(c)
        take = run(menu[s], True)
        pre = c in DAY + PRE
        zone = next((k for k, seq in ZONES.items() if c in seq), "Open")
        for period, mask in periods(dates).items():
            q = b.x["0930" if c == "OPEN" else c].loc[mask]
            qual = usable(q, "2", 0.01)
            adv = take["early_buy"][mask] > 0
            x = take["ret"][mask]
            base = views["mid"].loc[mask, BASE]
            use = c if c != "OPEN" else "0930"
            detail = dict(
                window=period,
                clock=c,
                group=zone,
                strategy=s,
                winter=kst("2026-12-23", c).strftime("%H:%M"),
                summer=kst("2026-07-01", c).strftime("%H:%M"),
                days=int(mask.sum()),
                two_sided=q.gap2.notna().sum(),
                below_cap=int(qual.sum()),
                eligible=int(b.ready[use][mask].sum()),
                prints=b.op.loc[mask, minute(use)].notna().sum(),
                advanced=adv.sum(),
                allocation=take["early_buy"][mask].mean(),
                gain=(x > 0).sum(),
                better=(x > base.to_numpy() + 1e-10).sum(),
                worse=(x < base.to_numpy() - 1e-10).sum(),
                mdd=dd(x),
                delta_pp=(total(x) - total(base)) * 100,
                median_bps=q.gap2[adv].median() * 10000 if adv.any() else np.nan,
            )
            for mode, v in views.items():
                detail[mode] = total(v.loc[mask, s])
            detail["rotate"] = total(views["mid"].loc[mask, key(c, True)]) if pre else np.nan
            rows.append(detail)
    return pd.DataFrame(rows)


def exit_grid(dates, views):
    """Every feasible exit at each of the 34 fixed entry clocks. Identical capital to the full grid."""
    fixed = {key(c).split("_")[0]: c for c in CLOCKS}
    labels = [name for name in views["mid"] if name.split("_")[0] in fixed]
    tables = []
    for window, mask in periods(dates).items():
        if window.endswith("_switch"):
            continue
        data = pd.DataFrame(
            {
                mode: total(views[mode].loc[mask, labels])
                for mode in ("mid", "ask", "cross", "print", "replayCross")
            }
        )
        data.insert(0, "rule", [s.split("_")[1] for s in labels])
        data.insert(0, "clock", [fixed[s.split("_")[0]] for s in labels])
        data.insert(0, "window", window)
        assert set(data.clock) == set(CLOCKS) and data.rule.nunique() == 20
        tables.append(data)
    return pd.concat(tables, ignore_index=True)


def observations(b, menu, views):
    rows = []
    for c in DAY + PRE:
        s = key(c)
        q = b.x[c]
        t = pd.DataFrame(run(menu[s], True))
        t.insert(0, "clock", c)
        t.insert(0, "ticker", b.a.ticker)
        t.insert(0, "e", b.a.e)
        t["kst"] = [kst(e, c).isoformat() for e in b.a.e]
        t["feed"] = q.feed
        t["book_age_s"] = q.age2
        t["bid"] = q.bid2
        t["ask"] = q.ask2
        t["spread"] = q.gap2
        t["signal"] = b.a.forecast
        t["opening"] = b.a.open
        t["reference"] = views["mid"][BASE].to_numpy()
        t["ask_ret"] = views["ask"][s].to_numpy()
        t["cross_ret"] = views["cross"][s].to_numpy()
        t["delta_pp"] = (t.ret - t.reference) * 100
        t["state"] = np.select(
            [~b.ready[c], t.open_free.lt(1e-10), q.gap2.isna(), q.gap2.gt(0.01)],
            ["unlocked", "held", "no_book", "wide"],
            default="advanced",
        )
        assert (t.state.eq("advanced") == t.early_buy.gt(0)).all()
        rows.append(t)
    return pd.concat(rows, ignore_index=True)


def conditional_wait(b, f, views):
    # Supplement: when waiting for the actual decision, the earliest entry is 09:54.
    a = b.a
    d = pd.DataFrame(dict(e=a.e, ticker=a.ticker, forecast=f.F23, replay=f.J23))
    for tag, signal in [("SIP", f.F23), ("replay", f.J23)]:
        ok = signal.le(0)
        d["wait_" + tag] = np.where(ok, a["next"] / a.o24 - 1, 0.0)
        q, y = b.x["0954"], b.y["0930"]
        traded = ok & q.gap2.notna()
        close = y.bid1.where(y.gap1.notna(), b.old_op[1])
        assert close[traded].notna().all()
        d["wait_cross_" + tag] = np.where(traded, close / q.ask2 - 1, 0.0)
    d["open"] = views["mid"][BASE].to_numpy()
    return d


def risk(views, shortlist, menu):
    # For equal constant spreads treat every round trip as two transactions, even same-name trades.
    rows = []
    for w, mask in periods(views["mid"].index).items():
        if w not in ("Q4", "Nov+", "Nov", "Dec", "last5"):
            continue
        for s in shortlist:
            for mode, df in views.items():
                r = df.loc[mask, s].to_numpy()
                base = df.loc[mask, BASE].to_numpy()
                for fee in (0, 0.001, 0.0025) if mode == "mid" else (0,):
                    idle = menu[s].idle[mask] if fee else 0.0
                    path = (1 + r - idle) * (1 - fee) / (1 + fee) + idle - 1
                    ref = (1 + base) * (1 - fee) / (1 + fee) - 1
                    rows.append(
                        dict(
                            window=w,
                            strategy=s,
                            mode=mode,
                            one_way=fee,
                            ret=total(path),
                            mdd=dd(path),
                            benchmark=total(ref),
                            diff_pp=100 * (total(path) - total(ref)),
                        )
                    )
    return pd.DataFrame(rows)


def repeated(a, menu):
    """Net a same-symbol carry when no shares were sold and the new rule would just replace them."""
    rows = []
    for key in (BASE, "C0405_F23", "C0500_F23", "ZP1_F23"):
        leg = menu[key]
        for name, mask in periods(a.e).items():
            if name not in ("Nov+", "Nov", "Dec", "Q4"):
                continue
            ticker = a.ticker[mask].to_numpy()
            held = leg.part[mask][:-1] == 0
            same = held & (ticker[1:] == ticker[:-1])
            proceeds = 1 + run(leg)[mask]
            for fee in (0.001, 0.0025):
                exit_cost = fee * ~np.r_[same, False]
                entry_cost = fee * ~np.r_[False, same]
                value = np.prod(proceeds * (1 - exit_cost) / (1 + entry_cost)) - 1
                gross = np.prod(proceeds * (1 - fee) / (1 + fee)) - 1
                rows.append(
                    dict(
                        window=name,
                        strategy=key,
                        fee=fee,
                        pairs=int(same.sum()),
                        symbols=" ".join(ticker[1:][same]),
                        gross_turnover=gross,
                        netted=value,
                    )
                )
    return pd.DataFrame(rows)


def separate_sleeves(a, op, cl, signals):
    """Extra check: three independently funded ranks, no transfers or daily rebalancing."""
    rows = []
    for name in ("F23", "T1"):
        for c in ("OPEN", "0405", "0500", "0830"):
            paths = []
            for rank in (1, 2, 3):
                x = a["rank"] == rank
                r = a.loc[x].reset_index(drop=True)
                o = aligned(op, r)
                s = exits(r, o, signals.loc[x].reset_index(drop=True))[name]
                sale = s.price * s.fraction + r["next"].to_numpy() * (1 - s.fraction)
                free = np.r_[1.0, (s.price * s.fraction / sale)[:-1]]
                if c != "OPEN":
                    assert all(
                        kst(day, c) >= pd.Timestamp(lock)
                        for day, lock in zip(r.e, r.locked)
                        if pd.notna(lock)
                    )
                pre = o[minute(c)].to_numpy() if c != "OPEN" else r.open.to_numpy()
                buy = np.where(np.isfinite(pre), pre, r.open)
                paths.append(sale * (free / buy + (1 - free) / r.open.to_numpy()) - 1)
            for period, mask in periods(r.e).items():
                gross = total(np.array(paths).T[mask])
                rows.append(
                    dict(
                        window=period,
                        method=name,
                        clock=c,
                        first=gross[0],
                        second=gross[1],
                        third=gross[2],
                        equal=gross.mean(),
                        half=gross @ [0.5, 0.25, 0.25],
                    )
                )
    return pd.DataFrame(rows)


def two_times(menu, dates, mode):
    """After inspecting both winners, try two simple combinations. Do not feed them to the selector."""
    records = []
    for exit_rule in ("F23", "T1"):
        first, second = (menu["C" + c + "_" + exit_rule] for c in ("0405", "0500"))
        bench = run(menu["OPEN_" + exit_rule])
        for k in ("locked", "part", "sell", "sale", "moved"):
            np.testing.assert_array_equal(getattr(first, k), getattr(second, k))
        for policy in ("0405", "0500", "split", "retry"):
            weight = {"0405": 1.0, "0500": 0.0, "split": 0.5, "retry": first.advance}[policy]
            legs = Legs(
                weight * first.free + (1 - weight) * second.free,
                first.locked,
                weight * first.advance + (1 - weight) * second.advance,
                first.part,
                first.sell,
                first.sale,
                first.moved,
                first.idle,
            )
            detail = run(legs, True)
            np.testing.assert_allclose(ledger(legs), detail["ret"], rtol=0, atol=1e-12)
            for w, mask in periods(dates).items():
                r = detail["ret"][mask]
                records.append(
                    dict(
                        exit_rule=exit_rule,
                        policy=policy,
                        mode=mode,
                        window=w,
                        days=int((detail["early_buy"][mask] > 0).sum()),
                        ret=total(r),
                        benchmark=total(bench[mask]),
                        mdd=dd(r),
                    )
                )
    return records


def compute():
    a, op, cl = read_inputs()
    f = predict(a, op, cl)
    b = book(a, op, cl, quotes())
    sig = f[f["rank"] == 1].reset_index(drop=True)
    output(f, "signals")
    menu, sell = grid(b, sig)
    raw = as_frame(menu, b.a.e)
    baseline(b, raw)
    for k, legs in menu.items():
        np.testing.assert_allclose(raw[k], ledger(legs), atol=1e-12, rtol=0, err_msg=k)
    paths, plan = selections(raw)
    output(plan, "decisions")
    main = scores(raw)
    output(main, "grid", True)
    print("input", manifest.sha12(manifest.verify(LOCK)), manifest.sha12(manifest.verify(PATH)))
    print("menu", {k: len(v) for k, v in groups(raw).items()})
    print(main.loc[EXAMPLES, ["Q4", "Nov+", "Nov", "Dec", "last5"]].round(4))
    diag = stats(raw)
    output(diag, "overfit")
    print(diag.to_string(index=False))
    # Include the ex-post high, the monthly winners and examples with their contributions.
    picks = list(
        dict.fromkeys(
            EXAMPLES
            + plan.loc[plan.path.str.contains("-0-"), "choice"].tolist()
            + diag.best.tolist()
            + [main[k].idxmax() for k in ("Nov+", "Nov", "Dec", "last5")]
        )
    )
    modes, forward, checks = {}, {}, []
    for name, opts in MODES.items():
        choices = menu if name == "mid" else grid(b, sig, **opts)[0]
        checks.extend(two_times(choices, b.a.e, name))
        modes[name] = raw if name == "mid" else as_frame(choices, b.a.e)
        forward[name] = apply(choices, paths, b.a.e)
        forward[name][BASE] = modes[name][BASE]
    output(pd.DataFrame(checks), "two_times")
    output(forward_summary(forward), "forward")
    output(forward["mid"], "walk_daily", True)
    output(clocks(b, menu, modes), "clocks")
    output(exit_grid(b.a.e, modes), "exit_grid")
    output(observations(b, menu, modes), "entries")
    output(conditional_wait(b, sig, modes), "wait")
    output(separate_sleeves(a, op, cl, f), "sleeves")
    output(risk(modes, picks, menu), "risk")
    output(repeated(b.a, menu), "carry")
    output(attribution(raw, b.a, picks), "contributions")
    hist = raw.loc[:, picks].copy()
    hist.insert(0, "ticker", b.a.ticker.to_numpy())
    output(hist, "daily", True)
    intervals, mult = paired(raw, picks)
    output(intervals, "intervals")
    output(mult, "scan")
    print(mult.to_string(index=False))
    print(
        forward_summary(forward)
        .query("mode=='mid' and window in ['Nov+','Dec']")
        .round(4)
        .to_string(index=False)
    )
    return raw


if __name__ == "__main__":
    compute()
