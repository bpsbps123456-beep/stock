"""Pack an offline Korean review workbook with no remote assets or browser storage."""

import json
import numpy as np
import pandas as pd
from market import HERE, END, OCT, WIN, MIN, ET, prior, read, Trade, dates, lock_inputs
from rules import Engine, metrics, join, Spec
from account import Clock
from audit import locks


def ledger(name):
    table = read(name + ".csv")
    return {
        key: [
            Trade(k, r.rule, r.plan, r.entry, r.exit, r.paid, r.sold, r.reason, r.tie)
            for k, r in enumerate(g.itertuples())
        ]
        for key, g in table.groupby("book")
    }


def curves(e):
    c = Clock(e.m)
    st = ledger("stress_ledger")
    warn = ledger("warning_ledger")
    ai = ledger("ai_ledger")
    a = ledger("adapt_ledger")
    o = ledger("forward_ledger")
    pair = prior.references(e.m)["lag1"]
    mix = [join([x for x in pair["b50"] if x.plan >= OCT], a[f"small_d{n}"]) for n in (20, 40, 60)]
    books = {
        "base": [st["base_lag1"]],
        "b50": [pair["b50"]],
        "r1": [pair["r1"]],
        "wide": [st["wide_lag1"]],
        "d": [a[f"small_d{n}"] for n in (20, 40, 60)],
        "dB": mix,
        "combine": [st["base_b50_lag1"]],
        "top": [st["wide_b50_lag1"]],
        "risk": [warn["chat_1"]],
        "atRisk": [warn["WIDEN_1"]],
        "gem": [ai["gemma_stop"]],
        "chat": [ai["chat_stop"]],
        "valid": [st["always_stop_lag1"]],
        "fixed": [o["all_fixed"]],
        "move": [o["all_rolling"]],
        "off": [e.simulate(Spec(sl=0))],
    }
    out = {}
    dates_all = dates()
    for key in ("Q4", "M12", "Nov+", "Q3", "H2"):
        lo, hi = WIN[key]
        take = (dates_all >= lo) & (dates_all < hi)
        stamp = [
            pd.Timestamp(int(t), tz="UTC").tz_convert(ET).strftime("%m/%d") for t in dates_all[take]
        ]
        at = (e.horizons[take] - c.t[0]) // MIN
        items = {}
        for name, paths in books.items():
            if lo < OCT and name in ("d", "dB", "fixed", "move"):
                continue
            clipped = [[x for x in book if lo <= x.entry < hi] for book in paths]
            path = c.portfolio(clipped)
            y = c.stats(path, lo, hi)
            nav = path[0][at]
            assert abs(nav[-1] - 1 - y["cum"]) < 1e-9
            stats = [metrics(e.m, b, lo, hi) for b in clipped]
            items[name] = {
                "v": [100, *np.round(nav * 100, 4)],
                "cum": y["cum"],
                "dd": y["mdd"],
                "n": sum(i["n"] for i in stats),
                "pending": sum(i["pending"] for i in stats),
                "multi": len(paths) > 1,
                "c10": np.mean([p["cost10"] for p in stats]),
                "c25": np.mean([p["cost25"] for p in stats]),
            }
        out[key] = dict(labels=["시작", *stamp], lines=items)
    return out


def sampled(m, a, b, px, n):
    if a >= b:
        return []
    ticks = np.arange(m.ends.searchsorted(a), m.ends.searchsorted(b, "right"))
    if not len(ticks):
        return []
    indices = []
    for group in np.array_split(ticks, min(n, len(ticks))):
        levels = m.c[group]
        indices.extend([group[levels.argmin()], group[levels.argmax()]])
    idx = sorted(set([ticks[0], *indices, ticks[-1]]))
    return [[int((m.ends[i] - a) // MIN), round(100 * (m.c[i] / px - 1), 4)] for i in idx]


def quiz(e):
    m = e.m
    warnings = read("warning_outcomes.csv").query("delay==1").set_index("id")
    raw = read("warning_inputs.csv")
    d = read("stop_decisions.csv").set_index("plan")
    cards = []
    for w in raw.itertuples():
        y = warnings.loc[w.id]
        x = d.loc[w.plan]
        a = max(w.cutoff - 100 * MIN, x.entry - 20 * MIN)
        start = w.cutoff
        end = x.wide_exit if y.ready else x.exit
        # No post-cutoff statistic controls the horizontal or vertical axes of the locked view.
        chart = sampled(m, a, start, x.paid, 110)
        assert np.isclose(chart[-1][1], y.check_return * 100, atol=0.0001)
        after = sampled(m, start, min(END, end), x.paid, 135)
        obs = json.loads(w.packet)
        data = dict(
            known=obs,
            pnl=y.check_return,
            sl=x.atr * 1.5 / x.paid,
            before=chart,
            after=after,
            buy=int((x.entry - a) // MIN),
            span=int((start - a) // MIN),
            post=int((min(end, END) - start) // MIN),
            paid=x.paid,
            warning=y.warning,
            opening=y.opening,
            ready=bool(y.ready),
            chat=y.chat,
            gemma=y.gemma,
            result=[y.early, y.original, y.wide] if y.ready else [None, y.original, None],
            finish=[y.executed, x.finish, x.wide_end] if y.ready else [None, x.finish, None],
            why=["early", x.why, x.wide_why] if y.ready else ["", x.why, ""],
        )
        cards.append(data)
    return cards


def records(df):
    return json.loads(df.to_json(orient="records", double_precision=9))


def payload():
    lock_inputs()
    verify = locks()
    e = Engine(prior.tape("SOXS"))
    w = curves(e)
    assert len(w["Q4"]["labels"]) == 52
    day = read("daily_outcomes.csv")
    case = read("stop_decisions.csv")
    case = case[case.why == "stop"].copy()
    case["period"] = np.where(case.entry >= OCT, "Q4", "Q3")
    case["history"] = [sampled(e.m, r.entry, r.off_exit, r.paid, 170) for r in case.itertuples()]
    case["duration"] = (case.off_exit - case.entry) // MIN
    case["elapsed"] = (case.exit - case.entry) // MIN
    case["wtime"] = (case.wide_exit - case.entry) // MIN
    d = read("stress.csv")
    cols = "group rule cum mdd n".split()
    d = d[
        (d.window == "Q4")
        & d.group.isin(
            ["base", "b50", "r1", "base_b50", "wide", "wide_b50", "always_stop", "gemma_stop"]
        )
    ]
    d = d[d.rule.isin(["lag1", "regular", "ask_tick", "lag5", "hybrid", "manual"])]
    avg = read("mean_lookback.csv")
    avg = avg[(avg.window == "Q4") & avg.group.isin(["small", "small_b50"])].rename(
        columns={"case": "rule"}
    )
    avg["n"] = None
    scores = read("directions.csv").query("horizon=='open' and window in ('H2','Q3','Q4','M12')")
    day["period"] = np.where(day.cutoff >= OCT, "Q4", "Q3")
    extra = None
    if (HERE / "extra_direction.csv").exists():
        extra = records(read("extra_direction.csv"))
    obj = dict(
        curves=w,
        cards=quiz(e),
        daily=records(
            day["id period start end paid sold chat gemma logit score hour ret rth".split()]
        ),
        stops=records(
            case[
                "period start finish paid actual wide wide_end off off_why off_end recovered first_recovery after240 peak trough history duration elapsed wtime".split()
            ]
        ),
        costs=records(pd.concat([d[cols], avg[cols]])),
        direction=records(scores),
        groups=records(read("selection.csv")),
        moving=read("forward.csv")
        .query("window=='Q4' and rule=='rolling'")
        .set_index("group")["cum"]
        .to_dict(),
        extra=extra,
        inputs=verify["inputs_manifest.json"],
    )
    return obj


if __name__ == "__main__":
    obj = payload()
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    html = (HERE / "review.html.in").read_text(encoding="utf-8").replace("@@DATA@@", raw)
    assert len(obj["cards"]) == 65 and len(obj["stops"]) == 104 and len(obj["daily"]) == 113
    assert "@@DATA@@" not in html and len(html.encode()) < 10000000
    (HERE / "review.html").write_bytes(html.encode())
    print("offline report", len(html.encode()), "bytes")
