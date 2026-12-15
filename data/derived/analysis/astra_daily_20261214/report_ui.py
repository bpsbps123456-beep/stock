"""Pack an offline Korean review workbook with no remote assets or browser storage."""

import json
import numpy as np
import pandas as pd
from market import HERE, END, OCT, WIN, MIN, ET, prior, read, Trade, dates, lock_inputs
from rules import Engine, metrics, join, Spec
from account import Clock
from audit import locks
from danger import opportunities, review_inputs
from stops import pair
from rules import BASE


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
    learned = ledger("learn_ledger")
    ai = ledger("ai_ledger")
    a = ledger("adapt_ledger")
    v3 = ledger("current_ledger")
    o = ledger("forward_ledger")
    pair = prior.references(e.m)["lag1"]
    mix = [join([x for x in pair["b50"] if x.plan >= OCT], a[f"small_d{n}"]) for n in (20, 40, 60)]
    books = {
        "base": [st["base_lag1"]],
        "b50": [pair["b50"]],
        "r1": [pair["r1"]],
        "wide": [st["wide_lag1"]],
        "sl125": [st["sl125_lag1"]],
        "v3": [v3["lag1_v3"]],
        "vbase": [v3["lag1_base"]],
        "v125": [v3["lag1_sl125"]],
        "vwide": [v3["lag1_wide"]],
        "vd": [v3[f"lag1_d{n}"] for n in (20, 40, 60)],
        "d": [a[f"small_d{n}"] for n in (20, 40, 60)],
        "dB": mix,
        "combine": [st["base_b50_lag1"]],
        "top": [st["wide_b50_lag1"]],
        "risk": [warn["chat_1"]],
        "ridge": [learned["ridge_1"]],
        "mean": [learned["average_1"]],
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
            if lo < OCT and name in ("d", "dB", "vd", "fixed", "move"):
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


def interactive_book(e):
    """One account for any combination of the user's choices. Keep new entries and skipped signals."""
    votes = review_inputs()
    _, opts = opportunities(e, votes, 1)
    raw = read("warning_inputs.csv")
    pos = {plan: i for i, plan in enumerate(raw.plan)}
    events = e.candidates(BASE)
    ts = np.array([s.t for s in events])
    assert np.all(np.diff(ts) > 0)
    menu = ("EXIT", "KEEP", "WIDEN")
    rows = []
    for i, s in enumerate(events):
        x = pair(e, s, BASE.sl)
        alternatives = [opts[s.t][k] for k in menu] if s.t in opts else [x]
        items = []
        for y in alternatives:
            next_idx = int(ts.searchsorted(y.exit))
            assert next_idx > i
            items.append([next_idx, y.ret(e.m), y.ret(e.m, OCT) if y.entry < OCT else None])
        rows.append(
            [
                pos[s.t] if s.t in opts else -1,
                0 if x.entry < OCT else 1 if x.entry < WIN["M12"][0] else 2,
                items,
            ]
        )
    summary = read("learn_accounts.csv").query("delay==1")
    known = read("learn_votes.csv").set_index("plan")
    for k in ("chat", "gemma", "EXIT", "KEEP", "WIDEN", "average", "ridge"):
        if k in menu:
            choices = [menu.index(k)] * len(raw)
        else:
            table = known if k in ("average", "ridge") else votes.set_index("plan")
            choices = [menu.index(act) for act in table.loc[raw.plan, k]]
        for win, usable in {"Q3": (0,), "Q4": (1, 2), "M12": (2,), "H2": (0, 1, 2)}.items():
            start = 0
            total = 1
            n = 0
            while start < len(rows):
                card, group, acts = rows[start]
                start, r, q3 = acts[choices[card] if card >= 0 else 0]
                if group in usable:
                    n += 1
                    total *= 1 + (q3 if win == "Q3" else r)
            ref = summary[(summary.group == k) & (summary.window == win)].iloc[0]
            assert n == ref.n and abs(total - 1 - ref["cum"]) < 1e-9
    return rows


def records(df):
    return json.loads(df.to_json(orient="records", double_precision=9))


def session_views(carry):
    """Show where the forecast, the actual signal and the subsequent test fall in time."""
    if not (HERE / "extra_pairs.csv").is_file():
        return []
    from holdout import CUT, OPEN, CLOSE, LAST

    initial = pd.concat([read("open_prices.csv"), read("finish_prices.csv")])
    entry = read("extra_pairs.csv").iloc[0]
    event = int(entry.entry)

    def freeze(bars, start, end, label, marks, levels):
        data = bars[(bars.t >= start) & (bars.t < end)]
        assert int(data.t.iloc[0]) == start and len(data)
        points = [[0, float(data.o.iloc[0])]]
        for row in data.itertuples():
            points.append([int((row.t + MIN - start) // MIN), float(row.c)])
        return dict(
            label=label,
            points=points,
            clock=int((start // MIN + 540) % 1440),
            marks=[
                [int((t - start) // MIN), float(data.loc[data.t == t, "o"].iloc[0]), name]
                for t, name in marks
            ],
            levels=levels,
        )

    ref = [float(entry.paid), float(entry.paid - 1.5 * entry.atr)]
    views = [
        freeze(
            initial, CUT, LAST, "하루 전체", [(OPEN, "개장"), (CLOSE, "마감"), (event, "진입")], []
        ),
        freeze(initial, event, LAST, "첫 진입 후 44분", [], [*ref, float(entry.tight_sold)]),
    ]
    if carry and carry["done"]:
        from carry import load_data
        from carry_lock import START

        z, _ = load_data()
        at = int(z[z.t >= START].t.iloc[0])
        ends = [v["when"] or carry["when"] for v in carry["variants"].values()]
        last = pd.Timestamp(max(ends), tz="Asia/Seoul").value
        # Include the opening observation for a next-open exit, not the rest of that window.
        end = max(at + MIN, last)
        views.append(freeze(z, at, end, "추가 판단 후", [], ref))
    return views


def payload():
    lock_inputs()
    verify = locks()
    e = Engine(prior.tape("SOXS"))
    w = curves(e)
    assert len(w["Q4"]["labels"]) == 52
    day = read("daily_outcomes.csv")
    case = read("stop_decisions.csv")
    case = case[case.why == "stop"].copy()
    fields = "status first_eligible previous_warning choice same_entry in_account"
    details = read("warning_reach.csv")
    case = case.merge(details[["plan", *fields.split()]], on="plan", validate="1:1")
    assert len(case) == 104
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
            [
                "base",
                "b50",
                "r1",
                "base_b50",
                "sl125",
                "wide",
                "wide_b50",
                "always_stop",
                "gemma_stop",
                "chat_stop",
            ]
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
    extra = overview = None
    if (HERE / "extra_direction.csv").exists():
        extra = records(read("extra_direction.csv"))
        overview = records(read("extra_day.csv"))
    elif (HERE / "extra_open.csv").exists():
        extra = records(read("extra_open.csv"))
    bids = pd.DataFrame(columns=cols)
    if (HERE / "bid_accounts.csv").exists():
        bids = read("bid_accounts.csv").query("window=='Q4'").rename(columns={"case": "rule"})
    review = read("learn_accounts.csv").query("window in ('Q4','M12','H2','Q3') and delay == 1")
    decisions = review[(review.window == "Q4") & review.group.isin(("chat", "WIDEN"))].copy()
    decisions["group"] = "warn_" + decisions["group"]
    decisions["rule"] = "lag1"
    versions = {"v3": "v3", "base": "vbase", "sl125": "v125", "wide": "vwide", "daily": "vd"}
    added = read("current.csv")
    added = added[added.rule.isin(versions)].rename(columns={"case": "rule_id", "rule": "group"})
    added["group"] = added.group.map(versions)
    for row in added[added.rule_id == "lag1"].itertuples():
        line = w[row.window]["lines"][row.group]
        assert abs(line["cum"] - row.cum) < 1e-9 and abs(line["dd"] - row.mdd) < 1e-9
    added = added[added.window == "Q4"].rename(columns={"rule_id": "rule"})
    carry = (
        json.loads((HERE / "carry_results.json").read_bytes())
        if (HERE / "carry_results.json").exists()
        else None
    )
    obj = dict(
        curves=w,
        cards=quiz(e),
        events=interactive_book(e),
        daily=records(
            day["id period start end paid sold chat gemma logit score hour ret rth".split()]
        ),
        stops=records(
            case[
                (
                    "period start finish paid actual wide wide_end off off_why off_end recovered first_recovery after240 peak trough history duration elapsed wtime "
                    + fields
                ).split()
            ]
        ),
        costs=records(pd.concat([d[cols], avg[cols], bids[cols], added[cols], decisions[cols]])),
        warnings=records(review),
        direction=records(scores),
        groups=records(read("selection.csv")),
        moving=read("forward.csv")
        .query("window=='Q4' and rule=='rolling'")
        .set_index("group")["cum"]
        .to_dict(),
        extra=extra,
        overview=overview,
        carry=carry,
        session_views=session_views(carry),
        carry_quotes=(records(read("case_end.csv")) if (HERE / "case_end.csv").exists() else []),
        pairings=(
            records(
                read("extra_pairs.csv")[
                    "start paid actual why tight tight_why wide wide_why off off_why first_recovery".split()
                ]
            )
            if (HERE / "extra_pairs.csv").exists()
            else []
        ),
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
