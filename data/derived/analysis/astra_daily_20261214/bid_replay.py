"""Can the target and stop be supported by a sellable price in the same minute?
Preserve each existing decision. Do not use execution prices to select rules.
"""

from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pandas as pd
from market import MIN, END, INF, OCT, WIN, read, save, prior, lock_inputs
from rules import Engine, BASE, Spec, join, rows, metrics
from bid_data import TapeBids, STOP_SET, b50_rows
from stress import offers, single, peers
from account import Clock
from adapting import replay, LENS
from forecasts import Decisions, locked
from danger import review_inputs
from replay import resolve, thresholds

METHODS = ("confirmed", "next")


def compare(left, right):
    assert len(left) == len(right), (len(left), len(right))
    for a, b in zip(left, right):
        assert (a.plan, a.entry, a.exit, a.why) == (b.plan, b.entry, b.exit, b.why), (a, b)
        assert abs(a.paid - b.paid) < 1e-7
        assert a.exit == INF or abs(a.sold - b.sold) < 1e-7


def orders(e, tape):
    m = e.m
    ask = offers(tape.base)
    stream = e.candidates(BASE)
    assert all(m.t[x.i] in ask for x in stream)
    core = {}
    for sl in STOP_SET:
        spec = Spec(sl=sl)
        reference = single(e, spec, "ask_tick", ask)
        assert len(stream) == len(reference)
        out = []
        for a, b in zip(stream, reference):
            paid, _, tick = ask[m.t[a.i]]
            assert (a.t, m.t[a.i]) == (b.plan, b.entry) and abs(paid - b.paid) < 1e-8
            stop = np.floor((paid - sl * a.risk) / tick) * tick if sl else -np.inf
            goal = np.ceil((paid + 4.5 * a.risk) / tick) * tick
            out.append(SimpleNamespace(x=b, i=a.i, j=a.j, sl=stop, tp=goal, peer=False))
        core[sl] = out
    scheduled = b50_rows(m)
    tape.fetch(m.t[[i for _, i in scheduled]])
    p = []
    for v, i in scheduled:
        paid, _, tick, _, _ = tape.get(i)
        if paid is None:
            continue
        x = resolve(v, m, i, paid, tick=tick)
        tp, _, sl = thresholds("b50", paid, tick)
        deadline = m.closes[m.closes.searchsorted(m.t[i], "right") + 1]
        p.append(
            SimpleNamespace(x=x, i=i, j=int(m.t.searchsorted(deadline)), sl=sl, tp=tp, peer=True)
        )
    core["b50"] = p
    compare(join([r.x for r in p]), peers(m, "ask_tick")["b50"])
    return core


def judge(m, tape, a, mode):
    # Missing minutes are requested in batches before the next sweep.
    misses = []
    s = slice(a.i + 1, a.j)
    reach_tp = m.h[s] >= a.tp * 1.0002
    reach_sl = m.l[s] <= a.sl

    def sold(t, price, why, k, fallback=0, tie=False):
        x = replace(a.x, exit=int(t), sold=float(price), why=why, tie=tie)
        assert x.entry < x.exit and (x.sold > 0 or x.exit == INF)
        return x, dict(
            skipped=len(misses),
            skipped_goal=sum(r == "target" for r in misses),
            fallback=fallback,
            minute=m.t[k] if k < m.n else -1,
        )

    for off in np.flatnonzero(reach_tp | reach_sl):
        i = a.i + 1 + off
        bids = tape.get(i)
        if bids is None:
            return None
        _, _, _, high, lows = bids
        tie = bool(reach_tp[off] and reach_sl[off])
        if reach_sl[off]:
            px = min(m.o[i], a.sl)
            if mode == "next":
                j = m.first_open(m.ends[i], wait=1)
                if j >= 0:
                    after = tape.get(j)
                    if after is None:
                        return None
                    if after[1] is not None:
                        return sold(m.t[j], after[1], "stop", j, 0, tie)
                return sold(m.ends[i], px, "stop", i, 1, tie)
            below = np.flatnonzero(lows <= a.sl + 1e-9)
            if len(below):
                return sold(m.ends[i], min(px, lows[below[0]]), "stop", i, 0, tie)
            misses.append("stop")
        if reach_tp[off]:
            if high >= a.tp - 1e-9:
                return sold(m.ends[i], a.tp, "target", i, 0, tie)
            misses.append("target")
    j = a.j
    if j == m.n:
        return sold(INF, np.nan, "open", j)
    if a.peer:
        due = m.closes[m.closes.searchsorted(a.x.entry, "right") + 1]
        assert m.t[j] >= due and m.t[j] - due < 5 * MIN
        return sold(due, m.auction_px(due), "close", j)
    p = tape.get(j)
    if p is None:
        return None
    return sold(m.t[j], p[1] or m.o[j], "opposite", j, int(p[1] is None))


def confirm(e, tape, source, mode):
    m = e.m
    rem = {(key, k) for key, z in source.items() for k in range(len(z))}
    found = {}
    while rem:
        for key, k in tuple(rem):
            obs = judge(m, tape, source[key][k], mode)
            if obs is not None:
                found[key, k] = obs
                rem.remove((key, k))
        if rem:
            jobs = tape.used - set(tape.memo)
            assert jobs
            print(mode, "orders left", len(rem), "minutes", len(jobs), flush=True)
            tape.fetch(jobs)
    raw = {}
    details = []
    for key, z in source.items():
        raw[key] = []
        for k, a in enumerate(z):
            x, d = found[key, k]
            assert x.exit >= a.x.exit
            raw[key].append(x)
            details.append(
                dict(
                    case=mode,
                    sl=key,
                    plan=x.plan,
                    entry=x.entry,
                    paid=x.paid,
                    goal=a.tp,
                    stop=a.sl if a.sl > 0 else None,
                    original=a.x.exit,
                    initial=a.x.why,
                    original_ret=a.x.ret(m),
                    exit=x.exit,
                    sold=x.sold,
                    why=x.why,
                    ret=x.ret(m),
                    tie=x.tie,
                    **d,
                )
            )
    return raw, details


def warning(e, tape, orders, raw, votes):
    m = e.m
    # This is a stress test of the same calls that were made with the original paper book.
    # Do not ask a model new questions on a new set of selectively revealed trades.
    base = {x.plan: x for x in raw[1.5]}
    wide = {x.plan: x for x in raw[3.0]}
    levels = {a.x.plan: a for a in orders[1.5]}
    possible = {}
    original = read("warning_outcomes.csv").query("delay==1").set_index("plan")
    for y in votes.itertuples():
        x = base[y.plan]
        i = m.first_open(y.cutoff + MIN)
        if not original.loc[y.plan, "ready"] or i < 0 or m.t[i] >= x.exit:
            continue
        assert x.entry < y.cutoff < m.t[i]
        possible[y.plan] = i
    tape.fetch(m.t[list(possible.values())])
    items = {key: {} for key in ("EXIT", "WIDEN", "chat")}
    for y in votes.itertuples():
        v = y.plan
        if v not in possible:
            continue
        i = possible[v]
        q = tape.get(i)
        if q[1] is None or not (
            levels[v].sl < min(m.o[i], q[1]) and m.o[i] < levels[v].tp * 1.0002
        ):
            continue
        x = base[v]
        assert wide[v].exit >= x.exit
        z = dict(EXIT=replace(x, exit=int(m.t[i]), sold=q[1], why="early"), KEEP=x, WIDEN=wide[v])
        for key, d in items.items():
            d[v] = z[y.chat if key == "chat" else key]
    return {"warn_" + k: join([d.get(x.plan, x) for x in base.values()]) for k, d in items.items()}


def replay_all(e, tape, source, raw, day, votes):
    m = e.m
    pairs = []
    peer = join(raw["b50"])
    slabel = {1.5: "base", 3.0: "wide", 0.75: "tight", 0.0: "off", 1.25: "sl125"}
    everyone = {"b50": peer, **{label: join(raw[k]) for k, label in slabel.items()}}
    by_t = {k: {x.plan: x for x in raw[k]} for k in STOP_SET}
    for x in everyone["base"]:
        if x.why == "stop":
            alt, wide = by_t[0.0][x.plan], by_t[3.0][x.plan]
            assert x.exit <= min(alt.exit, wide.exit)
            pairs.append(
                dict(
                    plan=x.plan,
                    entry=x.entry,
                    actual=x.ret(m),
                    exit=x.exit,
                    wide=wide.ret(m),
                    off=alt.ret(m),
                    reason=alt.why,
                    end=alt.exit,
                    settled=alt.exit <= END,
                )
            )
    for key in ("chat", "gemma", "logit", "always"):
        policy = Decisions.from_table(day, key).options(BASE, "stop", m)["manage"]
        everyone[key + "_stop"] = join([by_t[policy(x.plan)[0]][x.plan] for x in raw[1.5]])
    everyone.update(warning(e, tape, source, raw, votes))
    for k in ("wide", "base", "always_stop", "gemma_stop", "chat_stop"):
        everyone[k + "_b50"] = join(peer, everyone[k])
    choices = read("adapt_selection.csv")
    menu = {f"a{k:g}": raw[k] for k in STOP_SET}
    for n in LENS:
        track = choices[(choices.menu == "small") & (choices["mode"] == f"d{n}")]
        xs = replay(track, menu)
        everyone[f"d{n}"] = xs
        everyone[f"d{n}_b50"] = join([v for v in peer if v.plan >= OCT], xs)
    return everyone, pairs


def evaluate(e, books, mode, details):
    m = e.m
    clock = Clock(m)
    records = []
    ledger = []
    diag = {(a["entry"], a["sl"]): a for a in details}
    for key, xs in books.items():
        assert all(x.exit <= y.plan for x, y in zip(xs, xs[1:]))
        ledger.extend(rows(m, xs, mode + "_" + key))
        for w in ("Q3", "Q4", "M10", "M11", "M12", "H2", "Nov+"):
            lo, hi = WIN[w]
            if key.startswith("d") and lo < OCT:
                continue
            ux = [x for x in xs if lo <= x.entry < hi]
            q = metrics(m, ux, lo, hi)
            d = [
                diag[x.entry, "b50" if x.rule == "b50" else Spec.parse(x.rule).sl]
                for x in ux
                if x.why != "early"
            ]
            records.append(
                dict(
                    case=mode,
                    group=key,
                    window=w,
                    **q,
                    missing=sum(v["fallback"] for v in d),
                    checked=len(d),
                    missed_targets=sum(v["skipped_goal"] > 0 for v in d),
                    ties=sum(x.tie for x in ux),
                    stops=sum(x.why == "stop" for x in ux),
                    targets=sum(x.why == "target" for x in ux),
                )
            )
    for suffix in ("", "_b50"):
        for w in ("Q4", "M10", "M11", "M12", "Nov+"):
            a, b = WIN[w]
            paths = [[x for x in books[f"d{k}" + suffix] if a <= x.entry < b] for k in LENS]
            values = [metrics(m, book, a, b) for book in paths]
            curve = clock.portfolio(paths)
            dd = clock.stats(curve, a, b)
            assert abs(dd["cum"] - np.mean([row["cum"] for row in values])) < 1e-9
            records.append(
                dict(
                    case=mode,
                    group="small" + suffix,
                    window=w,
                    cum=dd["cum"],
                    mdd=dd["mdd"],
                    cost10=np.mean([r["cost10"] for r in values]),
                    cost25=np.mean([r["cost25"] for r in values]),
                )
            )
    return records, ledger


def run():
    lock_inputs()
    day, _ = locked()
    votes = review_inputs()
    e = Engine(prior.tape("SOXS"))
    tape = TapeBids(e.m)
    source = orders(e, tape)
    checks, paired, book, ledger = [], [], [], []
    for mode in METHODS:
        raw, details = confirm(e, tape, source, mode)
        checks.extend(details)
        paths, stops = replay_all(e, tape, source, raw, day, votes)
        paired.extend([dict(case=mode, **q) for q in stops])
        sc, ls = evaluate(e, paths, mode, details)
        book.extend(sc)
        ledger.extend(ls)
    if not tape.pinned:
        print("new minutes", len(tape.used), "fresh requests", tape.api.n, flush=True)
    tape.freeze()
    save(checks, "bid_candidates.csv")
    save(book, "bid_accounts.csv")
    save(paired, "bid_stops.csv")
    save(ledger, "bid_ledger.csv")
    print(
        pd.DataFrame(book)
        .query('window=="Q4"')
        .pivot(index="group", columns="case", values="cum")
        .round(4)
    )
    print("Quote gaps", sum(x["fallback"] for x in checks), "ties", sum(x["tie"] for x in checks))


if __name__ == "__main__":
    run()
