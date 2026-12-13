"""Independent signal, membership and accounting checks. No live data or trading."""

from math import isclose
from collections import Counter
import json
import sys

import numpy as np
import pandas as pd
import universe as u
import fund_quotes as fq
from gbrc.etf.flows import flows_between
from gbrc.etf.market import previous_session
from verify import close
from replay_pool import KEY
from engine import stats


def verify_pdf(s):
    p = s.p
    cal = u.config.market_calendar()
    docs = {
        f: {d: json.loads(path.read_bytes()) for d, path in docs.items()}
        for f, docs in u.snapshots().items()
    }
    dates = sorted(docs["TIME"])
    assert len(dates) == 132 and dates == sorted(docs["KoAct"])
    snaps = {f: {d: pd.Timestamp(obj["retrieved_at"]) for d, obj in docs[f].items()} for f in docs}
    count = 0
    for r in s.logs:
        i = p.days.get_loc(r["day"])
        op = cal.session_open(p.days[i])
        d = next(
            d
            for d in reversed(dates)
            if d < p.days[i]
            and (r["clock"] == "dated" or all(row[d] < op for row in snaps.values()))
        )
        assert d == r["pdf"]
        if r["clock"] == "dated":
            continue
        for span in (5, 20):
            key = f"buy{span}"
            base = previous_session(d, span, sessions=dates)
            assert base == r[f"from{span}"]
            ready = all(row[t] < op for row in snaps.values() for t in dates if base <= t <= d)
            book = s.books["known", i]
            if not ready:
                assert key not in book
                continue
            expected = set()
            for f in docs:
                flows = flows_between(docs[f], base, d)
                assert flows.common_estimated
                for flow in flows.flows.values():
                    if flow.status == "new" or (
                        flow.selective_pct is not None and flow.selective_pct >= 5
                    ):
                        symbol = u.S.yahoo_ticker(u.S.research_key(flow.code))
                        if symbol in p.id and p.id[symbol] in book[f]:
                            expected.add(p.id[symbol])
            assert expected == book[key]
            count += 1
    return count


def sliced(s):
    p = s.p
    risks = {}
    for i in range(p.july, p.t):
        raw = p.raw[i - 1]
        prices = p.cl[i - 61 : i]
        daily = prices[1:] / prices[:-1] - 1
        risk = np.std(daily[-20:], axis=0, ddof=1)
        risks[i] = risk
        with np.errstate(divide="ignore", invalid="ignore"):
            rv = p.vol[i - 1] / p.vol[i - 64 : i - 1].mean(axis=0)
        eligible = set(
            np.flatnonzero(
                np.isfinite(daily).all(axis=0)
                & (raw >= 10)
                & (np.median(p.dollars[i - 20 : i], axis=0) >= 50e6)
                & np.isfinite(rv)
                & (risk >= 0.006)
            )
        )
        benchmark = daily[:, p.id["QQQ"]]
        down = (daily - benchmark[:, None])[benchmark < 0].sum(axis=0)
        for clock in ("dated", "known"):
            if (clock, i) not in s.books:
                continue
            fund = s.books[clock, i]["fund"]
            common = {s.issuer[j] for j in fund}
            core = {j for j in s.large if s.issuer[j] in common}
            pools = {
                **s.books[clock, i],
                "large": s.large,
                "inside": core,
                "outside": s.large - core,
                "plus": s.large | fund,
            }
            for group, ids in pools.items():
                keep = eligible & ids
                assert keep == s.groups[clock, i][group]
                for signal, values in [("rv", rv), ("down", down)]:
                    order = sorted(keep, key=lambda j: (-round(values[j], 11), p.tickers[j]))
                    assert order == s.ranks[clock, i, signal, group], (clock, i, group, signal)
                if keep:
                    close(risk[list(keep)], s.signal.risk[i - 1, list(keep)])
    return risks


def verify_sets(s, risks):
    p = s.p
    tested = 0
    for key in u.designs():
        clock, cap, pool, rule = key
        for start in fq.periods(s, key):
            held = set()
            plan = s.plan(key, start)
            for i in range(start, p.t):
                order = s.ranks[clock, i, "down" if rule == "down" else "rv", pool]
                scores = order
                if cap == "global":
                    scores = s.ranks[clock, i, "rv", "large" if pool == "inside" else "plus"]
                valid = set(order)
                # Exiting the eligible pool always counts as a miss, even if
                # the issuer remains in the top ranks of the wider universe.
                if rule == "B":
                    review = len(held - (set(scores[:35]) & valid)) >= 4
                    retain = 15
                elif rule == "A":
                    review = len(held - (set(scores[:25]) & valid)) >= 3
                    retain = 25
                else:
                    review = True
                    retain = {"base": 25, "reset": 0, "down": 10}[rule]
                chosen = held & valid
                if review:
                    chosen &= set(scores[:retain])
                by_sector = cap == "sector" or (cap == "global" and pool == "inside")
                count = Counter(s.industries[j] for j in chosen)
                used = {s.issuer[j] for j in chosen}
                for j in order:
                    if len(chosen) == 5:
                        break
                    if s.issuer[j] in used or (by_sector and count[s.industries[j]] >= 2):
                        continue
                    used.add(s.issuer[j])
                    count[s.industries[j]] += 1
                    chosen.add(j)
                assert (i in plan) == (i == start or chosen != held), (
                    key,
                    p.days[start],
                    p.days[i],
                    held,
                    chosen,
                    plan.get(i),
                )
                if i in plan:
                    targets = plan[i]
                    assert chosen == set(targets), (
                        key,
                        p.days[start],
                        p.days[i],
                        held,
                        chosen,
                        targets,
                        order[:7],
                        [(k, s.issuer[k], s.industries[k]) for k in chosen | set(targets)],
                    )
                    assert isclose(sum(targets.values()), 0.2 * len(chosen), abs_tol=1e-10)
                    if rule in ("base", "A"):
                        assert all(0 < v <= 0.25 + 1e-10 for v in targets.values())
                        scalars = [w * risks[i][j] for j, w in targets.items() if w < 0.25 - 1e-10]
                        if scalars:
                            for j, w in targets.items():
                                close(w, min(0.25, scalars[0] / risks[i][j]))
                    else:
                        assert all(v == 0.2 for v in targets.values())
                held = chosen
                tested += 1
    return tested


def data_checks():
    table = u.read("returns").set_index([*KEY, "method", "period"])
    assert not table.index.has_duplicates
    rows = u.read("daily")
    for key, z in rows.groupby([*KEY, "method", "period"]):
        vals = [stats(g.krw.to_numpy()) for _, g in z.groupby("minute")]
        assert len(vals) == (3 if key[-2] == "quote" else 1)
        close(np.mean(vals, axis=0), table.loc[key, ["ret", "dd"]].to_numpy(float))
    for key, z in u.read("attribution").groupby([*KEY, "period"]):
        close(z.contribution.sum(), table.loc[(*key[:-1], "open", key[-1]), "ret"])
        if key[2] in ("inside", "fund", "TIME", "KoAct", "buy5", "buy20"):
            assert "outside" not in set(z.status)
        if key[2] == "outside":
            assert "held" not in set(z.status)
    for key, z in u.read("ledger").groupby([*KEY, "period"]):
        rec = table.loc[(*key[:-1], "open", key[-1])]
        close(rec.trades, z.trade_count.sum())
        close(rec.turn, z.turn.sum())
        close(rec.ret, (1 + z.krw).prod() - 1)
    picks = u.read("choices")
    assert (picks.end < picks.active).all()
    assert len(picks) == 40
    for row in picks.itertuples():
        narrow, wide = ("inside", "large") if row.cap == "sector" else ("fund", "plus")
        assert row.chosen == (wide if row.wide > row.narrow else narrow)
    print("tables checked", len(table), len(rows), flush=True)


if __name__ == "__main__":
    source = "--signals-only" in sys.argv
    study = u.Study(quotes=not source)
    n = verify_pdf(study)
    k = verify_sets(study, sliced(study))
    print("D5/D20", n, "signal days", k, flush=True)
    if not source:
        assert not fq.missing(study)
        data_checks()
        print("PASS", u.lock())
