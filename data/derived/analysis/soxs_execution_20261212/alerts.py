"""매도 기록에 직접 대응하거나 시각 예고를 쓸 때의 체결 진단. 앱에 연결하지 않는다."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import numpy as np
import pandas as pd

from sources import RULES, WINDOWS, MIN, DAY, INF, RESULTS, inputs, scratch, Tape, arrivals, tradable, protect
from account import Clock, interval, numbers
from quotes import History, collect, iso, scale_at
from replay import Trade, book, features
from outputs import make_daily, write, desc, fit_diagnostic


def workflows(d, m):
    first_kst = np.flatnonzero(m.ok & tradable(m.t))
    times = m.t[first_kst]
    models = {}
    for key, rules, delay in (
        ("notice", RULES, 1),
        ("preview", ("day", "gap"), 0),
        ("notice_cut", ("r1", "b50"), 1),
    ):
        allowed = d[d.rule.isin(rules)]
        ids = arrivals(allowed, m, delay)
        records = []
        for x in allowed.itertuples():
            i = ids[x.id]
            if isinstance(i, str):
                continue
            t = int(m.t[i])
            planned = x.exit + MIN if x.exit != INF else INF
            if key == "preview" and x.rule == "gap":
                planned = x.exit
            if key == "notice_cut":
                cut = ((t + 540 * MIN) // DAY) * DAY + 895 * MIN
                if t >= cut or not m.rth_at(cut):
                    continue
                planned = min(planned, cut)
            j = times.searchsorted(planned)
            if j == len(times):
                at, price, reason = INF, np.nan, "open"
            else:
                z = first_kst[j]
                at, price = int(m.t[z]), m.o[z]
                reason = "deferred" if at > planned else "notice"
                if key == "notice_cut" and at >= cut:
                    assert at < cut + 5 * MIN
                    reason = "kst2355"
                if key == "preview" and x.rule == "gap":
                    reason = "time"
                assert at > t and tradable(at)
            records.append(Trade(x.id, x.rule, x.entry, t, at, float(m.o[i]), float(price), reason))
        models[key] = (rules, records)
    return models


def next_available(api, t, feed):
    """첫 분이 매도호가만 보인 경우. 같은 피드·주문창에서 실제 매수호가가 나타날 때까지 확인한다."""
    path = api.folder / f"wait_{t}_{feed}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    p, count = {}, 0
    end = min(t + 30 * MIN, (t + 540 * MIN) // DAY * DAY + 900 * MIN)
    for _ in range(30):
        page = api.fetch("quotes", start=iso(t), end=iso(end), limit=10000, feed=feed, **p)
        for q in (page.get("quotes") or {}).get("SOXS", []):
            at = pd.Timestamp(q["t"]).value
            if t <= at < end and 0 < q["bp"] <= q["ap"] and q["bs"] > 0 and q["as"] > 0:
                result = [at, q["bp"], q["ap"], count]
                path.write_text(json.dumps(result), encoding="utf-8")
                return result
            count += 1
        if not page.get("next_page_token"):
            break
        p = {"page_token": page["next_page_token"]}
    raise ValueError("첫 분과 후속 30분에 모두 청산 가능한 호가 없음. 임의 가격 입력 금지")


def bids(temp, m, events, d):
    api = History(temp)
    split, factors = api.factors()
    jobs = sorted({(e.exit, m.feed[m.t.searchsorted(e.exit)]) for e in events if e.exit < INF})
    print("청산 호가 확인", len(jobs), flush=True)
    with ThreadPoolExecutor(max_workers=4) as worker:
        rows = []
        for q in worker.map(api.first, jobs):
            rows.append(q)
            if len(rows) % 100 == 0:
                print("청산 확인", len(rows), "추가 요청", api.n, flush=True)
    df = pd.DataFrame(rows, columns=["t", "feed", "at", "bid", "ask"]).set_index("t")
    df["requested"], df["skipped"] = df.index, 0
    for t in df.index[df.bid.isna()]:
        triggers = [int(d.at[e.id, "exit"]) + MIN for e in events if e.exit == t]
        # 원하는 분에 체결 봉이 없더라도 그 분의 호가부터 검사한다.
        first = min(triggers)
        if not tradable(first) or first < t - 5 * MIN:
            first = t
        at, bid, ask, skipped = next_available(api, first, df.at[t, "feed"])
        assert at >= t and tradable(at)
        df.at[t, "bid"], df.at[t, "ask"], df.at[t, "skipped"] = bid, ask, skipped
        df.at[t, "at"], df.at[t, "requested"] = at, first
    df["sold_at"] = (df["at"] // MIN) * MIN
    path = api.folder / "sell.csv"
    df.to_csv(path, lineterminator="\n")
    assert df.bid.notna().all() and df["at"].ge(df.index).all() and df["at"].lt(df.index + 30 * MIN).all()
    protect(
        temp, [path, split], "bids_manifest.json", "Alpaca SOXS 청산 분 첫 유효 실측 매수호가와 raw/split 일봉"
    )
    ref = m.o[m.t.searchsorted(df.index)]
    diff = np.abs(np.log(df.bid.to_numpy()[:, None] * factors[None, :] / ref[:, None]))
    units = scale_at(split, df.sold_at)
    np.testing.assert_array_equal(units, factors[diff.argmin(axis=1)])
    price = df.bid * units
    assert (price / ref - 1).abs().max() < 0.20
    return price, df.sold_at


def run(temp, d, m, info, q, clk, cal, dest):
    models = workflows(d, m)
    sell, sold_at = bids(temp, m, [e for key, (_, ev) in models.items() if key != "notice_cut" for e in ev], d)
    paths, rows, trades, notice = {}, [], [], {}
    for key, (rules, events) in models.items():
        for r in rules:
            base = book(events, info, r)[0]
            for use_quotes in (False, True) if key != "notice_cut" else (False,):
                label = key + ("_quote" if use_quotes else "")
                done = base
                if use_quotes:
                    assert all(np.isfinite(q.loc[x.entry, "price"]) for x in base)
                    quoted = [
                        replace(
                            x,
                            paid=float(q.at[x.entry, "price"]),
                            exit=int(sold_at.at[x.exit]) if x.exit != INF else INF,
                            sold=float(sell.at[x.exit]) if x.exit != INF else np.nan,
                        )
                        for x in events
                        if x.rule == r
                    ]
                    done = book(quoted, info, r)[0]
                if label == "notice_quote":
                    notice[r] = done
                paths[r + "_" + label] = clk.curve(done)[0]
                trades.extend(desc(x, m, label) for x in done)
                for win, (a, b) in WINDOWS.items():
                    tr = interval(done, a, b)
                    waits = [
                        (x.exit - int(d.at[x.id, "exit"])) / MIN
                        for x in tr
                        if x.exit <= b and x.exit >= d.at[x.id, "exit"] and d.at[x.id, "exit"] != INF
                    ]
                    rows.append(
                        dict(
                            window=win,
                            rule=r,
                            scenario=label,
                            delayed=sum(x.why == "deferred" for x in tr),
                            worst_wait=max(waits) if waits else np.nan,
                            **numbers(tr, m, a, b),
                        )
                    )
    write(dest, "alert_execution", rows)
    write(dest, "alert_ledger", trades)
    extra = make_daily(clk, cal, paths)
    write(dest, "daily_alerts", extra)
    large = (
        pd.read_csv(dest / "daily.csv")
        .merge(pd.read_csv(dest / "daily_stress.csv"), on="session", validate="one_to_one")
        .merge(extra, on="session", validate="one_to_one")
    )
    assert large.shape == (115, 128)
    path = dest / "bias.json"
    bias = json.loads(path.read_text(encoding="utf-8"))
    bias["with_alerts_127"] = fit_diagnostic(large)
    path.write_text(json.dumps(bias, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(bias["with_alerts_127"])
    return notice


if __name__ == "__main__":
    tmp = scratch()
    df, _, sched = inputs(tmp)
    tape = Tape("SOXS", tmp, sched)
    context = features(df, tape, Tape("SOXX", tmp, sched))
    run(tmp, df, tape, context, collect(tmp, df, tape), Clock(tape), sched, RESULTS)
