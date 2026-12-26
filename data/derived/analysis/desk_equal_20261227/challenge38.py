"""Answer two review questions about missed touches and the mean of five omissions."""

import numpy as np
import pandas as pd
from core38 import MAIN, NOV, DEC, LIVE, END, PREV, ret, read, save, plan
from nested38 import accounts, verified, DROPS
from fills38 import confirm_inventory
from attrib38 import PHASES, replay
from common37 import STRESS
from stress37 import calc


def fills(m):
    evidence = confirm_inventory()
    daily = read("adoption_daily", index=0)
    details = []
    records = []
    observed = read("account", PREV, 0).nav_krw.pct_change().loc[LIVE:]
    np.testing.assert_allclose(daily.usual_base, observed, rtol=0, atol=1e-11)
    for k in (*MAIN, *DROPS):
        sets = {}
        for method in STRESS:
            used = set()
            x = calc(m, plan(k, "cash", LIVE), 0, method, evidence, used, LIVE)
            sets[method] = used
            confirmed = 0
            for key in sorted(used):
                day, s, j, ticks = key
                active, lag, t, b, t_last, last, n, all_n = evidence[key]
                threshold = ticks / 100
                ok = (method == "usual") or ((b if method == "first" else last) >= threshold)
                assert ok == (s in x.loc[day, "sold"].split())
                confirmed += int(ok)
                details.append(
                    dict(
                        rule=k,
                        fill=method,
                        day=day,
                        ticker=s,
                        minute=j,
                        limit=threshold,
                        first=t,
                        first_bid=b,
                        final=t_last,
                        final_bid=last,
                        active_bid=active,
                        checked=n,
                        qualifying=all_n,
                        first_ok=b >= threshold,
                        last_ok=last >= threshold,
                        sold=ok,
                    )
                )
            assert confirmed == x.exits.sum()
            records.append(
                dict(
                    rule=k,
                    fill=method,
                    checks=len(used),
                    confirmed=confirmed,
                    initial_miss=sum(evidence[key][3] < key[-1] / 100 for key in used),
                    through_close=sum(evidence[key][5] < key[-1] / 100 for key in used),
                    gain=ret(daily[method + "_" + k]),
                )
            )
        if k == "drop5_25":
            assert sets["usual"] == sets["retry"]
            np.testing.assert_allclose(
                daily.usual_drop5_25, daily.retry_drop5_25, rtol=0, atol=1e-12
            )
    save(details, "adoption_proof")
    s = save(records, "adoption_fills")
    print(s[s.rule == "drop5_25"].to_string(index=False), flush=True)


def split(m, mode, start, stop, paper):
    market = "open" if paper else mode
    kind = "cash" if paper else "keep"

    def path(k):
        return replay(m, plan(k, kind, start), market, start, stop)

    if paper:
        a = read("account", PREV, 0).nav_krw.pct_change().loc[start:stop]
        common = (1 + a) / (1 + path("base")[0])
    else:
        common = pd.Series({t: 1 + m.fx[t] for t in m.days if start <= t <= stop})
    v = common.prod()
    pieces = []
    keysets = {}
    gains = {}
    for k in ("five", *DROPS):
        daily, flows, capital, frame, actual, sold = path(k)
        gains[k] = ret((1 + daily) * common - 1)
        keysets[k] = actual
        for (day, ticker), row in flows.items():
            pieces.append(
                dict(rule=k, day=day, ticker=ticker, **dict(zip(PHASES, row[:4] * v / capital)))
            )
        if k == "five":
            events = frame.loc[start:stop, "changed"]
    # At each time weights are assigned, each name is funded in exactly four of the five paths.
    for date in events[events].index:
        assert len(keysets["five"][date]) == 5
        for s in keysets["five"][date]:
            assert sum(s in keysets[k][date] for k in DROPS) == 4
    raw = pd.DataFrame(pieces).set_index(["day", "ticker", "rule"])[list(PHASES)]
    base = raw.xs("five", level="rule")
    other = (
        raw[raw.index.get_level_values("rule") != "five"].groupby(level=["day", "ticker"]).sum() / 5
    )
    diff = other.subtract(base, fill_value=0)
    attr = diff.sum()
    mean = np.mean([gains[s] for s in DROPS])
    assert abs(attr.sum() - (mean - gains["five"])) < 1e-10
    u = dict(
        mode=mode,
        start=start,
        end=stop,
        changes=events.sum(),
        **gains,
        middle=np.mean([gains[k] for k in DROPS[1:-1]]),
        average=mean,
        gap=mean - gains["five"],
        **attr.to_dict(),
    )
    return u, diff.reset_index().assign(mode=mode, start=start, end=stop)


if __name__ == "__main__":
    print(verified())
    m, desk = accounts()
    fills(desk)
    out = []
    traces = []
    for mode in ("book", "mid", "paper"):
        for a, b in (
            [(LIVE, END)]
            if mode == "paper"
            else [(NOV, "2026-11-30"), (NOV, END), (DEC, END), (LIVE, END)]
        ):
            p = mode == "paper"
            r, detail = split(desk if p else m, mode, a, b, p)
            out.append(r)
            traces.append(detail)
    a = save(out, "rank_mean")
    save(pd.concat(traces, ignore_index=True), "rank_residual")
    print(a[a.start == DEC].round(6).to_string(index=False))
