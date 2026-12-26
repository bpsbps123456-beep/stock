"""Cross-check liquidation evidence and the tracked-but-unfunded slot."""

import numpy as np
import pandas as pd
from core38 import (
    H2,
    NOV,
    LIVE,
    DEC,
    MAIN,
    TIMES,
    PRIOR,
    PREV,
    HERE,
    ret,
    dd,
    average,
    score,
    read,
    save,
)
from nested38 import accounts, verified, KEYS, DROPS
from common37 import STRESS
from collect37 import fill_rows
from stress37 import get_proof, calc


def confirm_inventory():
    tab = get_proof(True)
    more = fill_rows(HERE, "extra_fills")
    assert not tab.keys() & more.keys()
    for key, row in more.items():
        day, k, j, cents = key
        bid, lag, first, a, last, b, n, N = row
        start = pd.Timestamp(day + " 09:30", tz="America/New_York") + pd.Timedelta(minutes=j)
        assert 0 < bid and 0 <= lag < 540 and 1 <= n <= N
        assert (
            start
            <= pd.Timestamp(first)
            <= pd.Timestamp(last)
            < pd.Timestamp(day + " 16:00", tz="America/New_York")
        )
        assert b >= cents / 100 or n == N
        assert (a >= cents / 100 and n == 1) or a < cents / 100
    return tab | more


def quick(z, header):
    return pd.DataFrame(z, columns=header.split())


def paper(m, proof, used):
    out = []
    perf = read("account", PREV, 0).nav_krw.pct_change().loc[LIVE:]
    marks = read("desk_marks", PREV)
    known = set(zip(marks.day, marks.ticker))
    baseline = m.single(m.experiment("base", LIVE, True), 0)
    old = read("paper_daily", PRIOR, 0)
    seen = {}
    for k in KEYS:
        p = m.experiment(k, LIVE, True)
        for method in STRESS:
            x = calc(m, p, 0, method, proof, used, LIVE)
            assert all((t, name) in known for t, names in x.names.items() for name in names.split())
            y = (1 + perf) * (1 + x.usd) / (1 + baseline.usd) - 1
            if k in MAIN:
                col = method + "_" + {"base": "0", "four": "A", "five": "equal"}[k]
                np.testing.assert_allclose(y, old[col], atol=1e-11, rtol=0)
            seen[method + "_" + k] = y
            out.append(
                (
                    k,
                    method,
                    ret(y),
                    dd(y),
                    x.turn.sum(),
                    x.exits.sum(),
                    x.exposure.mean(),
                    x.changed.sum(),
                )
            )
    save(pd.DataFrame(seen).rename_axis("day"), "adoption_daily", True)
    save(quick(out, "rule fill gain dd turn exits held changes"), "adoption")


def trial(m, proof, used):
    summaries = []
    timelines = []
    for start in (d for d in m.days if d >= NOV):
        for k in KEYS:
            p = m.experiment(k, start)
            for mode, fill in [("mid", "usual"), ("open", "usual")] + [
                ("book", method) for method in STRESS
            ]:
                if mode == "book":
                    legs = [calc(m, p, j, fill, proof, used, start) for j in TIMES]
                else:
                    legs = m.legs(p, mode)
                path = average([leg.krw for leg in legs]).loc[start:]
                gains = pd.concat([leg.krw for leg in legs], axis=1).loc[start:]
                if start in (NOV, DEC, LIVE):
                    for t in path.index:
                        frame = legs[0]
                        timelines.append(
                            (
                                mode,
                                fill,
                                start,
                                k,
                                t,
                                path[t],
                                frame.at[t, "names"],
                                frame.at[t, "changed"],
                            )
                        )
                # Fixed tenors and complete remaining period, with November reported separately.
                for h in (0, 5, 10, 20):
                    if len(path) < h:
                        continue
                    sample = path.iloc[: h or None]
                    z = ret(gains.iloc[: h or None]).to_list()
                    if len(z) == 1:
                        z = [np.nan] * 3
                    summaries.append(
                        (
                            mode,
                            fill,
                            start,
                            sample.index[-1],
                            k,
                            h,
                            len(sample),
                            ret(sample),
                            dd(sample),
                            *z,
                        )
                    )
    by = quick(summaries, "mode fill start end rule h days gain dd m1 m5 m15")
    save(by, "sensitivity")
    t = quick(timelines, "mode fill start rule day krw reference change")
    save(t, "sensitivity_daily")
    return by, t


def prior_compare(results, timeline):
    current = results[
        (results["mode"] == "book") & results.h.isin([5, 10]) & results.rule.isin(["four", "five"])
    ]
    p = current.pivot(
        index=["fill", "h", "start", "end"], columns="rule", values=["gain", "m1", "m5", "m15"]
    )
    prev = read("fill_pairs")
    prev = prev.loc[prev.h.isin(["5d", "10d"])].copy()
    prev["h"] = prev.h.str.slice(stop=-1).astype(int)
    prev = prev.set_index(["fill", "h", "start", "end"]).sort_index()
    assert p.index.equals(prev.index)
    for col in ("four", "five"):
        np.testing.assert_allclose(p["gain"][col], prev[col], rtol=0, atol=1e-11)
    for col in ("m1", "m5", "m15"):
        np.testing.assert_allclose(p[col].four - p[col].five, prev[col], rtol=0, atol=1e-11)
    # The clock experiments must not change the ordinary four-name selection.
    ix = ["mode", "fill", "start", "day"]
    names = timeline.pivot(index=ix, columns="rule", values="reference")
    assert (names.extra_clock == names.four).all()
    assert (names.drop5_25 == names.five).all()
    events = timeline.pivot(index=ix, columns="rule", values="change")
    # For the extra clock, resets also include the 5-stock list changes.
    assert (events.extra_clock == (events.five | events.four)).all()


def paired_windows(r):
    keys = ["mode", "fill", "start", "end", "h"]
    z = r.pivot(index=keys, columns="rule", values=["gain", "m1", "m5", "m15"])
    out = []
    pairs = [("drop5_25", k) for k in MAIN] + [
        ("four", "five"),
        ("extra_clock", "four"),
        ("skip_same", "drop5_25"),
    ]
    for x, y in pairs:
        delta = (z.xs(x, level=1, axis=1) - z.xs(y, level=1, axis=1)).reset_index()
        for (mode, method, h), sample in delta.groupby(["mode", "fill", "h"]):
            for tag, sub in (
                ("both", sample),
                ("nov_start", sample.loc[sample.start < DEC]),
                ("dec_start", sample.loc[sample.start >= DEC]),
            ):
                if sub.empty:
                    continue
                d = sub.gain
                lo = sub[["m1", "m5", "m15"]].min(axis=1)
                out.append(
                    (
                        mode,
                        method,
                        h,
                        tag,
                        x,
                        y,
                        len(sub),
                        (d > 1e-10).sum(),
                        (d.abs() <= 1e-10).sum(),
                        d.min(),
                        d.median(),
                        d.mean(),
                        d.max(),
                        (lo > 1e-10).sum() if mode != "open" else None,
                    )
                )
    save(
        quick(out, "mode fill h period left right n wins ties low med avg high every_delay"),
        "paired_windows",
    )


def forward(m):
    trials = []
    for mode in ("mid", "book", "open"):
        panel = m.panel(mode, keys=(*DROPS, *MAIN))
        for a, t in [(H2, NOV), (H2, DEC), ("2026-10-01", DEC), (NOV, DEC), (DEC, LIVE)]:
            train = panel[(panel.index >= a) & (panel.index < t)]
            for group, keys in (("rank", DROPS), ("plus", (*MAIN, *DROPS))):
                for metric in ("gain", "score"):
                    z = train.loc[:, list(keys)]
                    values = ret(z) if metric == "gain" else score(z)
                    winner = next(k for k in keys if values[k] >= values.max() - 1e-12)
                    post = m.panel(mode, "keep", t, keys=(*DROPS, *MAIN))
                    outcome = ret(post)
                    trials.append(
                        (
                            mode,
                            a,
                            train.index[-1],
                            t,
                            group,
                            metric,
                            winner,
                            values[winner],
                            outcome[winner],
                            outcome.base,
                            outcome.five,
                            outcome.four,
                            outcome["drop5_25"],
                        )
                    )
    save(
        quick(trials, "mode begin last test group metric winner history gain base five four drop5"),
        "rank_forward",
    )


def main():
    print("extended inputs", verified())
    m, desk = accounts()
    used = set()
    tab = confirm_inventory()
    paper(desk, tab, used)
    print("paper matches", len(used), flush=True)
    result, daily = trial(m, tab, used)
    print("switch cases", len(result), "unique fill conditions", len(used), flush=True)
    prior_compare(result, daily)
    paired_windows(result)
    forward(m)
    save(
        quick(
            [(*k, *tab[k]) for k in sorted(used)],
            "day ticker minute cents bid lag first first_bid last last_bid checked qualifying",
        ),
        "evidence",
    )
    print("prior controls OK")


if __name__ == "__main__":
    main()
