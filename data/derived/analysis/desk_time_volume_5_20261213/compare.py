"""Frozen two-model replay. Default is a read-only byte check, no market API required."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PRIOR = OUT.parent / "desk_selection_h2_20261212"
sys.path.insert(0, str(PRIOR))

from selection import Features, ROOT, EXIT, seal, setup, table, manifest  # noqa: E402
import cap  # noqa: E402
from cap_check import switched  # noqa: E402
from combine import account  # noqa: E402
from experiment import designs  # noqa: E402
from evaluate import average, quantities, realize  # noqa: E402
from engine import contrib  # noqa: E402
from verify import independent_ledger, close  # noqa: E402

TIME = "time5"
VOL = "volume5"
CLOCKS = (5, 15, 25)
NAMES = (TIME, VOL)
LOCK = OUT / "inputs_manifest.json"


def lock(initial=False):
    if not LOCK.exists() and not initial:
        raise FileNotFoundError(LOCK)
    cap.verify()
    files = {OUT / "supplement.csv"}
    for k in ("inputs", "follow", "quotes", "restart", "cap", "cap_quotes"):
        fp = PRIOR / f"{k}_manifest.json"
        files.add(fp)
        files.update(ROOT / r["path"] for r in manifest.verify(fp)["files"])
    files.update(
        PRIOR / f
        for f in (
            "cap.py",
            "cap_check.py",
            "combine.py",
            "verify.py",
            "cap_controls.csv",
            "cap_starts.csv",
            "combinations.csv",
            "cap.csv",
        )
    )
    return seal(
        LOCK,
        files,
        "2026-11-02 to 12-11. Prior locked TIME memberships, SIP bars, FX, bid/ask, 15 new SIP observations. Two specified 5-name rules, no search.",
    )


def load_market():
    p = setup()
    cap.attach(p)
    extra = pd.read_csv(OUT / "supplement.csv")
    expected = {("2026-11-0" + str(d), "WDAY") for d in range(2, 6)} | {("2026-11-24", "IBM")}
    assert len(extra) == 15
    assert set(zip(extra.day, extra.symbol, extra.minute)) == {
        (d, s, m) for d, s in expected for m in CLOCKS
    }
    for r in extra.itertuples():
        i, j = p.days.get_loc(r.day), p.id[r.symbol]
        assert j not in p.quotes[r.minute][i] and (i, j) not in p.blank[r.minute]
        assert 0 < r.bid <= r.ask and 0 <= r.delay < 240
        p.quotes[r.minute][i][j] = (r.bid * p.scale[i, j], r.ask * p.scale[i, j])
    assert p.t - p.nov == 29 and p.t - p.dec == 9 and p.days[p.nov] == "2026-11-02"
    assert p.off[p.nov :].all() and not p.off[p.oct : p.nov].all()
    return p


def plans(x, start=None):
    return {TIME: x.plan(designs()["TIME_down"], start=start), VOL: cap.plan(x, cap.LEAD, start)}


def simulate(p, src):
    result = {}
    for method, clocks in (("open", (None,)), ("quote", CLOCKS)):
        paths = realize(p, src, method, detail=True)
        for m, r in zip(clocks, paths, strict=True):
            krw, turn = independent_ledger(p, src, m)
            close(krw, r.krw)
            close(turn, r.turn)
        result[method] = paths
    return result


def summary(p, src, paths, lo, hi):
    row = average(paths, lo, hi)
    assert row["cancelled"] == 0
    if len(paths) == 3:
        for minute, r in zip(CLOCKS, paths, strict=True):
            row[f"ret{minute}"] = np.prod(1 + r.krw[lo:hi]) - 1
    row.update(quantities([src], lo, hi))
    row.update(first=p.days[lo], last=p.days[hi - 1], sessions=hi - lo)
    return row


def audit_time(p, src):
    # Independently reconstruct all 29 TIME choices from the previous closes.
    m = pd.read_csv(EXIT / "membership.csv")
    prices = pd.read_csv(EXIT / "signal_closes.csv", index_col=0)
    assert prices.index.equals(p.days)
    prev = set()
    for i in range(p.nov, p.t):
        roster = m[(m.fund == "TIME") & (m.day == p.days[i])]
        assert roster.pdf.nunique() == 1 and roster.pdf.max() < p.days[i]
        symbols = roster.sort_values("key").symbol.tolist()
        z = prices.iloc[i - 61 : i][["QQQ", *symbols]].to_numpy()
        daily = z[1:] / z[:-1] - 1
        score = ((daily[:, 1:] - daily[:, [0]]) * (daily[:, [0]] < 0)).sum(axis=0)
        order = [symbols[j] for j in np.argsort(-score, kind="stable") if np.isfinite(score[j])]
        keep = [s for s in order[:10] if s in prev]
        curr = set((keep + [s for s in order if s not in keep])[:5])
        assert (curr != prev) == (i in src)
        if i in src:
            assert curr == {p.tickers[j] for j in src[i]}
        prev = curr


def attribution(p, paths, lo, hi):
    values = defaultdict(float)
    for r in paths:
        for k, v in contrib(p, r, lo, hi).items():
            values[k] += v / len(paths)
    close(sum(values.values()), average(paths, lo, hi)["ret"])
    return sorted(values.items(), key=lambda z: (-z[1], z[0]))


def daily_rows(p, key, name, results, lo):
    series = [*results["open"], *results["quote"]]
    cols = ["open", "m5", "m15", "m25"]
    for i in range(lo, p.t):
        row = {col: r.krw[i] for col, r in zip(cols, series, strict=True)}
        yield dict(start=key, model=name, date=p.days[i], **row)


def match_prior(summary_rows):
    out = pd.DataFrame(summary_rows)
    for model, ref, key in [(TIME, "evaluation", "TIME_down"), (VOL, "cap_controls", "cap5")]:
        prior = table(ref)
        old = prior[(prior.name == key) & (prior.start == "carry")]
        for r in out[(out.model == model) & (out.start == "carry")].itertuples():
            z = old[(old.window == r.window) & (old.method == r.method)]
            assert len(z) == 1
            close(z[["ret", "dd", "usd", "turn"]].values[0], [r.ret, r.dd, r.usd, r.turn])
    prior = table("cap_starts")
    for r in out[(out.model == VOL) & (out.window == "end") & (out.method != "lag")].itertuples():
        z = prior[
            (prior.name == cap.LEAD.name)
            & (prior.start == r.start)
            & (prior.window == "end")
            & (prior.method == r.method)
        ]
        assert len(z) == 1
        close(z[["ret", "dd", "usd", "turn"]].values[0], [r.ret, r.dd, r.usd, r.turn])


def prior_decisions(p, carry):
    # Same two rules and same return minus drawdown score as the parent study.
    runs = {k: realize(p, w, "open")[0] for k, w in carry.items()}
    rows = []
    refs = {
        TIME: table("grid").set_index("name").loc[designs()["TIME_down"].name],
        VOL: table("cap").set_index("name").loc[cap.LEAD.name],
    }
    for fit, lo, mid, hi in [
        ("Q3", p.july, p.oct, p.t),
        ("fit11", p.first[9], p.nov, p.dec),
        ("fit12", p.oct, p.dec, p.t),
    ]:
        scores = {}
        for k, r in runs.items():
            a = average([r], lo, mid)
            scores[k] = a["ret"] + a["dd"]
            close(scores[k], refs[k][fit + "_score"])
        chosen = max(scores, key=scores.get)
        test = average([runs[chosen]], mid, hi)
        rows.append(
            dict(
                train=p.days[lo],
                through=p.days[mid - 1],
                test=p.days[mid],
                until=p.days[hi - 1],
                **scores,
                chosen=chosen,
                ret=test["ret"],
                dd=test["dd"],
            )
        )
    return rows


def study(p):
    def tickers(ids):
        return " ".join(sorted(p.tickers[j] for j in ids))

    x = Features(p)
    carry = plans(x)
    cases = {i: plans(x, i) for i in range(p.nov, p.t)}
    audit_time(p, cases[p.nov][TIME])
    checks = prior_decisions(p, carry)
    switched_plan = account(p, carry[TIME], switched(x))
    rows, detail, parts, daily, obs = [], [], [], [], []
    sources = [("carry", carry), ("switched", {"time_volume": switched_plan})]
    sources.extend((p.days[i], d) for i, d in cases.items())
    ref = {}
    for start, scope in sources:
        fresh = start not in {"carry", "switched"}
        lo = p.days.get_loc(start) if fresh else p.oct
        for name, src in scope.items():
            results = simulate(p, src)
            if start != "switched":
                daily.extend(daily_rows(p, start, name, results, lo))
            if not fresh:
                spans = {k: p.windows[k] for k in ("Q4", "Oct", "Nov+", "Nov", "Dec")}
            else:
                spans = {"end": (lo, p.t)} if lo in (p.nov, p.dec) else {}
                if lo == p.nov:
                    spans.update({k: p.windows[k] for k in ("Nov", "Dec")})
            if fresh and lo in (p.nov, p.dec):
                results["lag"] = realize(p, src, "lag")
            for method, paths in results.items():
                if start == "carry":
                    ref[name, method] = paths
                if start == "switched":
                    for r, base in zip(paths, ref[VOL, method], strict=True):
                        close(r.krw[p.nov :], base.krw[p.nov :])
                        close(r.turn[p.nov :], base.turn[p.nov :])
                prefix = dict(start=start, model=name, method=method)
                for win, (a, b) in spans.items():
                    row = summary(p, src, paths, a, b)
                    rows.append(dict(**prefix, window=win, **row))
                    if fresh and method != "lag":
                        parts.extend(
                            dict(**prefix, window=win, symbol=k, contribution=v)
                            for k, v in attribution(p, paths, a, b)
                        )
                if fresh and method != "lag":
                    for h in ("end", 5, 10, 20):
                        last = p.t if h == "end" else lo + h
                        if last > p.t:
                            continue
                        a = average(paths, lo, last)
                        detail.append(
                            dict(
                                **prefix,
                                horizon=h,
                                last=p.days[last - 1],
                                sessions=last - lo,
                                ret=a["ret"],
                                dd=a["dd"],
                            )
                        )
                if fresh and lo == p.nov and method == "open":
                    r = paths[0]
                    missing = [(i, p.tickers[j], why) for i, j, why in r.events]
                    assert missing == ([(p.nov, "KVUE", "unfilled")] if name == VOL else [])
                    for i in range(lo, p.t):
                        held = set(r.holdings[i])
                        before = set(r.holdings.get(i - 1, {}))
                        obs.append(
                            dict(
                                model=name,
                                date=p.days[i],
                                signal=p.days[i - 1],
                                held=tickers(held),
                                entered=tickers(held - before),
                                exited=tickers(before - held),
                                exposure=r.exposure[i],
                                turn=r.turn[i],
                                usd=r.usd[i],
                                fx=p.fx_ret[i],
                                krw=r.krw[i],
                            )
                        )
    match_prior(rows)
    for name in NAMES:
        for method in ("open", "quote"):
            items = {
                r["window"]: r
                for r in rows
                if r["start"] == p.days[p.nov] and r["method"] == method and r["model"] == name
            }
            for k in ["ret"] if method == "open" else ["ret5", "ret15", "ret25"]:
                close((1 + items["Nov"][k]) * (1 + items["Dec"][k]) - 1, items["end"][k])
    data = dict(
        summary=rows, contribution=parts, ledger=obs, paths=daily, restarts=detail, prior=checks
    )
    count = sum(len(scope) for _, scope in sources)
    assert count == 61 and len(detail) == 336
    print(
        f"All 29 starts checked. {count} plans x 4 price ledgers, dates, attribution and prior controls agree."
    )
    return {k: pd.DataFrame(v) for k, v in data.items()}


def chart(result, digest):
    # Each return set is one whole run from a specific start, not a cut
    # through a curve that happened to enter on a different day.
    import json

    frame = result["paths"]
    contents = {}
    columns = ["open", "m5", "m15", "m25"]
    for key, g in frame.groupby("start"):
        a, b = [g[g.model == model].set_index("date")[columns] for model in NAMES]
        assert a.index.equals(b.index) and a.index.is_monotonic_increasing
        contents[key] = [
            a.index.tolist(),
            a.round(14).to_numpy().tolist(),
            b.round(14).to_numpy().tolist(),
        ]
    assert len(contents) == 30 and len(contents["carry"][0]) == 51
    for row in result["restarts"].itertuples():
        dates, *pair = contents[row.start]
        paths = np.asarray(pair[NAMES.index(row.model)])[: row.sessions]
        assert paths.shape == (row.sessions, 4) and dates[row.sessions - 1] == row.last
        nav = np.cumprod(1 + paths, axis=0)
        dd = (nav / np.maximum(1, np.maximum.accumulate(nav, axis=0)) - 1).min(axis=0)
        idx = slice(0, 1) if row.method == "open" else slice(1, 4)
        close([nav[-1, idx].mean() - 1, dd[idx].mean()], [row.ret, row.dd])
    for row in result["summary"].itertuples():
        if row.start == "switched" or row.method == "lag":
            continue
        dates, *pair = contents[row.start]
        path = np.asarray(pair[NAMES.index(row.model)])[
            dates.index(row.first) : dates.index(row.last) + 1
        ]
        t = np.prod(1 + path, axis=0) - 1
        if row.method == "open":
            close(t[0], row.ret)
        else:
            close(t[1:], [row.ret5, row.ret15, row.ret25])
            close(t[1:].mean(), row.ret)
    template = (OUT / "chart.html.in").read_text(encoding="utf-8")
    return (
        template.replace("__DIGEST__", digest)
        .replace("__PATHS__", json.dumps(contents, separators=(",", ":"), allow_nan=False))
        .encode()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    digest = lock(args.init)
    print("Inputs", digest, flush=True)
    p = load_market()
    result = study(p)
    for name, frame in result.items():
        target = OUT / (name + ".csv")
        payload = frame.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode()
        if args.write:
            target.write_bytes(payload)
        elif target.read_bytes() != payload:
            raise AssertionError(target.name + " failed replay")
        print(name, len(frame))
    payload = chart(result, digest)
    target = OUT / "compare.html"
    if args.write:
        target.write_bytes(payload)
    elif target.read_bytes() != payload:
        raise AssertionError("chart failed replay")
    print("Replay OK")


if __name__ == "__main__":
    main()
