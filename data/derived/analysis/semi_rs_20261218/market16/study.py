"""QQQ 방향별 N100 상위 3. 가격 단위 달러, 수익률 소수, 차이 %p."""
from collections import defaultdict
import json
import statistics

import numpy as np
import pandas as pd

from capture import D, ANALOG, INPUT, N13, manifest
from desk import config, semi_accel as sa, common, accel_market as market
from desk.experiments import _cum, _drawdown

CUTOFF = "2026-12-30"
FUNDS = ("QQQ", "SOXX")


def load():
    assert manifest.sha12(manifest.verify(INPUT)) == "27af9790806b"
    h = pd.read_csv(N13 / "input.csv", usecols=["t", "e", "exit", "ticker", "rank", "open", "next"])
    b = pd.read_csv(N13 / "bench.csv", usecols=["e", "EW"])
    h = h[h["rank"] <= 3].merge(b, on="e", validate="many_to_one")
    cal = config.market_calendar()
    paper = []
    for r in json.loads((D / "paper.json").read_text(encoding="utf8")):
        t, e, x = r["decision_date"], r["entry_date"], r["exit_date"]
        assert cal.session_close(t) + sa.MEMBERS_AFTER <= pd.Timestamp(r["locked_at"]) < cal.session_open(e)
        assert cal.session_open(x) <= pd.Timestamp(r["recorded_at"])
        assert r["tickers"] == [item["ticker"] for item in r["picks"]]
        values = []
        for rank, p in enumerate(r["picks"], 1):
            assert p["exit_type"] == "open"
            values.append(p["exit"] / p["entry"] - 1)
            paper.append(dict(t=t, e=e, exit=x, ticker=p["ticker"], rank=rank,
                              open=p["entry"], next=p["exit"], EW=r["ew"]))
        assert abs(np.mean(values) - r["ret"]) < 1e-8
    live = pd.DataFrame(paper)
    overlap = h.merge(live, on=["t", "e", "exit", "ticker", "rank"], validate="one_to_one")
    assert len(overlap) == 9 and len(live) == 21
    for c in ["open", "next", "EW"]:
        np.testing.assert_allclose(overlap[c+"_x"], overlap[c+"_y"], atol=1e-7, rtol=0)
    a = pd.concat([h[~h.e.isin(live.e)], live], ignore_index=True).sort_values(["e","rank"])
    assert a[["open","next"]].gt(0).all().all() and not a.isna().any().any()
    assert not a.duplicated(["e", "ticker"]).any() and len(a) == 381
    a["r"] = a["next"] / a["open"] - 1
    a["locked"] = a.e.isin(live.e)
    f = pd.read_csv(ANALOG / "daily.csv")
    dates = list(cal.sessions_in_range("2026-06-30", "2026-12-31").strftime("%Y-%m-%d"))
    assert list(a.e.unique()) == dates[1:-1]
    assert len(f) == 256 and f.loc[f.actual.isna(), "date"].tolist() == [dates[-1]]*2
    f = f.set_index(["date", "fund"])
    assert f.index.is_unique
    history = []
    for i, (e, u) in enumerate(a.groupby("e"), 1):
        assert u["rank"].tolist() == [1, 2, 3] and u.t.eq(dates[i-1]).all() and u.exit.eq(dates[i+1]).all()
        assert u.EW.nunique() == 1
        row = dict(entry=e, decision=dates[i-1], exit=dates[i+1], tickers=u.ticker.tolist(),
                   k3=float(u.r.mean()), ew=float(u.EW.iloc[0]), locked=bool(u.locked.iloc[0]))
        for symbol in FUNDS:
            signal = f.loc[(e, symbol)]
            assert signal.through == row["decision"] and signal.main == signal.check
            assert signal.main in (-1, 1) and signal.actual == np.sign(signal.return_pct)
            row[symbol] = dict(side=int(signal.main), ret=float(signal.return_pct)/100)
        history.append(row)
    assert len(history) == 127 and history[-1]["entry"] == CUTOFF
    return history, a


def periods(rows):
    for tag, start in [("Jul+", "07"), ("Q4", "10"), ("Nov+", "11"), ("Dec", "12")]:
        yield tag, [r for r in rows if r["entry"][5:7] >= start]
    yield "Jul-Oct", rows[:86]
    for month in range(7, 13):
        name = f"2026-{month:02d}"
        yield name, [r for r in rows if r["entry"].startswith(name)]
    yield "last20", rows[-20:]
    yield "rank_locked", [r for r in rows if r["locked"]]


def worse(prev):
    groups = [[r["k3"] for r in prev if r["QQQ"]["side"] == s] for s in (-1, 1)]
    return all(groups) and statistics.mean(groups[0]) < min(0., statistics.mean(groups[1]))


def forward(history):
    rows = []
    for i, x in enumerate(history):
        cutoff = x["decision"]
        known = [r for r in history[:i] if r["exit"] <= cutoff]
        if not rows or rows[-1]["entry"][:7] != x["entry"][:7]:
            prev = str(pd.Period(x["entry"], freq="M") - 1)
            month = [r for r in known if r["entry"][:7] == prev]
            month_end = month[-1]["exit"] if month else ""
            mo = worse(month)
        last = known[-20:]
        use = len(last) == 20 and worse(last)
        down = x["QQQ"]["side"] == -1
        rows.append(dict(decision=cutoff, entry=x["entry"], exit=x["exit"],
                         qqq=x["QQQ"]["side"], last_exit=last[-1]["exit"] if last else "",
                         month_exit=month_end, prior20_active=use, month_active=mo, k3=x["k3"],
                         fixed=0 if down else x["k3"], prior20=0 if down and use else x["k3"],
                         prior_month=0 if down and mo else x["k3"]))
    return pd.DataFrame(rows).set_index("entry")


def intervals(rows, fund):
    rng = np.random.default_rng(20270101)
    n = len(rows)
    starts = rng.integers(n, size=(20000, (n+4)//5))
    ix = ((starts[:, :, None]+np.arange(5)) % n).reshape(len(starts), -1)[:, :n]
    side = np.array([r[fund]["side"] for r in rows])[ix]
    v = np.array([r["k3"] for r in rows])[ix]
    d, u = side == -1, side == 1
    valid = d.any(axis=1) & u.any(axis=1)
    out = dict(dual_draws=int(valid.sum()))
    for name, measure in [("avg", v), ("loss", v < 0)]:
        def avg(mask):
            return (measure * mask).sum(axis=1)[valid] / mask.sum(axis=1)[valid]
        lo, hi = np.percentile(100 * (avg(d) - avg(u)), [2.5, 97.5])
        out.update({name+"_lo":lo, name+"_hi":hi})
    return out


def report(rows, a):
    scored, diagnostic, names = [], [], []
    f = forward(rows)
    f.to_csv(D/"forward.csv", float_format="%.10f", lineterminator="\n")
    for label, values in periods(rows):
        days = [x["entry"] for x in values]
        path = f.loc[days]
        for fund in FUNDS:
            measure = market.summarize(values, fund)
            row = pd.json_normalize(measure, sep="_").iloc[0].to_dict()
            if fund == "QQQ":
                for key in ("prior20","prior_month"):
                    row[key] = _cum(path[key])
                    row[key+"_mdd"] = _drawdown(path[key])
                    row[key+"_skips"] = int((path[key] != path.k3).sum())
            if label in ("Jul+", "Nov+", "Q4", "Dec"):
                row.update(intervals(values, fund))
            scored.append(dict(window=label, fund=fund, **row))
        # Re-evaluate each skipped date independently, retaining all days in the main study.
        if label not in ("Jul+", "Nov+", "Q4", "Dec"):
            continue
        factors = defaultdict(float)
        for day, block in a[a.e.isin(days)].groupby("e"):
            if path.loc[day, "qqq"] != -1:
                continue
            sub = path.drop(day)
            diagnostic.append(dict(window=label, entry=day, tickers=" ".join(block.ticker),
                                   k3=path.loc[day,"k3"], gap_without_pp=100*(_cum(sub.fixed)-_cum(sub.k3))))
            for p in block.itertuples():
                factors[p.ticker] += 100 * p.r / 3
        assert abs(sum(factors.values()) - 100 * path.loc[path.qqq == -1, "k3"].sum()) < 1e-7
        for ticker, value in sorted(factors.items(), key=lambda x: -x[1]):
            names.append(dict(window=label, ticker=ticker, down_simple_pp=value))
    scores = pd.DataFrame(scored)
    for name, data in [("summary",scores), ("leave_one",pd.DataFrame(diagnostic)),
                       ("contributions",pd.DataFrame(names))]:
        data.to_csv(D/(name+".csv"), index=False, float_format="%.10f", lineterminator="\n")
    print(scores.loc[scores.fund == "QQQ", ["window","down_k_n","down_loss","down_avg","up_k_n","up_loss",
          "up_avg","full","cash","gap_pp","full_mdd","cash_mdd","prior20","prior_month","avg_lo","avg_hi"]].round(4).to_string(index=False))
    return scores


if __name__ == "__main__":
    rows, a = load()
    report(rows, a)
    frozen = dict(inputs="27af9790806b", rows=rows)
    text = json.dumps(common.clean(frozen), separators=(",", ":"), ensure_ascii=False, allow_nan=False)+"\n"
    dest = D/"history.json"
    if dest.exists():
        assert dest.read_text(encoding="utf8") == text
    else:
        dest.write_text(text, encoding="utf8", newline="\n")
    print("history", manifest.build([dest])["files"][0]["sha256"])
