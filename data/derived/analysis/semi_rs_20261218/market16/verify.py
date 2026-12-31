"""독립 재계산. study.py 집계와 데스크 손익 함수는 호출하지 않는다."""
from collections import defaultdict
from csv import DictReader
import json
from math import isclose, prod
from statistics import fmean, median
import sys

from capture import ANALOG, D, INPUT, N13, manifest

AUDIT = D.parent / "sector15"


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(DictReader(f))


def match(x, y):
    assert isclose(float(x), float(y), abs_tol=1e-8, rel_tol=0), (x, y)


def curve(xs):
    equity = peak = 1.
    drawdown = 0.
    for r in xs:
        equity *= 1 + r
        peak = max(peak, equity)
        drawdown = min(drawdown, equity / peak - 1)
    return equity - 1, drawdown


def compare_prices(rows):
    by_day = defaultdict(dict)
    for r in read(N13 / "input.csv"):
        if int(r["rank"]) <= 3:
            by_day[r["e"]][int(r["rank"])] = (r["ticker"], float(r["next"])/float(r["open"]) - 1)
    bench = {r["e"]: float(r["EW"]) for r in read(N13 / "bench.csv")}
    locks = json.loads((D/"paper.json").read_text(encoding="utf8"))
    for r in locks:
        e = r["entry_date"]
        by_day[e] = {i: (p["ticker"], p["exit"]/p["entry"] - 1) for i, p in enumerate(r["picks"], 1)}
        bench[e] = r["ew"]
    daily = {(r["date"], r["fund"]): r for r in read(ANALOG / "daily.csv")}
    assert sorted(by_day) == [r["entry"] for r in rows] and len(rows) == 127
    assert [r["entry"] for r in rows if r["locked"]] == [r["entry_date"] for r in locks]
    for i, r in enumerate(rows):
        e = r["entry"]
        assert r["decision"] == (rows[i-1]["entry"] if i else "2026-06-30")
        assert r["exit"] == (rows[i+1]["entry"] if i+1 < len(rows) else "2026-12-31")
        assert [by_day[e][j][0] for j in (1, 2, 3)] == r["tickers"]
        match(fmean(x[1] for x in by_day[e].values()), r["k3"])
        match(bench[e], r["ew"])
        for etf in ("QQQ", "SOXX"):
            d = daily[e, etf]
            assert d["through"] == r["decision"] and int(d["main"]) == r[etf]["side"]
            match(float(d["return_pct"])/100, r[etf]["ret"])
    return by_day


def conditional(prev):
    d = [x["k3"] for x in prev if x["QQQ"]["side"] == -1]
    u = [x["k3"] for x in prev if x["QQQ"]["side"] == 1]
    return bool(d and u and fmean(d) < 0 and fmean(d) < fmean(u))


def future(rows):
    records = read(D / "forward.csv")
    assert len(records) == len(rows)
    for i, (r, f) in enumerate(zip(rows, records)):
        # The entry immediately before today's entry closes at today's open, too late for the decision.
        before = rows[:max(0, i - 1)]
        if not i or r["entry"][:7] != rows[i-1]["entry"][:7]:
            prev_month = [x for x in before if int(x["entry"][5:7]) == int(r["entry"][5:7])-1]
            active = conditional(prev_month)
        rolling = len(before) >= 20 and conditional(before[-20:])
        assert r["entry"] == f["entry"] and r["decision"] == f["decision"] and r["exit"] == f["exit"]
        assert f["last_exit"] == (before[-1]["exit"] if before else "")
        assert f["month_exit"] == (prev_month[-1]["exit"] if prev_month else "")
        assert f["prior20_active"] == str(rolling) and f["month_active"] == str(active)
        for k, apply in [("k3", False), ("fixed", True), ("prior20", rolling), ("prior_month", active)]:
            match(f[k], 0 if apply and r["QQQ"]["side"] < 0 else r["k3"])
    return {r["entry"]: r for r in records}


def windows(rows):
    groups = {"Jul+": rows, "Jul-Oct": rows[:86], "last20": rows[-20:], "rank_locked": rows[-7:]}
    for n in range(7, 13):
        month = f"2026-{n:02}"
        groups[month] = [x for x in rows if x["entry"].startswith(month)]
    groups.update({"Q4": rows[-63:], "Nov+": rows[-41:], "Dec": rows[-21:]})
    return groups


def compare_outputs(groups, backtest, prices):
    scores = read(D / "summary.csv")
    assert len(scores) == 2 * len(groups)
    for score in scores:
        series, etf = groups[score["window"]], score["fund"]
        for side, name in [(-1, "down"), (1, "up"), (None, "base")]:
            sample = [x for x in series if side is None or x[etf]["side"] == side]
            k = [x["k3"] for x in sample]
            match(score[name+"_k_n"], len(k))
            hits = [x for x in sample if x[etf]["ret"]*x[etf]["side"] > 0]
            match(score[name+"_hits"], len(hits))
            match(score[name+"_hit_closed"], len(hits))
            match(score[name+"_hit_gain"], sum(x["k3"] > 0 for x in hits))
            match(score[name+"_loss"], sum(v < 0 for v in k))
            match(score[name+"_avg"], fmean(k))
            match(score[name+"_median"], median(k))
            match(score[name+"_excess"], fmean(x["k3"]-x["ew"] for x in sample))
        paths = dict(full=[r["k3"] for r in series],
                     cash=[r["k3"] if r[etf]["side"] > 0 else 0 for r in series])
        if etf == "QQQ":
            for field in ("prior20", "prior_month"):
                paths[field] = [float(backtest[r["entry"]][field]) for r in series]
        for key, seq in paths.items():
            cumulative, worst = curve(seq)
            match(score[key], cumulative)
            match(score[key+"_mdd"], worst)
    contributions = read(D/"contributions.csv")
    for key in ("Jul+", "Q4", "Nov+", "Dec"):
        subset = [r for r in groups[key] if r["QQQ"]["side"] == -1]
        names = defaultdict(float)
        for r in subset:
            for sym, ret in prices[r["entry"]].values():
                names[sym] += 100 * ret / 3
        compare = {x["ticker"]: x["down_simple_pp"] for x in contributions if x["window"] == key}
        assert set(compare) == set(names)
        for sym in names:
            match(compare[sym], names[sym])
        omitted = {x["entry"]: x for x in read(D/"leave_one.csv") if x["window"] == key}
        assert set(omitted) == {x["entry"] for x in subset}
        stayed = prod(1 + x["k3"] for x in groups[key] if x["QQQ"]["side"] > 0)
        for e, case in omitted.items():
            match(case["gap_without_pp"], 100*(stayed-prod(1+x["k3"] for x in groups[key] if x["entry"] != e)))

def sensitivity(rows):
    assert manifest.sha12(manifest.verify(AUDIT / "replay_manifest.json")) == "0968f1366739"
    changes = {x["e"]: float(x["k3"])/100 for x in read(AUDIT/"feed_changes.csv")}
    replay = read(AUDIT/"parity.csv")
    assert len(replay) == 120 and {x["e"] for x in replay if x["equal"] == "False"} == set(changes)
    assert len(changes) == 4 and max(changes) < "2026-10-01"
    updated = [dict(r, k3=changes.get(r["entry"], r["k3"])) for r in rows]
    print("Desk SIP alternative Jul+ full, cash", curve([r["k3"] for r in updated]),
          curve([r["k3"] if r["QQQ"]["side"] > 0 else 0. for r in updated]))
    for name in ("Jul+", "Q4", "Nov+", "Dec"):
        down = [r for r in windows(rows)[name] if r["QQQ"]["side"] < 0]
        correct = [r for r in down if r["QQQ"]["ret"] < 0]
        print(name, "QQQ down forecast and actual down, K3 profit", sum(x["k3"] > 0 for x in correct),
              "of", len(correct), "vs false alarms with K3 loss", sum(x["QQQ"]["ret"] > 0 and x["k3"] < 0
                                                                     for x in down), "of", len(down)-len(correct))


def rank_parity():
    """Optional original frozen prices, not part of the Git checkout."""
    from desk import market_analog as analog

    assert manifest.sha12(manifest.verify(ANALOG/"inputs_manifest.json")) == "d5bef4239eac"
    full = read(ANALOG/"through_1229.csv") + read(ANALOG/"settlement_1230.csv")
    forecasts = read(ANALOG/"daily.csv")
    assert len(forecasts) == 256
    for r in forecasts:
        prices = {x["date"]: float(x[r["fund"]]) for x in full if x["date"] <= r["through"]}
        first = analog.rank(r["date"], prices)[:3]
        assert [x["year"] for x in first] == list(map(int, r["years"].split()))
        assert analog._votes(first)["side"] == int(r["main"])
        match(first[0]["corr"], r["top_corr"])
    print("10-year forecast vote and first three years 256/256")


if __name__ == "__main__":
    assert manifest.sha12(manifest.verify(INPUT)) == "27af9790806b"
    freeze = json.loads((D/"history.json").read_text(encoding="utf8"))
    assert freeze["inputs"] == "27af9790806b"
    history = freeze["rows"]
    positions = compare_prices(history)
    compare_outputs(windows(history), future(history), positions)
    print("127 sessions, 381 positions, 26 summaries, 2 forward models and all contributions OK")
    sensitivity(history)
    if "--prices" in sys.argv:
        rank_parity()
