"""Cross-check without reusing the vote or return aggregation functions from the study."""
import argparse
import csv
from collections import defaultdict
from itertools import pairwise
import json
from math import isclose, prod
from statistics import correlation, fmean, median

from capture import A, B, D, FUNDS, INPUT, N, PRICES, manifest, sa


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def numeric(x, target):
    assert isclose(float(x), target, abs_tol=2e-8, rel_tol=1e-10), (x, target)


def vote(values):
    score = sum((a > 0) - (a < 0) for a in values)
    return "D" if score < 0 else "U" if score > 0 else "."


def rebuild(returns, year_length, i):
    # The 2026 list ends on the session *before* the forecast.
    assert len(returns[2026]) == i
    a = returns[2026]
    years = range(2016, 2026)
    past = {y: returns[y] for y in years}
    ends = {y:len(v) - year_length + i for y,v in past.items()}
    ordinals = {y:i for y,v in past.items() if len(v) > i}

    def ranked(where, delta=False):
        n = min(i, *where.values())
        def convert(x):
            return [b-a for a,b in pairwise(x)] if delta else x
        now = convert(a[-n:])
        scores = {y:correlation(now, convert(past[y][j-n:j])) for y,j in where.items()}
        return [past[y][where[y]] for y in sorted(where, key=lambda y:-scores[y])]

    level = ranked(ordinals)
    return (vote(level[:3]) + vote(level) + vote(ranked(ordinals, True)[:3]) +
            vote(ranked(ends)[:3]))


def raw_check(rows):
    assert manifest.sha12(manifest.verify(A / "inputs_manifest.json")) == "d5bef4239eac"
    data = read(A / "through_1229.csv") + read(A / "settlement_1230.csv")
    cal = sa.config.market_calendar()
    assert [x["date"] for x in data] == list(cal.sessions_in_range(
        "2015-12-31", "2026-12-30").strftime("%Y-%m-%d"))
    days = list(cal.sessions_in_range("2026-01-01","2026-12-31").strftime("%Y-%m-%d"))
    assert [r["entry"] for r in rows] == days[-128:]
    report = []
    for sym in FUNDS:
        for col in [sym, sym+"_check"]:
            returns = defaultdict(list)
            for p,q in pairwise(data):
                returns[int(q["date"][:4])].append(100 * (float(q[col])/float(p[col])-1))
            ytd = returns.pop(2026)
            diff = [0]*4
            moved = 0
            for row in rows:
                i = days.index(row["entry"])
                assert row["decision"] == days[i-1]
                actual = row[sym+"_pattern"]
                pred = rebuild({**returns, 2026:ytd[:i]}, len(days), i)
                diff = [k+int(x != y) for k,x,y in zip(diff, actual, pred)]
                moved += int((pred.count("D")>=3) != (actual.count("D")>=3))
                if pred != actual:
                    report.append(dict(entry=row["entry"], fund=sym, original=actual,
                                       yahoo=pred, threshold_changed=(pred.count("D")>=3) != (actual.count("D")>=3)))
                if col == sym:
                    assert pred == actual, (col,row["entry"],actual,pred)
            print(col, "128 x 4, mismatches", diff, "3+ changed", moved)


    import io
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["entry","fund","original","yahoo","threshold_changed"],
                            lineterminator="\n")
    writer.writeheader()
    writer.writerows(report)
    dest = D / "alternate_votes.csv"
    if dest.exists():
        assert dest.read_bytes() == output.getvalue().encode("utf8")
    else:
        dest.write_bytes(output.getvalue().encode("utf8"))


def result_checks():
    m = manifest.verify(INPUT)
    assert manifest.sha12(m) == "2225a757ef70"
    assert manifest.build([manifest.ROOT / f["path"] for f in m["files"]])["combined_sha256"] == m["combined_sha256"]
    rows, case = read(D / "daily.csv"), read(D / "case_only.csv")
    assert len(rows) == len({r["entry"] for r in rows}) == 127
    assert len(case)==1 and case[0]["entry"]=="2026-12-31" and rows[-1]["exit"]==case[0]["entry"]
    px = {(x["date"],x["symbol"]):float(x["close"]) for x in read(PRICES)}
    signals = {(x["date"],x["fund"]):x for x in read(A / "daily.csv")}
    hist = json.loads((B / "history.json").read_text(encoding="utf8"))["rows"]
    trades = {(p["e"],p["ticker"]):(float(p["open"]),float(p["next"])) for p in read(N/"input.csv")
              if int(p["rank"]) <= 3}
    for l in json.loads((B/"paper.json").read_text(encoding="utf8")):
        for x in l["picks"]:
            trades[l["entry_date"],x["ticker"]] = x["entry"], x["exit"]
    assert len(trades) == 381
    detail = read(D / "positions.csv")
    assert len(detail)==381
    for i,r in enumerate(rows+case):
        d = r["entry"]
        for f in FUNDS:
            a = signals[d,f]
            assert a["through"] == r["decision"]
            assert r[f+"_pattern"] == "".join({"1":"U","-1":"D","0":"."}[a[col]]
                                             for col in ["main","all_years","change","end"])
            assert int(r[f+"_votes"]) == r[f+"_pattern"].count("D")
            numeric(r[f+"_pct"], 100*(px[d,f]/px[r["decision"],f]-1))
        if i == 127:
            continue
        h = hist[i]
        assert h["entry"] == d and h["tickers"] == r["names"].split()
        numeric(r["k3"], 100*h["k3"])
        group = detail[3*i:3*i+3]
        for n,x in enumerate(group):
            s = h["tickers"][n]
            assert x["ticker"] == s and x["entry"] == d and int(x["rank"])==n+1
            a,b = trades[d,s]
            numeric(x["ret_pct"], 100*(b/a-1))
            numeric(x["day_pct"], 100*(px[d,s]/a-1))
        numeric(r["k3"], fmean(float(x["ret_pct"]) for x in group))
        numeric(r["intraday"], fmean(float(x["day_pct"]) for x in group))
        prior = rows[max(0,i-21):max(0,i-1)]
        assert all(x["exit"] <= r["decision"] for x in prior)
        for g in ("QQQ","SOXX","BOTH"):
            f = FUNDS if g=="BOTH" else [g]
            def event(x):
                return all(x[s+"_pattern"].count("D") >= 3 for s in f)
            a = [float(x["k3"]) for x in prior if event(x)]
            b = [float(x["k3"]) for x in prior if not event(x)]
            expect = bool(len(prior)==20 and a and b and fmean(a)<min(fmean(b),0) and event(r))
            assert str(expect) == r[g+"_skip20"] and int(r[g+"_prior_n"]) == len(a)

    def growth(u):
        return 100*(prod(1+float(x["k3"])/100 for x in u)-1)

    periods = {"Jul+":rows, "Q4":rows[-63:], "Nov+":rows[-41:], "Dec":rows[-21:],
               "last20":rows[-20:], "Jul-Oct":rows[:86]}
    data = read(D/"summary.csv") + read(D/"controls.csv") + read(D/"pattern_check.csv")
    by_group = {(x["window"],x["group"]):x for x in read(D/"diagnostics.csv")}
    assert len(data)==468 and len(by_group)==36
    for x in data:
        w,g,rule = x["window"], x["group"], x["rule"]
        z = periods[w] if w in periods else [r for r in rows if r["entry"].startswith(w)]
        f = FUNDS if g=="BOTH" else [g]

        def selected(r):
            if rule == "Dec31_like":
                return all(r[s+"_pattern"]==case[0][s+"_pattern"] for s in f)
            if rule[:2] == "ge":
                return all(int(r[s+"_votes"])>=int(rule[-1]) for s in f)
            if rule[:2] == "eq":
                return min(int(r[s+"_votes"]) for s in f)==int(rule[-1])
            return all(signals[r["entry"],s][rule]=="-1" for s in f)

        def hit(r):
            return all(px[r["entry"],s] < px[r["decision"],s] for s in f)

        ev = [r for r in z if selected(r)]
        vals = [float(r["k3"]) for r in ev]
        assert len(z)==int(x["days"]) and len(ev)==int(x["n"])
        assert sum(map(hit,ev))==int(x["hits"]) and sum(map(hit,z))==int(x["base_down"])
        assert sum(v<0 for v in vals)==int(x["losses"])
        numeric(x["full"],growth(z))
        numeric(x["skip"],growth([r for r in z if not selected(r)]))
        if vals:
            numeric(x["k3_avg"],fmean(vals))
            numeric(x["k3_med"],median(vals))
            numeric(x["event_cum"],growth(ev))
            numeric(x["hit_pct"],100*sum(map(hit,ev))/len(vals))
        else:
            assert not any(x[k] for k in ("k3_avg","hit_pct","event_cum"))
        if rule=="ge3":
            y = by_group[w,g]
            keep = [r for r in z if r[g+"_skip20"]=="False"]
            numeric(y["skip20_cum"],growth(keep))
            assert int(y["skip20_n"])==len(z)-len(keep)
            assert bool(y["avg_lo"])==(len(vals)>=5)
            if len(vals)>1:
                numeric(y["ex_best_avg"],(sum(vals)-max(vals))/(len(vals)-1))
                numeric(y["ex_worst_avg"],(sum(vals)-min(vals))/(len(vals)-1))
    print("ok 127 dates, 381 fills, 468 panels, 36 forward summaries, Dec 31 isolated")
    return rows + case


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", action="store_true", help="also use original 2015-26 local price files")
    args = parser.parse_args()
    all_days = result_checks()
    if args.raw:
        raw_check(all_days)
