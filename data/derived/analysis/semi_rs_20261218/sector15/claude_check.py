"""Independent recalculation: top-3 same-sector events, buy at open, sell at next session open.
Read-only, standard library only. Returns are fractions internally, percent in the output; no costs."""
import ast
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import median

D = Path(__file__).resolve().parent
LO, CSV_HI, HI, TOL = "2026-07-01", "2026-12-23", "2026-12-29", 1e-7
STARTS = ("2026-07-01", "2026-10-01", "2026-11-01", "2026-12-01")
PAPER_DAYS = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]

def need(ok, msg):
    if not ok:
        raise SystemExit("ERROR: " + msg)

def mean(xs):
    return math.fsum(xs) / len(xs) if xs else None

def pct(x):
    return None if x is None else round(100 * x, 6)

def read_csv(name):
    with open(D.parent / "nasdaq13" / name, encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if LO <= r["e"][:10] <= CSV_HI]

def load_sectors():
    found = []
    for n in ast.parse((D.parents[4] / "watchlist.py").read_text(encoding="utf-8-sig")).body:
        targets = n.targets if isinstance(n, ast.Assign) else [n.target] if isinstance(n, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == "COMPANY_PROFILES" for t in targets):
            found.append(ast.literal_eval(n.value))
    need(len(found) == 1, "expected exactly one COMPANY_PROFILES assignment")
    return {k: v[0] for k, v in found[0].items()}

def load_history():
    bench, raw = {}, {}
    for r in read_csv("bench.csv"):
        need(r["e"][:10] not in bench, "duplicate bench date " + r["e"])
        bench[r["e"][:10]] = float(r["EW"])
    for r in read_csv("input.csv"):
        slot, rank = raw.setdefault(r["e"][:10], {}), float(r["rank"] or "nan")
        if rank in (1, 2, 3):
            need(rank not in slot, "duplicate rank on " + r["e"])
            slot[int(rank)] = r
    out, incomplete = {}, sorted(e for e, s in raw.items() if len(s) != 3)
    for e, s in raw.items():
        if len(s) == 3:
            need(e in bench, "no EW for " + e)
            p = [s[k] for k in (1, 2, 3)]
            out[e] = dict(t=p[0]["t"][:10], x=p[0]["exit"][:10], names=[r["ticker"].strip() for r in p],
                          buy=[float(r["open"]) for r in p], sell=[float(r["next"]) for r in p], ew=bench[e])
    return out, incomplete, sorted(set(bench) ^ set(raw))

def load_paper():
    out, field_mismatch = {}, []
    for line in (D / "paper.jsonl").read_text(encoding="utf-8-sig").split("\n"):
        r = json.loads(line) if line.strip() else {"entry_date": ""}
        e = r["entry_date"][:10]
        if e in PAPER_DAYS:
            p = r["picks"][:3]
            need(e not in out and len(p) == 3, "duplicate or short paper row " + e)
            out[e] = dict(t=r["decision_date"][:10], x=r["exit_date"][:10], names=[q["ticker"].strip() for q in p],
                          buy=[float(q["entry"]) for q in p], sell=[float(q["exit"]) for q in p], ew=float(r["ew"]))
            if list(r["tickers"])[:3] != out[e]["names"]:
                field_mismatch.append(e)
    need(sorted(out) == PAPER_DAYS, "paper dates found: " + ",".join(sorted(out)))
    return out, field_mismatch

def compare(a, b):
    same = a["names"] == b["names"]
    gap = max(abs(x - y) for k in ("buy", "sell") for x, y in zip(a[k], b[k])) if same else None
    ew_gap = abs(a["ew"] - b["ew"])
    return dict(tickers_equal=same, dates_equal=(a["t"], a["x"]) == (b["t"], b["x"]), max_price_diff=gap,
                ew_diff=ew_gap, ok=same and gap <= TOL and ew_gap <= TOL)

def analyse(e, d, sectors):
    need(all(math.isfinite(v) and v > 0 for v in d["buy"] + d["sell"]) and math.isfinite(d["ew"]), "bad number " + e)
    rets = [s / b - 1 for b, s in zip(d["buy"], d["sell"])]
    groups = [sectors.get(n) for n in d["names"]]  # unknown tickers never match each other
    sector = next((g for g, c in Counter(g for g in groups if g).items() if c >= 2), "")
    hit = [r for r, g in zip(rets, groups) if sector and g == sector]
    rest = [r for r, g in zip(rets, groups) if not sector or g != sector]
    return dict(e=e, ew=d["ew"], sector=sector, r3=mean(rets), hit=hit, rest=rest, m=mean(hit))

def stats(days, key):
    if not days:
        return {"days": 0}
    v, ranked = [d[key] for d in days], sorted((d[key], d["e"]) for d in days)
    return dict(days=len(v), wins=sum(x > 0 for x in v), mean_pct=pct(mean(v)), median_pct=pct(median(v)),
                compounded_pct=pct(math.prod(1 + x for x in v) - 1), mean_excess_ew_pp=pct(mean([d[key] - d["ew"] for d in days])),
                best=[ranked[-1][1], pct(ranked[-1][0])], worst=[ranked[0][1], pct(ranked[0][0])])

def window(start, rows):
    ev = [d for d in rows if d["e"] >= start and d["sector"]]
    no = [d for d in rows if d["e"] >= start and not d["sector"]]
    two = [d for d in ev if len(d["hit"]) == 2]
    gaps = [d["m"] - d["rest"][0] for d in two]
    return dict(event_equal3=stats(ev, "r3"), no_event_equal3=stats(no, "r3"), event_matched_group=stats(ev, "m"),
                exactly_two_days=len(two), both_positive=sum(min(d["hit"]) > 0 for d in two),
                pair_beats_isolated=sum(g > 0 for g in gaps), pair_minus_isolated_mean_pp=pct(mean(gaps)),
                triples=len(ev) - len(two), cybersecurity_entry_dates=[d["e"] for d in ev if is_cyber(d["sector"])],
                event_minus_none_mean_pp=pct(mean([d["r3"] for d in ev]) - mean([d["r3"] for d in no])) if ev and no else None,
                matched_minus_equal3_mean_pp=pct(mean([d["m"] - d["r3"] for d in ev])))

def is_cyber(label):
    return any(k in label.lower() for k in ("cyber", "사이버", "보안"))

def main():
    sectors, (hist, incomplete, date_gaps), (paper, field_mismatch) = load_sectors(), load_history(), load_paper()
    days = dict(sorted({**hist, **paper}.items()))  # paper wins on overlap
    rows, keys = [analyse(e, d, sectors) for e, d in days.items()], list(days)
    checks = dict(entry_days=len(days), first=keys[0], last=keys[-1], incomplete_input_dates=incomplete,
                  bench_input_date_differences=date_gaps, paper_ticker_field_mismatch=field_mismatch,
                  exit_not_next_entry=[a for a, b in zip(keys, keys[1:]) if days[a]["x"] != b],
                  tickers_without_sector=sorted({n for d in days.values() for n in d["names"]} - set(sectors)),
                  cyber_labels=sorted({g for g in sectors.values() if is_cyber(g)}),
                  overlap={e: compare(hist[e], paper[e]) for e in sorted(set(hist) & set(paper))})
    result = dict(checks=checks, windows={s + ".." + HI: window(s, rows) for s in STARTS},
                  audit={d["e"]: [d["sector"], pct(d["r3"]), pct(d["m"])] for d in rows})
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False))

if __name__ == "__main__":
    main()