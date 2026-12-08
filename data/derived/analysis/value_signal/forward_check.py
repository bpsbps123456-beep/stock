"""저평가 표시(§8.4)를 공개(2026-10-10) 뒤 두 달로 다시 잰다 — production_check와 같은 규칙·같은 지표.

2026-12-08에 받은 yfinance eps_trend의 current·30·60·90일 전 값은 12/8·11/8·10/9·9/9 시점이다.
  W3 신호 10/9 (9/9→10/9 변화) → 결과 10/9→11/8
  W4 신호 11/8 (10/9→11/8 변화) → 결과 11/8→12/8(12/7 종가)
  W3 두 달: 신호 10/9 → 12/8
결과는 지도 상장 회사 전체 중앙값 대비(%p)다. 애널리스트 수는 지금 값을 쓴다(원 연구와 같은 한계).
새 문턱·변형은 시험하지 않는다. 지도·판정 코드(desk.tour·desk.value)가 있어야 돈다 — 2026-12-08에 AI 산업
지도를 지우기 전에 돌렸다. 다시 돌리려면 그 직전 커밋의 desk/를 되살린다.

    py data/derived/analysis/value_signal/forward_check.py [--refresh]
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import analyze  # noqa: E402  같은 폴더 원 연구: _estimates(eps_trend·애널리스트 수), px_on
from desk import tour, value  # noqa: E402

TODAY = pd.Timestamp("2026-12-08")
DATES = {"current": TODAY, "30daysAgo": TODAY - pd.Timedelta(days=30),
         "60daysAgo": TODAY - pd.Timedelta(days=60), "90daysAgo": TODAY - pd.Timedelta(days=90)}
EST = HERE / "estimates_20261208.json"
PX = HERE / "closes_20261208.csv"
OUT = HERE / "forward_check_20261208.json"
WINDOWS = (("W3 신호 10/9 → 11/8", "90daysAgo", "60daysAgo", "30daysAgo"),
           ("W4 신호 11/8 → 12/7", "60daysAgo", "30daysAgo", "current"),
           ("W3 신호 10/9 → 12/7 (2개월)", "90daysAgo", "60daysAgo", "current"))


def main(refresh: bool) -> dict:
    m = tour.load_map()
    cands = value.map_symbols(m)
    allsyms = sorted({s for c in cands.values() for s in c})
    if refresh or not PX.exists():
        import yfinance as yf

        yf.download(allsyms + ["SOXX"], start="2026-08-01", end="2026-12-09", auto_adjust=True,
                    progress=False, threads=True)["Close"].to_csv(PX)
    px = pd.read_csv(PX, index_col=0, parse_dates=True)
    sym_of = {t: next((s for s in c if s in px and px[s].notna().any()), None) for t, c in cands.items()}
    sym_of = {t: s for t, s in sym_of.items() if s}
    if refresh or not EST.exists():
        with ThreadPoolExecutor(max_workers=8) as pool:
            est = dict(pool.map(analyze._estimates, sorted(set(sym_of.values()))))
        EST.write_text(json.dumps(est, ensure_ascii=False, indent=1), encoding="utf-8")
    est = json.loads(EST.read_text(encoding="utf-8"))
    zones, main_zone = value.zone_index(m)
    out = {"fetched": TODAY.date().isoformat(), "dates": {k: v.date().isoformat() for k, v in DATES.items()},
           "population": {"listed_placed": len(cands), "resolved": len(sym_of)},
           "soxx": {}, "windows": []}
    for label, start, end, fend in WINDOWS:
        rows = {}
        for t, s in sym_of.items():
            y1 = (est.get(s) or {}).get("+1y") or {}
            e = {"+1y": {"current": y1.get(end), "30daysAgo": y1.get(start)}, "analysts": (est.get(s) or {}).get("analysts")}
            rows[t] = value.measure(e, analyze.px_on(px, s, DATES[end]), analyze.px_on(px, s, DATES[start]))
        res = value.judge(rows, zones, main_zone)
        fwd = {t: (lambda a, b: b / a - 1 if a and b else None)(analyze.px_on(px, s, DATES[end]), analyze.px_on(px, s, DATES[fend]))
               for t, s in sym_of.items()}
        alive = {t: f for t, f in fwd.items() if f is not None}
        med = float(np.median(list(alive.values())))
        ex = {t: f - med for t, f in alive.items()}
        zex = {z: float(np.median([ex[t] for t in dict.fromkeys(zones[z]) if t in ex]))
               for z in res["zones"] if any(t in ex for t in zones[z])}
        zr = res["zones"]
        order = sorted(zr, key=lambda z: zr[z]["dV"])
        third = max(1, int(len(order) / 3))
        flagged = [z for z in order if zr[z]["flag"]]
        dear = order[-third:]
        comp = [t for t, c in res["companies"].items() if c["flag"] and t in ex]
        rest = [t for t, c in res["companies"].items() if not c["flag"] and t in ex and value.usable(rows[t])]
        soxx = (lambda a, b: b / a - 1 if a and b else None)(analyze.px_on(px, "SOXX", DATES[end]), analyze.px_on(px, "SOXX", DATES[fend]))
        out["windows"].append({
            "label": label, "universe_median": round(med * 100, 2), "soxx": None if soxx is None else round(soxx * 100, 2),
            "measured": sum(value.usable(r) for r in rows.values()), "zones_judged": len(order),
            "zone_flag": {"n": len(flagged), "zones": flagged,
                          "median_ex": round(float(np.median([zex[z] for z in flagged])) * 100, 2) if flagged else None,
                          "hit": round(float(np.mean([zex[z] > 0 for z in flagged])) * 100) if flagged else None},
            "zone_dear": {"n": len(dear), "median_ex": round(float(np.median([zex[z] for z in dear])) * 100, 2),
                          "hit": round(float(np.mean([zex[z] > 0 for z in dear])) * 100)},
            "company_flag": {"n": len(comp), "tickers": sorted(comp),
                             "mean_ex": round(float(np.mean([ex[t] for t in comp])) * 100, 2) if comp else None,
                             "median_ex": round(float(np.median([ex[t] for t in comp])) * 100, 2) if comp else None,
                             "hit": round(float(np.mean([ex[t] > 0 for t in comp])) * 100) if comp else None,
                             "rest_mean_ex": round(float(np.mean([ex[t] for t in rest])) * 100, 2) if rest else None}})
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main("--refresh" in sys.argv), ensure_ascii=False, indent=1))
