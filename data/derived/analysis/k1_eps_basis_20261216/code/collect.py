"""K1 EPS 기준 점검 1단계 — 가격 조건(거래량 3배 + 5일 -3%)을 통과한 2026년 후보를 얼리고 두 EPS 자료를 받는다.

실행: py data/derived/analysis/k1_eps_basis_20261216/code/collect.py
출력: cache/live_events.json(원장에서 얼린 실전 사건), cache/zacks.json(나스닥 API, 일회성 제외 EPS),
      cache/yahoo_eps.json(야후 예상·발표·서프라이즈), results/candidates.csv
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from desk import erules as E  # noqa: E402

CACHE, RESULTS = HERE / "cache", HERE / "results"
CACHE.mkdir(exist_ok=True)
WIDE = ROOT / "data/derived/analysis/earnings_trend/results/events_wide.csv"
WIDE_EPS = ROOT / "data/derived/analysis/earnings_trend/results/wide_eps.csv"
SURPRISE = "https://api.nasdaq.com/api/company/{t}/earnings-surprise"


def price_pass(f: dict, sector: str) -> bool:
    return bool(E.PRED["vol_hi"][1](f, sector)) and bool(E.PRED["d5_dn"][1](f, sector))


def freeze_live() -> list[dict]:
    p = CACHE / "live_events.json"
    if not p.exists():
        s = E.read_state()
        rows = []
        for k, e in s["events"].items():
            if e.get("status") != "ok":
                continue
            rows.append({"key": k, "ticker": e["ticker"], "name": e.get("name", ""), "sector": e.get("sector", ""),
                         "reaction": e["reaction"], "cal_day": e["cal_day"], "entry": (e.get("entry_dates") or {}).get("6"),
                         "features": e["features"], "hits": e.get("hits", []), "out": e["out"]["o5_h20"],
                         "eps_yahoo": (s["eps"].get(k) or {}).get("value")})
        p.write_text(json.dumps({"updated_at": s["updated_at"], "latest_close": s["latest_close"], "events": rows},
                                ensure_ascii=False), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))["events"]


def candidates() -> pd.DataFrame:
    live = [{"set": "live", "ticker": e["ticker"], "name": e["name"], "sector": e["sector"], "reaction": e["reaction"],
             "report_day": e["cal_day"], "vol_ratio": e["features"]["vol_ratio"], "d5_x": e["features"]["d5_x"],
             "eps_yahoo": e["eps_yahoo"]}
            for e in freeze_live() if price_pass(e["features"], e["sector"])]
    w = pd.read_csv(WIDE)
    w = w[(w["reaction_date"] >= "2026-01-01") & (w["reaction_date"] < "2026-10-01") & (w["vol_ratio"] >= 3) & (w["d5_x"] <= -3)]
    res = [{"set": "research", "ticker": r["ticker"], "name": "", "sector": r["sector"], "reaction": r["reaction_date"],
            "report_day": r["date"], "vol_ratio": r["vol_ratio"], "d5_x": r["d5_x"], "eps_yahoo": r["eps_surprise"],
            "x_research": r.get("e5_h20_x")} for _, r in w.iterrows()]
    return pd.DataFrame(live + res)


def get_zacks(tickers: list[str]) -> dict:
    p = CACHE / "zacks.json"
    got = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for t in tickers:
        if t in got:
            continue
        rows = None
        for attempt in range(3):
            try:
                r = requests.get(SURPRISE.format(t=t.replace("-", "%25sl%25") if "-" in t else t), headers=E.NASDAQ_HEADERS, timeout=30)
                rows = (((r.json().get("data") or {}).get("earningsSurpriseTable") or {}).get("rows")) or []
                break
            except Exception as exc:  # 막히면 잠깐 쉬고 다시, 끝내 안 되면 None으로 남긴다
                print("zacks", t, type(exc).__name__)
                time.sleep(3)
        got[t] = rows
        time.sleep(0.25)
        if len(got) % 50 == 0:
            p.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    p.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    return got


def get_yahoo(live: pd.DataFrame) -> dict:
    import yfinance as yf
    p = CACHE / "yahoo_eps.json"
    got = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for _, r in live.iterrows():
        k = f"{r['ticker']}|{r['reaction']}"
        if k in got:
            continue
        try:
            f = yf.Ticker(r["ticker"]).get_earnings_dates(limit=8)
            row = None
            for ts, x in f.iterrows():
                if abs((ts.date() - date.fromisoformat(r["report_day"])).days) <= E.SEC_WINDOW_DAYS:
                    row = {"est": x["EPS Estimate"], "rep": x["Reported EPS"], "surp": x["Surprise(%)"]}
                    row = {a: (None if pd.isna(b) else float(b)) for a, b in row.items()}
                    break
            got[k] = row
        except Exception as exc:
            print("yahoo", k, type(exc).__name__)
        time.sleep(0.2)
    p.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
    return got


def zacks_row(rows: list[dict] | None, report_day: str) -> dict | None:
    for x in rows or []:
        d = pd.to_datetime(x.get("dateReported"), errors="coerce")
        if pd.notna(d) and abs((d.date() - date.fromisoformat(report_day)).days) <= 5:
            def num(v):
                return pd.to_numeric(str(v).replace(",", ""), errors="coerce")
            return {"z_eps": num(x["eps"]), "z_est": num(x["consensusForecast"]), "z_surp": num(x["percentageSurprise"])}
    return None


def main() -> None:
    c = candidates()
    print(c.groupby("set").size().to_dict())
    z = get_zacks(sorted(c["ticker"].unique()))
    y = get_yahoo(c[c["set"] == "live"])
    we = pd.read_csv(WIDE_EPS)
    we_key = {(r["ticker"], r["date"]): r for _, r in we.iterrows()}
    out = []
    for _, r in c.iterrows():
        d = dict(r)
        d.update(zacks_row(z.get(r["ticker"]), r["report_day"]) or {"z_eps": None, "z_est": None, "z_surp": None})
        if r["set"] == "live":
            q = y.get(f"{r['ticker']}|{r['reaction']}") or {}
            d.update({"y_est": q.get("est"), "y_rep": q.get("rep"), "y_surp_now": q.get("surp")})
        else:
            q = we_key.get((r["ticker"], r["report_day"]))
            d.update({"y_est": None if q is None else q.get("eps_est", q.get("eps_estimate")),
                      "y_rep": None if q is None else q.get("eps_reported"), "y_surp_now": r["eps_yahoo"]})
        out.append(d)
    df = pd.DataFrame(out).sort_values(["set", "reaction", "ticker"])
    df.to_csv(RESULTS / "candidates.csv", index=False, encoding="utf-8")
    print(df.groupby("set")[["eps_yahoo", "z_surp"]].count())


if __name__ == "__main__":
    main()
