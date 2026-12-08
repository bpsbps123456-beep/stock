"""뉴스 근거 탭(desk_system.md §13) 수익 점검 — 탭이 이미 쌓은 기록을 '그 신호에 샀다면'으로 다시 읽는다.

1. 바닥 확인(저점 대비 +7% 반등, §13.6) 날 SOXX 종가 매수 → 20거래일 뒤 종가(desk.bottom의 signals.ret20)
   대 같은 기간 아무 날 20거래일 보유(yfinance SOXX 수정 종가).
2. 종이 기록 채점: 10거래일 예상 최저(§13.6.1)·변동성 관찰(§13.6.2)·뉴스 계열 20일 저점 유지(signal_audit).
3. 뉴스 원장 활동(기사·판단 수, 계열 표시)과 매수 복귀(R) 전방 채점 건수.
새 규칙은 만들지 않는다. 결과는 같은 폴더 news_check.json.

    py data/derived/analysis/desk_tab_review_20261208/news_check.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from desk import bottom, news  # noqa: E402

PERIODS = {"2026 전체": ("2026-01-01", "2026-12-31"), "2026 하반기(6/1~)": ("2026-06-01", "2026-12-31"),
           "최근 분기(9/1~)": ("2026-09-01", "2026-12-31"), "2024~2025(보조)": ("2024-01-01", "2025-12-31")}


def soxx_baseline() -> dict:
    import yfinance as yf

    c = yf.download("SOXX", start="2023-11-01", end="2026-12-09", auto_adjust=True, progress=False)["Close"].squeeze()
    f = (c.shift(-20) / c - 1) * 100
    out = {}
    for name, (a, b) in PERIODS.items():
        x = f[(f.index >= a) & (f.index <= b)].dropna()
        out[name] = {"n": int(len(x)), "mean": round(float(x.mean()), 2), "median": round(float(x.median()), 2),
                     "up": round(float((x > 0).mean()) * 100, 1)}
    return out


def main() -> dict:
    p = bottom.payload()
    sig = [s for s in p["signals"] if s.get("ret20") is not None]
    confirm = {}
    for name, (a, b) in PERIODS.items():
        xs = [s["ret20"] * 100 for s in sig if a <= s["date"] <= b]
        confirm[name] = {"n": len(xs), "mean": round(float(np.mean(xs)), 2) if xs else None,
                         "median": round(float(np.median(xs)), 2) if xs else None,
                         "up": sum(x > 0 for x in xs), "broke": sum(1 for s in sig if a <= s["date"] <= b and s["status"] == "broke")}
    rows = [{"date": s["date"], "close": round(s["close"], 2), "up": round(s["up"] * 100, 1), "status": s["status"],
             "ret20": None if s.get("ret20") is None else round(s["ret20"] * 100, 2),
             "worst": None if s.get("worst") is None else round(s["worst"] * 100, 2)} for s in p["signals"]]
    led = json.loads((ROOT / "data" / "news_evidence" / "ledger.json").read_text(encoding="utf-8"))
    rec = sorted(e.get("recorded_at", "") for e in led.get("events", []))
    fr = news.payload()["forward_r"]
    out = {"confirm_ret20": confirm, "soxx_any_day_20": soxx_baseline(), "confirm_rows": rows,
           "outlook_paper": p["outlook"].get("paper"), "volatility_paper": p["volatility"].get("paper"),
           "news_audit": [{k: r.get(k) for k in ("id", "label", "hits", "n", "pending", "baseline_hits", "baseline_n")}
                          for r in p["signal_audit"].get("rows", [])],
           "ledger": {"events": len(led.get("events", [])), "assessments": len(led.get("assessments", [])),
                      "by_month": dict(sorted(Counter(r[:7] for r in rec).items())),
                      "family_tagged": sum(1 for e in led.get("events", []) if e.get("family"))},
           "forward_r": {"n": fr["all"]["n"], "n10": fr["all"]["n10"]}}
    (HERE / "news_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=1))
