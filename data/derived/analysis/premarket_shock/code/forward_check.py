"""급락 후 담기(desk_system.md §10) 공개 뒤 두 달 재검증 — 화면의 정규장 규칙을 제품 코드 그대로 다시 돌린다.

대상: 지금 데스크 종목표(dip.universe, 시총 10억 달러 이상 미국 보통주)에서 그날 정규장 저가가 전일 정규장 종가보다
7% 이상 낮았던 날(연구와 같은 '한 번이라도 -7%' 사건). 기간은 Yahoo 5분봉이 남아 있는 최근 60일(2026-10-09~).
규칙: desk.dip.intraday_rules(5분봉) — 시가 / 10:00 / 저점+2% 반등 / VWAP 회복 / 15분 고가 돌파 / 바닥 15분 유지.
성적(연구·화면과 같은 정의): 진입가에서 +2% 지정가(다음 봉부터 그날 마감까지 고가로 판정), 못 닿으면 다음 날 정규장 시가.
바닥 15분은 11:00까지 '매수 전 저가 -1%'를 봉 저가가 닿으면 손절하는 변형도 잰다(같은 봉에서 익절·손절이 겹치면 손절).
비용·호가 차이는 넣지 않는다(§10.1: 급락주 장전 호가 0.5~2%). 새 문턱·변형은 시험하지 않는다.

    py data/derived/analysis/premarket_shock/code/forward_check.py [--refresh]
결과: ../results/forward_check_20261208.csv(사건별), ../results/forward_check_20261208.json(요약).
5분봉 캐시는 저장소 밖(%TEMP%)의 CSV(gzip)다(다시 받을 수 있음).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
from desk import config, dip  # noqa: E402

OUT = HERE.parent / "results"
CACHE = Path(os.environ.get("TEMP", "/tmp")) / "gbrc_dip_forward_5m.csv.gz"
DAILY_START, DAILY_END = "2026-09-25", "2026-12-09"
FIRST_DAY = pd.Timestamp("2026-10-09").date()
TP = 2.0
RULES = ("open", "t1000", "rev2", "vwap", "orb15", "hold15")
COLS = ["Open", "High", "Low", "Close", "Volume"]


def daily_candidates(symbols: list[str]) -> list[tuple[str, object]]:
    import yfinance as yf

    px = yf.download(symbols, start=DAILY_START, end=DAILY_END, interval="1d", auto_adjust=False,
                     progress=False, threads=True, group_by="column")
    low, close = px["Low"], px["Close"]
    prev = close.shift(1)
    hit = (low / prev - 1) * 100 <= -dip.DROP
    out = []
    for day, row in hit.iterrows():
        if day.date() < FIRST_DAY:
            continue
        out += [(t, day.date()) for t in row.index[row.fillna(False).to_numpy()]]
    return out


def _load_cache() -> dict[str, pd.DataFrame]:
    if not CACHE.exists():
        return {}
    df = pd.read_csv(CACHE)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.tz_convert(config.NY)
    return {t: g.set_index("ts")[COLS] for t, g in df.groupby("ticker")}


def _save_cache(bars: dict[str, pd.DataFrame]) -> None:
    parts = [b.assign(ticker=t).rename_axis("ts").reset_index() for t, b in bars.items()]
    if parts:
        pd.concat(parts).to_csv(CACHE, index=False, compression="gzip")


def five_minute(symbols: list[str], refresh: bool) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    bars = {} if refresh else _load_cache()
    need = [s for s in symbols if s not in bars]
    for i in range(0, len(need), 80):
        chunk = need[i:i + 80]
        frame = yf.download(chunk, interval="5m", period="60d", prepost=False, auto_adjust=False,
                            progress=False, threads=True, group_by="ticker")
        for sym in chunk:
            try:
                b = frame[sym] if isinstance(frame.columns, pd.MultiIndex) else frame
            except KeyError:
                continue
            b = b[COLS].dropna(subset=["Open", "Close"])
            if len(b):
                b.index = b.index.tz_convert(config.NY)
                bars[sym] = b
        print(f"  5분봉 {min(i + 80, len(need))}/{len(need)}", flush=True)
    if need:
        _save_cache(bars)
    return bars


def outcome(row: dict) -> float | None:
    """+2% 지정가, 못 닿으면 다음 날 시가(%)."""
    if row.get("at") is None:
        return None
    if row.get("tp2_at"):
        return TP
    return row.get("next_open")


def hold15_with_stop(reg: pd.DataFrame, c0: float, next_open: float | None) -> float | None:
    """바닥 15분 + 11:00까지 매수 전 저가 -1% 손절(봉 저가가 닿으면). 같은 봉에 익절·손절이 함께 있으면 손절."""
    bh = dip.bottom_hold(reg, c0, 5)
    i = bh.get("signal_i")
    if i is None:
        return None
    px, low_before = float(reg.Close.iloc[i]), float(reg.Low.iloc[:i + 1].min())
    end = dip._minutes(reg.index) + 5
    stop_px = low_before * (1 - dip.HOLD_STOP / 100)
    for j in range(i + 1, len(reg)):
        lo, hi = float(reg.Low.iloc[j]), float(reg.High.iloc[j])
        if end[j] <= dip.WINDOW_END and lo <= stop_px:
            return (stop_px / px - 1) * 100
        if hi >= px * (1 + TP / 100):
            return TP
    return (next_open / px - 1) * 100 if next_open else None


def main(refresh: bool) -> dict:
    uni = dip.universe()
    cands = daily_candidates(sorted(uni))
    print(f"후보 사건 {len(cands)}건 · 종목 {len({t for t, _ in cands})}개", flush=True)
    bars = five_minute(sorted({t for t, _ in cands}), refresh)
    rows = []
    for t, day in cands:
        b = bars.get(t)
        if b is None:
            continue
        s = dip.split_sessions(b, day)
        reg, prev = s["reg"], s["prev_reg"]
        if reg.empty or prev.empty:
            continue
        c0 = float(prev.Close.iloc[-1])
        if float(reg.Low.min()) > c0 * (1 - dip.DROP / 100):   # 5분봉으로도 -7%가 확인된 날만
            continue
        res = {r["rule"]: r for r in dip.intraday_rules(reg, 5, s["next_open"], c0)}
        rec = {"ticker": t, "day": day.isoformat(), "sector": (uni.get(t) or {}).get("sector"),
               "low_vs_c0": round((float(reg.Low.min()) / c0 - 1) * 100, 2),
               "has_next_open": s["next_open"] is not None}
        for k in RULES:
            r = res.get(k) or {}
            rec[f"{k}_at"] = r.get("at")
            rec[f"{k}_ret"] = outcome(r)
        rec["hold15_stop_ret"] = hold15_with_stop(reg, c0, s["next_open"]) if rec["hold15_at"] else None
        rows.append(rec)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "forward_check_20261208.csv", index=False, encoding="utf-8-sig")

    def stats(sub: pd.DataFrame, col: str) -> dict:
        x = sub[col].dropna().astype(float)
        if x.empty:
            return {"n": 0}
        sd = x.std(ddof=1)
        t = float(x.mean() / (sd / np.sqrt(len(x)))) if len(x) > 2 and sd > 0 else None
        return {"n": int(len(x)), "mean": round(float(x.mean()), 3), "median": round(float(x.median()), 3),
                "win": round(float((x > 0).mean()) * 100, 1), "worst": round(float(x.min()), 2),
                "t": None if t is None else round(t, 2)}

    halves = {"전체 10/9~12/7": df, "앞 10/9~11/6": df[df.day <= "2026-11-06"], "뒤 11/9~12/7": df[df.day >= "2026-11-09"]}
    summary = {"events": int(len(df)), "tickers": int(df.ticker.nunique()) if len(df) else 0,
               "tp": TP, "exit": "+2% 지정가, 못 닿으면 다음 날 정규장 시가(비용 없음)", "periods": {}}
    for name, sub in halves.items():
        summary["periods"][name] = {"events": int(len(sub)),
                                    **{k: stats(sub, f"{k}_ret") for k in RULES},
                                    "hold15_stop": stats(sub, "hold15_stop_ret")}
    (OUT / "forward_check_20261208.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(main("--refresh" in sys.argv), ensure_ascii=False, indent=1))
