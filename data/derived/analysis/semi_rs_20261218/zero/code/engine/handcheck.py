"""엔진 손검산: 원자료 5분봉에서 순수 파이썬 반복문으로 신호·진입가·설정 수익을 다시 계산해 엔진 출력과 대조한다.
engine.py의 배열 코드를 쓰지 않는다. engine.py가 끝에 부르고, 결과를 engine_notes.json의 hand_checks에 더한다."""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import date

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
Z = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(Z)
CACHE = os.path.join(F, "cache", "sip5m")
OUT = os.path.join(Z, "results", "engine")
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

TOL = 1e-9
_RAW = {}


def raw(sym):
    """date -> {분: (open, close, vwap, volume)}."""
    if sym not in _RAW:
        df = pd.read_parquet(os.path.join(CACHE, f"{sym}.parquet"))
        d = {}
        for ts, o, c, v, q in zip(df.index, df["Open"].tolist(), df["Close"].tolist(), df["VWAP"].tolist(), df["Volume"].tolist()):
            d.setdefault(ts.date(), {})[ts.hour * 60 + ts.minute] = (o, c, v, q)
        _RAW[sym] = d
    return _RAW[sym]


def sessions():
    return [d for d, rows in sorted(raw("SPY").items()) if any(570 <= m < 960 for m in rows)]


def last_minute(dt):
    return 12 * 60 + 55 if dt == date(2026, 11, 27) else 15 * 60 + 55


def day_open(sym, dt):
    bars = raw(sym).get(dt, {})
    for m in range(570, 600, 5):
        if m in bars:
            return bars[m][0]
    return None


def day_close(sym, dt):
    bars = raw(sym).get(dt, {})
    for m in range(last_minute(dt), 569, -5):
        if m in bars:
            return bars[m][1]
    return None


def prev_close(sym, dt):
    ss = sessions()
    i = ss.index(dt)
    return day_close(sym, ss[i - 1]) if i > 0 else None


def window(sym, dt, kind, N):
    """(창 수익, 봉 수익 목록) — 반복문 정의 그대로."""
    bars = raw(sym).get(dt, {})
    ref = day_open(sym, dt) if kind == "O" else prev_close(sym, dt)
    closes, last = [], None
    for k in range(N // 5):
        m = 570 + 5 * k
        if m in bars:
            last = bars[m][1]
        closes.append(last)
    if ref is None or closes[-1] is None:
        return None, None
    closes = [ref if c is None else c for c in closes]
    rets, prev = [], ref
    for c in closes:
        rets.append(c / prev - 1.0)
        prev = c
    return closes[-1] / ref - 1.0, rets


def signals(sym, dt, kind, N):
    ret, r = window(sym, dt, kind, N)
    retS, rS = window("SOXX", dt, kind, N)
    m1 = ret - retS
    m2 = sum(1 for a, b in zip(r, rS) if a > b) / len(r)
    num = sum(a for a, b in zip(r, rS) if b > 0)
    den = sum(b for b in rS if b > 0)
    m3 = num / den if any(b > 0 for b in rS) else float("nan")
    L, acc = [], 0.0
    for a, b in zip(r, rS):
        acc += math.log(1 + a) - math.log(1 + b)
        L.append(acc)
    n = len(L)
    kbar = (n + 1) / 2
    lbar = sum(L) / n
    m4 = sum((k + 1 - kbar) * (L[k] - lbar) for k in range(n)) / sum((k + 1 - kbar) ** 2 for k in range(n))
    return {"M1": m1, "M2": m2, "M3": m3, "M4": m4, "ret": ret}


def pm(sym, dt):
    bars = raw(sym).get(dt, {})
    sv, s = 0.0, 0.0
    for m in range(480, 570, 5):
        if m in bars:
            s += bars[m][2] * bars[m][3]
            sv += bars[m][3]
    return s / sv if sv >= 300 else None


def entry_vwap(sym, dt, minute):
    bars = raw(sym).get(dt, {})
    for m in (minute, minute + 5, minute + 10):
        if m in bars:
            return bars[m][2]
    return None


def next_open(sym, dt):
    ss = sessions()
    i = ss.index(dt)
    return day_open(sym, ss[i + 1]) if i + 1 < len(ss) else day_close(sym, dt)


def close_enough(a, b):
    if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return (a is None or (isinstance(a, float) and math.isnan(a))) and (b is None or (isinstance(b, float) and math.isnan(b)))
    return abs(a - b) <= TOL * max(1.0, abs(a), abs(b))


def main():
    sig = pd.read_parquet(os.path.join(OUT, "signals_main.parquet"))
    cr = pd.read_parquet(os.path.join(OUT, "config_returns_main.parquet"))
    picks = pd.read_parquet(os.path.join(OUT, "picks_main.parquet"))
    checks = []

    # 1) 2026-12-16 ALAB 개장 15분 M1~M4
    dt, sym = date(2026, 12, 16), "ALAB"
    h = signals(sym, dt, "O", 15)
    e = sig.loc[(pd.Timestamp(dt), sym)]
    checks.append({"case": "2026-12-16 ALAB O15 M1~M4", "loop": h,
                   "engine": {m: float(e[f"O15|{m}"]) for m in ("M1", "M2", "M3", "M4")} | {"ret": float(e["ret_O15"])},
                   "match": all(close_enough(h[m], float(e[f"O15|{m}"])) for m in ("M1", "M2", "M3", "M4"))
                   and close_enough(h["ret"], float(e["ret_O15"]))})

    # 2) 2026-11-30 CRDO 갭 포함 40분(C₋₁ = 11/27 조기 폐장 12:55 봉 종가) M1~M4
    dt, sym = date(2026, 11, 30), "CRDO"
    h = signals(sym, dt, "G", 40)
    e = sig.loc[(pd.Timestamp(dt), sym)]
    checks.append({"case": "2026-11-30 CRDO G40 M1~M4 (C-1 = 2026-11-27 12:55 close)", "loop": h,
                   "C_prev_loop": prev_close(sym, dt),
                   "engine": {m: float(e[f"G40|{m}"]) for m in ("M1", "M2", "M3", "M4")} | {"ret": float(e["ret_G40"])},
                   "match": all(close_enough(h[m], float(e[f"G40|{m}"])) for m in ("M1", "M2", "M3", "M4"))
                   and close_enough(h["ret"], float(e["ret_G40"]))})

    # 3) 2026-12-16 본 시험 O15|M1|K3|F0|X2: 51종목 M1을 반복문으로 다시 재고 상위 3 → 09:45 봉 VWAP → 12/17 시가
    dt = date(2026, 12, 16)
    rows = []
    for t in sorted(universe()):
        s = signals(t, dt, "O", 15) if window(t, dt, "O", 15)[0] is not None else None
        if s is not None:
            rows.append((-s["M1"], t))
    rows.sort()
    top = [t for _, t in rows[:3]]
    rets = [next_open(t, dt) / entry_vwap(t, dt, 585) - 1.0 for t in top]
    loop_ret = sum(rets) / len(rets)
    eng_ret = float(cr.loc[pd.Timestamp(dt), "O15|M1|K3|F0|X2"])
    eng_picks = picks.loc[pd.Timestamp(dt), "O15|M1|K3|F0|X2"].split(",")
    # P 창 보조: 같은 날 GLW P|M1
    pg = pm("GLW", dt) / prev_close("GLW", dt) - 1 - (pm("SOXX", dt) / prev_close("SOXX", dt) - 1)
    pg_e = float(sig.loc[(pd.Timestamp(dt), "GLW"), "P|M1"])
    checks.append({"case": "2026-12-16 O15|M1|K3|F0|X2 picks & return (+ GLW P|M1 same day)",
                   "loop_picks": top, "engine_picks": eng_picks, "loop_return": loop_ret, "engine_return": eng_ret,
                   "GLW_P_M1_loop": pg, "GLW_P_M1_engine": pg_e,
                   "match": top == eng_picks and close_enough(loop_ret, eng_ret) and close_enough(pg, pg_e)})

    path = os.path.join(OUT, "engine_notes.json")
    with open(path, encoding="utf-8") as fh:
        notes = json.load(fh)
    notes["hand_checks"] = checks
    notes["hand_checks_all_match"] = all(c["match"] for c in checks)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(notes, fh, ensure_ascii=False, indent=1)
    for c in checks:
        print(c["case"], "match" if c["match"] else "MISMATCH")
    return checks


if __name__ == "__main__":
    main()
