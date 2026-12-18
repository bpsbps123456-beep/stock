"""2025 엔진 행렬 3칸(+EW 1칸)을 엔진 함수를 쓰지 않는 단순 반복문으로 다시 계산해 맞춰 본다(1세대 BRIEF 부록 그대로).

칸: (1) S2|60m|W2|K3|TOP 진입 2025-08-14, (2) S2|15m|W2|K1|TOP 진입 2025-12-01(결정일 11-28 조기 폐장),
    (3) S2|240m|W2|K5|TOP 진입 2025-07-08(창에 07-03 조기 폐장 포함), (4) EW 진입 2025-12-31(마지막 날 종가 청산).
출력: accel2/results/main/sanity_loop_2025.json
"""
from __future__ import annotations

import json
import math
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(A)
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

CACHE = os.path.join(F, "cache", "sip5m_2025")
OUT = os.path.join(A, "results", "main")
EARLY = {date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)}
BPD = {15: 26, 40: 10, 60: 7, 240: 2}


def sessions():
    s = pd.read_parquet(os.path.join(CACHE, "SPY.parquet"))
    mins = s.index.hour * 60 + s.index.minute
    return sorted(set(s.index[(mins >= 570) & (mins < 960)].date))


def nslots(d):
    return 42 if d in EARLY else 78


def load(sym, sess):
    """dict 세션 -> (5분 종가 배열(채움 전), 5분 시가 배열)."""
    df = pd.read_parquet(os.path.join(CACHE, f"{sym}.parquet"))
    out = {}
    mins = df.index.hour * 60 + df.index.minute
    dates = df.index.date
    for d in sess:
        ns = nslots(d)
        c = [math.nan] * ns
        o = [math.nan] * ns
        sel = (dates == d) & (mins >= 570) & (mins < 570 + 5 * ns)
        for ts, row in df[sel].iterrows():
            k = (ts.hour * 60 + ts.minute - 570) // 5
            c[k] = row["Close"]
            o[k] = row["Open"]
        out[d] = (c, o)
    return out


def filled_closes(raw, sess):
    """세션별 채운 5분 종가. 정규장 봉이 하나도 없으면 None."""
    out, last = {}, math.nan
    for d in sess:
        c, _ = raw[d]
        if all(math.isnan(v) for v in c):
            out[d] = None
            last = math.nan
            continue
        f = []
        for v in c:
            if not math.isnan(v):
                last = v
            f.append(last)
        out[d] = f
    return out


def bar_closes(f5, d, m):
    step = m // 5
    ns = nslots(d)
    nb = -(-ns // step)
    return [f5[min((b + 1) * step, ns) - 1] for b in range(nb)]


def slope(xs, bpd):
    L = np.cumsum(xs)
    k = np.arange(1, len(xs) + 1, dtype=float)
    return float(np.polyfit(k, L, 1)[0]) * bpd


def open_px(raw, d):
    _, o = raw[d]
    for k in range(6):
        if not math.isnan(o[k]):
            return o[k]
    return math.nan


def s2_pick(F5, sess, t, m, W, K, tickers):
    """결정일 인덱스 t의 S2(m분, W) 상위 K."""
    need = sess[t - 2 * W: t + 1]          # 창 시작 직전 세션 + 2W 세션
    # 봉별 수익률: 종목마다 [직전 세션 마지막 종가] + 봉 종가들
    series = {}
    for s in tickers:
        if any(F5[s][d] is None for d in need):
            continue
        prev = F5[s][need[0]][-1]
        cl = []
        for d in need[1:]:
            cl.extend(bar_closes(F5[s][d], d, m))
        px = [prev] + cl
        series[s] = [px[i + 1] / px[i] - 1 for i in range(len(cl))]
    # B: 전체 유니버스에서 그 봉 수익률이 있는 종목 평균(창 안 결측 종목은 위에서 빠짐; 여기선 모든 종목이 같은 세션 자료라 동일)
    nbar = len(next(iter(series.values())))
    Bv = [np.mean([series[s][i] for s in series]) for i in range(nbar)]
    # 세션 경계: 앞 W 세션 봉 수
    nprior = sum(len(bar_closes([0] * nslots(d), d, m)) for d in need[1:W + 1])
    sig = {}
    for s, r in series.items():
        x = [math.log1p(r[i]) - math.log1p(Bv[i]) for i in range(nbar)]
        sig[s] = slope(x[nprior:], BPD[m]) - slope(x[:nprior], BPD[m])
    # 동점용 S0(일봉 x, 최근 W 세션)
    c16 = {s: [F5[s][d][-1] for d in sess[t - W: t + 1]] for s in series}
    rd = {s: [c16[s][i + 1] / c16[s][i] - 1 for i in range(W)] for s in series}
    Bd = [np.mean([rd[s][i] for s in rd]) for i in range(W)]
    s0 = {s: sum(math.log1p(rd[s][i]) - math.log1p(Bd[i]) for i in range(W)) for s in rd}
    order = sorted(series, key=lambda s: (-sig[s], -s0[s], s))
    return order[:K], sig


def main():
    sess = sessions()
    tickers = sorted(t for t in universe() if os.path.exists(os.path.join(CACHE, f"{t}.parquet")))
    raw = {s: load(s, sess) for s in tickers}
    F5 = {s: filled_closes(raw[s], sess) for s in tickers}
    si = {d: i for i, d in enumerate(sess)}
    mat = pd.read_parquet(os.path.join(OUT, "config_returns_2025_u51_open.parquet"))
    picks = pd.read_parquet(os.path.join(OUT, "picks_2025_u51_open_S2W2.parquet"))

    def hold(s, e):
        i = si[e]
        p0 = open_px(raw[s], e)
        p1 = open_px(raw[s], sess[i + 1]) if i + 1 < len(sess) else F5[s][e][-1]
        return p1 / p0 - 1

    cells = [("S2|60m|W2|K3|TOP", date(2025, 8, 14), 60, 3),
             ("S2|15m|W2|K1|TOP", date(2025, 12, 1), 15, 1),
             ("S2|240m|W2|K5|TOP", date(2025, 7, 8), 240, 5)]
    out = {"cells": []}
    for cfg, e, m, K in cells:
        t = si[e] - 1
        top, _ = s2_pick(F5, sess, t, m, 2, K, tickers)
        held = [s for s in top if not math.isnan(open_px(raw[s], e))]
        r = float(np.mean([hold(s, e) for s in held]))
        eng = float(mat.loc[pd.Timestamp(e), cfg])
        out["cells"].append({"config": cfg, "entry": str(e), "decision": str(sess[t]), "loop_picks": held,
                             "engine_picks": picks.loc[pd.Timestamp(e), cfg], "loop_ret": r, "engine_ret": eng,
                             "abs_diff": abs(r - eng)})
    e = date(2025, 12, 31)
    vals = [hold(s, e) for s in tickers if not math.isnan(open_px(raw[s], e))]
    ew = float(np.mean([v for v in vals if not math.isnan(v)]))
    out["cells"].append({"config": "EW", "entry": str(e), "loop_ret": ew, "engine_ret": float(mat.loc[pd.Timestamp(e), "EW"]),
                         "abs_diff": abs(ew - float(mat.loc[pd.Timestamp(e), "EW"]))})
    out["all_ok"] = all(c["abs_diff"] < 1e-10 and (c.get("loop_picks") is None or ",".join(c["loop_picks"]) == c["engine_picks"])
                        for c in out["cells"])
    with open(os.path.join(OUT, "sanity_loop_2025.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
