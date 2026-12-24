"""방법 메뉴 26개의 하루 수익(9세대 갈아타기 연구, BRIEF.md). 갈아타기 성적은 여기서 계산하지 않는다.

고르기 12개 × 파는 시각 2개(산 날 10:00 ET, 다음 날 시가) + 현금 + QQQ. 진입일 2026-01-02~12-22, 비용 0%, 3종목 같은 금액, 빈 몫은 현금.
출력: ../results/methods.csv(진입일 × 방법), bench.csv(100종목 평균·QQQ), picks.csv
실행: py -W ignore methods.py   (약 40초)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.dirname(HERE)
F = os.path.dirname(A)
CA, CX = os.path.join(F, "cache", "adapt"), os.path.join(F, "cache", "exit")
RES = os.path.join(A, "results")
EVE = {"E1": "2일 가속(지금 규칙)", "E2": "5일 강세", "E3": "20일 강세", "E4": "하루 급락", "E5": "5일 급락", "E6": "거래량 급증(오른 날)"}
SCAN = {"S1": "시가 대비", "S2": "전일 대비", "S3": "깨끗한 상승", "S4": "개장 거래량 급증", "S5": "프리장 고점 돌파", "S6": "가속 10위 안 + 모양"}
EXITS = {"1000": "산 날 24:00", "NEXT": "다음 날 시가"}
FIRST, LAST = "2026-01-02", "2026-12-22"


def _bars(files, cols, start, step, n, sym, di):
    out = {c: np.full((len(sym), len(di), n), np.nan) for c in cols}
    si = {s: i for i, s in enumerate(sym)}
    for f in files:
        d = pd.read_parquet(f, columns=["symbol", "t"] + sorted(set(cols) | {"v"}))
        t = d.t.dt.tz_convert("America/New_York")
        k = ((t.dt.hour * 60 + t.dt.minute - start) // step).to_numpy()
        s, day = d.symbol.map(si).to_numpy(float), t.dt.strftime("%Y-%m-%d").map(di).to_numpy(float)
        ok = np.isfinite(s) & np.isfinite(day) & (k >= 0) & (k < n) & (d.v.to_numpy() > 0)
        ix = (s[ok].astype(int), day[ok].astype(int), k[ok])
        for c in cols:
            out[c][ix] = d[c].to_numpy(float)[ok]
    return out


def load():
    mem = {**json.load(open(os.path.join(RES, "members_h1.json"), encoding="utf-8")),
           **json.load(open(os.path.join(F, "exit", "results", "members_h2.json"), encoding="utf-8"))}
    dly = pd.read_parquet(os.path.join(CA, "bars1d.parquet"))
    dly["d"] = dly.t.dt.strftime("%Y-%m-%d")
    days = sorted(dly.loc[dly.symbol == "SPY", "d"].unique())
    sym = sorted(dly.symbol.unique())
    di = {d: i for i, d in enumerate(days)}
    piv = lambda c: dly.pivot(index="symbol", columns="d", values=c).reindex(index=sym, columns=days).to_numpy(float)
    m1 = _bars([os.path.join(CA, "bars1m_open_h1.parquet"), os.path.join(CX, "bars1m_open.parquet")], ["o", "h", "l", "c", "v"], 570, 1, 35, sym, di)
    pre = _bars([os.path.join(CA, "bars5m_pre_h1.parquet"), os.path.join(CX, "bars5m_ext.parquet")], ["h"], 240, 5, 66, sym, di)["h"]
    ok = np.isfinite(m1["o"][:, :, :30])
    O = np.where(ok.any(2), np.take_along_axis(m1["o"], ok.argmax(2)[:, :, None], 2)[:, :, 0], np.nan)
    C1 = pd.DataFrame(m1["c"].reshape(-1, 35)).ffill(axis=1).to_numpy().reshape(m1["c"].shape)
    v3 = np.nansum(m1["v"][:, :, :3], 2)
    v3 = np.where(np.isfinite(m1["v"][:, :, :3]).any(2), v3, np.nan)
    return dict(mem=mem, days=days, di=di, sym=sym, si={s: i for i, s in enumerate(sym)}, C=piv("c"), V=piv("v"), m1=m1, O=O, C1=C1, v3=v3,
                pmh=np.where(np.isfinite(pre).any(2), np.nanmax(np.where(np.isfinite(pre), pre, -np.inf), 2), np.nan))


def top3(names, score, ok):
    ix = np.where(ok & np.isfinite(score))[0]
    return ix[np.lexsort((names[ix], -score[ix]))][:3]


def choose(P, t, e, x):
    """결정일 t, 진입일 e의 고르기 12개 → {이름: 종목 번호}. 저녁 고르기는 t 종가까지, 스캔은 e 09:33까지 자료만 쓴다."""
    i, d = P["di"][t], P["di"][e]
    M = np.array([P["si"][s] for s in x["members"] if s in P["si"]])
    nm = np.array(P["sym"])[M]
    C, V = P["C"], P["V"]
    r = lambda n: C[M, i] / C[M, i - n] - 1
    rel = V[M, i] / np.where(np.isfinite(V[M, i - 20:i]).sum(1) == 20, V[M, i - 20:i].mean(1), np.nan)
    al = np.ones(len(M), bool)
    out = {"E1": np.array([P["si"][s] for s in x["ranking"][:3]]), "E2": M[top3(nm, r(5), al)], "E3": M[top3(nm, r(20), al)],
           "E4": M[top3(nm, -r(1), al)], "E5": M[top3(nm, -r(5), al)], "E6": M[top3(nm, rel, r(1) > 0)]}
    o, c = P["O"][M, d], P["C1"][M, d, :3]
    live = np.isfinite(o) & np.isfinite(P["C1"][M, d, 3])
    hi, lo = np.nanmax(P["m1"]["h"][M, d, :3], 1), np.nanmin(P["m1"]["l"][M, d, :3], 1)
    r0 = c[:, 2] / o - 1
    h14 = P["v3"][M, d - 14:d]
    n14 = np.isfinite(h14).sum(1)
    rv = np.where(n14 >= 5, P["v3"][M, d] / np.where(n14 >= 5, np.nansum(h14, 1) / np.maximum(n14, 1), 1), np.nan)
    out.update({"S1": M[top3(nm, r0, live)], "S2": M[top3(nm, c[:, 2] / C[M, i] - 1, live)],
                "S3": M[top3(nm, r0, live & (c[:, 1] > c[:, 0]) & (c[:, 2] > c[:, 1]) & ((c[:, 2] - lo) >= .8 * (hi - lo)))],
                "S4": M[top3(nm, rv, live & (r0 > 0))], "S5": M[top3(nm, r0, live & (c[:, 2] > P["pmh"][M, d]) & (r0 > 0))],
                "S6": M[top3(nm, r0, live & np.isin(nm, x["ranking"]))]})
    return M, out


def main():
    P = load()
    rows, bench, pk = {}, {}, []
    ent = sorted((x["entry"], t, x) for t, x in P["mem"].items() if FIRST <= x["entry"] <= LAST)
    for e, t, x in ent:
        d = P["di"][e]
        assert P["days"][d - 1] == t, (t, e)
        M, ch = choose(P, t, e, x)
        O, nx, ten, buy34 = P["O"][:, d], P["O"][:, d + 1], P["C1"][:, d, 29], P["C1"][:, d, 3]
        nx = np.where(np.isfinite(nx), nx, P["C"][:, d])      # 다음 날 시가가 끝내 없으면 산 날 종가
        row = {}
        for k, ix in ch.items():
            ent_px = O if k[0] == "E" else buy34
            for ex, px in (("1000", ten), ("NEXT", nx)):
                r = px[ix] / ent_px[ix] - 1
                row[f"{k}|{ex}"] = float(np.nansum(r) / 3)
                pk += [{"entry": e, "method": f"{k}|{ex}", "rank": q, "ticker": P["sym"][a], "ret": v} for q, (a, v) in enumerate(zip(ix, r), 1)]
        q = P["si"]["QQQ"]
        row["CASH"], row["QQQ"] = 0.0, float(nx[q] / O[q] - 1)
        rows[e] = row
        z, w = nx[M] / O[M] - 1, ten[M] / O[M] - 1
        bench[e] = {"EW_NEXT": float(np.nanmean(z)), "EW_1000": float(np.nanmean(w)), "QQQ": row["QQQ"], "n": int(np.isfinite(z).sum())}
    pd.DataFrame(rows).T.to_csv(os.path.join(RES, "methods.csv"), float_format="%.8f", index_label="entry")
    pd.DataFrame(bench).T.to_csv(os.path.join(RES, "bench.csv"), float_format="%.8f", index_label="entry")
    pd.DataFrame(pk).to_csv(os.path.join(RES, "picks.csv"), index=False, float_format="%.6f")
    # 앞 연구와 같은지(7월 이후): 가속은 exit, 스캔은 scan0933
    R = pd.DataFrame(rows).T
    a = pd.read_csv(os.path.join(F, "exit", "results", "daily.csv"), index_col=0)
    b = pd.read_csv(os.path.join(F, "scan0933", "results", "daily.csv"), index_col=0)
    ix = [e for e in R.index if e >= "2026-07-01"]
    cmp = {"E1|1000": a["D1_1000"], "E1|NEXT": a["D2_OPEN"], **{f"{s}|{x}": b[f"{s}|TP0|SL0|{y}"] for s in SCAN for x, y in (("1000", "2400"), ("NEXT", "NEXT"))}}
    print("진입일", len(R), R.index[0], R.index[-1], "결측", int(R.isna().sum().sum()))
    print("앞 연구와 다른 날 수(1e-6 초과):", {k: int(((R.loc[ix, k] - v.reindex(ix)).abs() > 1e-6).sum()) for k, v in cmp.items()})
    c = pd.DataFrame(pk).groupby("method").size() / len(R)
    print("하루 평균 종목 수", c.round(2).to_dict())


if __name__ == "__main__":
    main()
