"""변동성 줄이기 — 레버 하나씩 떼어 보기 + 보유 중 최대 역행(MAE)·청산까지 걸린 시간 (설명용, BRIEF_vol.md 뒤).

기준선 신호(정규장 저점·첫 120분·+4%·다음 날 종가)에서 목표·지켜보는 시간·필터·프리장 저점을 하나씩 바꾼다.
고른 설정(vol.json best·forward pick)은 거래 목록과 MAE를 낸다. MAE = 진입부터 청산 전까지 모든 1분봉(연장·야간 포함) 저가 최저 / 진입가 − 1.
py data/derived/analysis/soxs_early_low_hold_20261211/code/vol_ablation.py   → results/vol_ablation.json·vol_pick_trades.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hold as Hd  # noqa: E402
import vol as V  # noqa: E402

G = pd.read_csv(Hd.RESULTS / "vol_grid.csv.gz")


def row(name):
    r = G[G.name == name]
    return None if r.empty else r.iloc[0][["name", "n", "cum", "mdd", "win", "mean", "A_cum", "Q4_cum"]].to_dict()


def nm(P="reg", W=120, X=0.04, E="C1", T=None, S=None, M="reg", F="none"):
    t = "-" if T is None else Hd.xs(T)
    s = "-" if S is None else Hd.xs(S)
    if T is None and S is None:
        M = "reg"
    return f"{P}_W{W}_X{Hd.xs(X)}|{E}_T{t}_S{s}_{M}|{F}"


def trades(D, B, SE, PL, P, W, X, E, T, S, M, F):
    ev = V.detect(D, X, W, P, PL)
    out = []
    last = -1
    for k, j, p0, low in ev:
        f = V.day_features(D, SE, k, low, p0)
        if not f[F]:
            continue
        path = V.path(D, B, SE, k, j)
        res = V.exits(path, p0)
        key = (E, T, S, M if E == "C1" and not (T is None and S is None) else "reg")
        r, t_exit, tie = res[key]
        entry_t = int(D["open_ns"][k]) + j * V.MIN
        if entry_t <= last:
            continue
        last = t_exit
        m = (path["t"] >= entry_t) & (path["t"] < t_exit)
        mae = float(path["l"][m].min() / p0 - 1) if m.any() else 0.0
        out.append(dict(date=str(D["dates"][k].date()), entry_et=pd.Timestamp(entry_t, tz="UTC").tz_convert(Hd.ET).strftime("%H:%M"),
                        p0=p0, R=r, exit_et=pd.Timestamp(t_exit, tz="UTC").tz_convert(Hd.ET).strftime("%m-%d %H:%M"),
                        hours=(t_exit - entry_t) / 3.6e12, mae=mae, tie=tie))
    return pd.DataFrame(out)


def main():
    Hd.check_manifest()
    D = Hd.load()
    B, SE = V.bars(), V.sessions()
    V.session_prices(SE, B)
    PL = V.premarket_low(D, B)
    abl = {"기준선": row(nm())}
    for T in (0.02, 0.03, 0.05, 0.07, 0.10):
        abl[f"목표 +{Hd.xs(T)}%"] = row(nm(T=T))
    for S in (0.05, 0.10):
        abl[f"손절 −{Hd.xs(S)}%"] = row(nm(S=S))
    for T in (0.02, 0.03, 0.05):
        for M in ("ext", "night"):
            abl[f"목표 +{Hd.xs(T)}% · {M}"] = row(nm(T=T, M=M))
    for F in V.FILTERS[1:]:
        abl[f"필터 {F}"] = row(nm(F=F))
    abl["프리장 저점"] = row(nm(P="pre"))
    abl["그날 종가 청산"] = row(nm(E="C0"))
    j = json.load(open(Hd.RESULTS / "vol.json", encoding="utf-8"))
    picks = {"best": j["best"]["name"], "forward": j["forward"]["pick"], "base": nm(),
             "base_T2": nm(T=0.02), "base_T3": nm(T=0.03)}
    mae = {}
    allt = []
    for tag, name in picks.items():
        P, rest = name.split("_W", 1)
        W = int(rest.split("_X")[0]); X = float(rest.split("_X")[1].split("|")[0]) / 100
        ex = name.split("|")[1]; F = name.split("|")[2]
        E, Tt, Ss, M = ex.split("_")
        T = None if Tt == "T-" else float(Tt[1:]) / 100
        S = None if Ss == "S-" else float(Ss[1:]) / 100
        df = trades(D, B, SE, PL, P, W, X, E, T, S, M, F)
        df.insert(0, "config", tag)
        allt.append(df)
        mae[tag] = dict(name=name, n=int(len(df)), cum=float(np.prod(1 + df.R) - 1), win=float((df.R > 0).mean()),
                        mae_median=float(df.mae.median()), mae_p10=float(df.mae.quantile(0.1)), mae_worst=float(df.mae.min()),
                        hours_median=float(df.hours.median()), same_day_exit=float((df.hours < 7).mean()),
                        worst=float(df.R.min()), ties=int(df.tie.sum()))
    pd.concat(allt).to_csv(Hd.RESULTS / "vol_pick_trades.csv", index=False, float_format="%.6g")
    json.dump(dict(ablation=abl, picks=mae), open(Hd.RESULTS / "vol_ablation.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    for k, v in abl.items():
        if v:
            print(f"{k:>22}: n {v['n']:>3} 누적 {v['cum']*100:+7.1f}% 낙폭 {v['mdd']*100:6.1f}% 이김 {v['win']*100:4.0f}% "
                  f"7~9월 {v['A_cum']*100:+6.1f}% 10~12월 {v['Q4_cum']*100:+6.1f}%")
    for k, v in mae.items():
        print(k, json.dumps(v, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
