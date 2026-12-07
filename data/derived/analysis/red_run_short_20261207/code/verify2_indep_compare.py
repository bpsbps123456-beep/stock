"""반박 검증(관점: 독립 재현·미래정보) 2단계 — 독립 거래표(verify2_indep.py)와 RG.seq 거래표를 거래 단위로 맞추고,
R1 사건 60개에서 신호 시각 이후 자료를 지운 세계로 신호·전제를 다시 계산한다. 덧붙여 체결 현실성 분해.
결과: ../regime/verify2_indep.json, ../regime/verify2_indep_compare.csv
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd

import verify2_indep as V

OUT = V.ROOT / "regime"


def compare(name):
    mine = pd.read_csv(OUT / f"verify2_indep_{name}_seq.csv")
    eng = pd.read_csv(OUT / f"verify2_indep_{name}_engine_seq.csv")
    m = mine.merge(eng[["t_sig", "t_entry", "epx", "ret"]], on="t_sig", how="outer", suffixes=("_mine", "_eng"),
                   indicator=True)
    both = m[m._merge == "both"]
    d = {"n_mine": len(mine), "n_engine": len(eng), "only_mine": int((m._merge == "left_only").sum()),
         "only_engine": int((m._merge == "right_only").sum()),
         "t_entry_mismatch": int((both.t_entry_mine != both.t_entry_eng).sum()),
         "max_abs_epx_diff": float((both.epx_mine - both.epx_eng).abs().max()),
         "max_abs_ret_diff": float((both.ret_mine - both.ret_eng).abs().max())}
    m.assign(cand=name).to_csv(OUT / f"verify2_indep_compare_{name}.csv", index=False)
    return d, mine


def causality(n_cut=60):
    """R1 순차 거래 중 2026 사건을 고르게 60개 골라, 각 t_sig 이후 5분봉·미확정 일봉을 지우고 신호·전제를 다시 계산."""
    c = V.CANDS["R1"]
    seq = pd.read_csv(OUT / "verify2_indep_R1_seq.csv")
    allv = pd.read_csv(OUT / "verify2_indep_R1_all.csv")
    d26 = np.array([V.TDAYS[s] >= pd.Timestamp("2026-01-02").date() for s in allv.sess_entry])
    pool = allv[d26].reset_index(drop=True)
    picks = pool.iloc[np.linspace(0, len(pool) - 1, n_cut).astype(int)]
    rows = []
    for ts in picks.t_sig.to_numpy():
        ts = int(ts)
        src = V.five(c["src"], trunc=ts)
        sig = V.signals(src, c["k"])
        last_sig = int(sig.t_sig.iloc[-1]) if len(sig) else -1
        reg_cut = bool(V.regime_on(np.array([ts]), c["kind"], c["n"], trunc=ts)[0])
        reg_full = bool(V.regime_on(np.array([ts]), c["kind"], c["n"])[0])
        # 신호 직전 3일 신호 목록도 같은지(봉 경계·런 길이가 미래에 기대지 않는지)
        full_sig = V.signals(V.five(c["src"]), c["k"]) if not rows else _FULL["sig"]
        _FULL["sig"] = full_sig
        near_full = full_sig[(full_sig.t_sig <= ts) & (full_sig.t_sig > ts - 3 * V.DAY)].t_sig.tolist()
        near_cut = sig[(sig.t_sig <= ts) & (sig.t_sig > ts - 3 * V.DAY)].t_sig.tolist()
        rows.append(dict(t_sig=pd.Timestamp(ts, tz="UTC").tz_convert(V.ET).isoformat(), signal_present=last_sig == ts,
                         regime_cut=reg_cut, regime_full=reg_full, near3d_same=near_full == near_cut,
                         in_seq=bool(ts in set(seq.t_sig.astype(int)))))
    return pd.DataFrame(rows)


_FULL = {}


def yf_vs_sip():
    """yfinance SOXX 일봉 종가 vs SIP 정규장(16:00 봉 시가 또는 마지막 정규 봉 종가) — 날짜 밀림·누락 점검."""
    f = V.five("SOXX")
    known, v, _, dates = V.soxx_daily("ema", 20)
    out = []
    t = f.t.to_numpy()
    for d, px, kn in zip(dates, v, known):
        if d < pd.Timestamp("2025-09-01").date():
            continue
        j = np.searchsorted(t, kn, side="left")
        sip = f.o.iat[j] if j < len(t) and t[j] == kn else (f.c.iat[j - 1] if j > 0 else np.nan)
        out.append((str(d), px, sip))
    df = pd.DataFrame(out, columns=["date", "yf", "sip"])
    df["rel"] = df.yf / df.sip - 1
    sess = [str(x) for x in V.TDAYS if pd.Timestamp("2025-09-01").date() <= x <= pd.Timestamp("2026-12-04").date()]
    return {"n_days": len(df), "missing_yf_days": sorted(set(sess) - set(df.date)),
            "max_abs_rel": float(df.rel.abs().max()), "n_abs_rel_gt_0.5pct": int((df.rel.abs() > 0.005).sum()),
            "worst": df.loc[df.rel.abs().nlargest(3).index].to_dict("records")}


def fill_breakdown():
    """R1 2026 순차 거래의 청산 방식·시간대별 분해와 집중도, 야간(BOATS) 목표 체결을 못 받았다고 볼 때."""
    seq = pd.read_csv(OUT / "verify2_indep_R1_seq.csv")
    ex = V.five("SOXS")
    d = np.array([V.TDAYS[s] for s in seq.sess_entry])
    s26 = seq[d >= pd.Timestamp("2026-01-02").date()].copy()
    tx = s26.t_exit.to_numpy() - 5 * V.MIN
    idx = np.searchsorted(ex.t.to_numpy(), tx)
    s26["exit_ph"] = np.where(s26.how == "CAP", "regular_close", ex.ph.to_numpy()[np.clip(idx, 0, len(ex) - 1)].astype(str))
    g = s26.groupby(["how", "exit_ph"]).ret.agg(["count", "mean", lambda x: float(np.prod(1 + x) - 1)])
    g.columns = ["n", "mean", "compound"]
    r = s26.ret.to_numpy()
    top = np.sort(r)[::-1]
    comp = lambda x: float(np.prod(1 + x) - 1)  # noqa: E731
    return {"by_exit": {f"{a}|{b}": v for (a, b), v in g.round(4).to_dict("index").items()},
            "compound_all": comp(r), "drop_top5": comp(top[5:]), "drop_top10": comp(top[10:]),
            "win_rate": float((r > 0).mean()), "mean": float(r.mean()),
            "n_TP": int((s26.how == "TP").sum()), "n_SL": int((s26.how == "SL").sum()), "n_CAP": int((s26.how == "CAP").sum())}


def r0_close_signal():
    """R0(free): 16:00 ET 신호는 그날 공식 종가를 같은 순간에 쓴다 — 몇 건이며 전날 종가로 판정하면?"""
    seq = pd.read_csv(OUT / "verify2_indep_R0_seq.csv")
    tc = seq.t_sig.isin(V.CLOSES)
    return {"n_seq": len(seq), "n_signal_at_close": int(tc.sum())}


if __name__ == "__main__":
    res = {}
    for nm in ("R1", "R0"):
        res[f"compare_{nm}"], _ = compare(nm)
        print(nm, res[f"compare_{nm}"], flush=True)
    cz = causality()
    cz.to_csv(OUT / "verify2_indep_causality.csv", index=False)
    res["causality_R1_60"] = {"n": len(cz), "signal_present": int(cz.signal_present.sum()),
                              "regime_cut_eq_full": int((cz.regime_cut == cz.regime_full).sum()),
                              "regime_on": int(cz.regime_cut.sum()), "near3d_same": int(cz.near3d_same.sum())}
    print(res["causality_R1_60"], flush=True)
    res["yf_vs_sip"] = yf_vs_sip()
    print(res["yf_vs_sip"], flush=True)
    res["R1_fill_breakdown"] = fill_breakdown()
    print(json.dumps(res["R1_fill_breakdown"], indent=1, default=str), flush=True)
    res["R0_close_signal"] = r0_close_signal()
    print(res["R0_close_signal"])
    json.dump(res, open(OUT / "verify2_indep.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
