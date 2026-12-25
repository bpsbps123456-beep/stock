"""robust 검증 공용: 상위 10종목의 5분 간격 가격 경로를 직접 만든다. 원 코드의 combo.py는 누적·온도계 함수만 빌려 쓴다."""
import os, sys, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE); B = os.path.dirname(CODE); F = os.path.dirname(B)
sys.path.insert(0, CODE)
import combo as c
OUT = os.path.join(B, "results", "verify")
TMP = os.path.join(tempfile.gettempdir(), "combo_robust_all.npz")
TH = c.TH
cum = c.cum
W = {"H2": ("2026-07-01", "2026-12-23"), "N2w": ("2026-11-02", "2026-12-23"), "11월": ("2026-11-01", "2026-11-30"), "12월": ("2026-12-01", "2026-12-23"), "7~10월": ("2026-07-01", "2026-10-31")}
TIMES = [f"{m//60:02d}:{m%60:02d}" for m in range(575, 961, 5)]          # 09:35 ... 16:00 (그 시각까지의 마지막 체결)

def load(N=10):
    p = pd.read_parquet(os.path.join(F, "cache/combo/panel.parquet"))
    p["x"] = np.expm1(p.ret1)
    days_all = np.array(sorted(p.e.unique()))
    ew = p.groupby("e").r_next.mean().reindex(days_all).to_numpy()
    sg = {h: p[p.x >= h].groupby("e").r_next.mean().reindex(days_all).to_numpy() - ew for h in (.03, .05, .07, .10)}
    d1 = pd.read_parquet(os.path.join(F, "cache/adapt/bars1d.parquet")); d1["d"] = d1.t.dt.strftime("%Y-%m-%d")
    d1 = d1.sort_values(["symbol", "d"]); d1["pc"] = d1.groupby("symbol").c.shift(1); d1["on"] = d1.o / d1.pc - 1; d1["rc"] = d1.c / d1.pc - 1; d1["intra"] = d1.c / d1.o - 1
    q = p[(p["rank"] <= N)].merge(d1[["symbol", "d", "on", "rc", "intra"]].rename(columns={"symbol": "ticker", "d": "t"}), on=["ticker", "t"], how="left")
    q = q.merge(d1[["symbol", "d", "o", "c"]].rename(columns={"symbol": "ticker", "d": "e", "o": "do", "c": "dc"}), on=["ticker", "e"], how="left")
    q = q[q.e >= "2026-07-01"].copy()
    days = np.array(sorted(q.e.unique()))
    m1 = pd.read_parquet(os.path.join(F, "cache/exit/bars1m_open.parquet")); m1["d"] = m1.t.dt.strftime("%Y-%m-%d"); m1["hm"] = m1.t.dt.hour * 60 + m1.t.dt.minute
    need = q[["ticker", "e"]].rename(columns={"ticker": "symbol", "e": "d"})
    k1 = m1.merge(need, on=["symbol", "d"])
    pv = k1.pivot_table(index=["symbol", "d"], columns="hm", values="c").reindex(columns=range(570, 606)).ffill(axis=1)
    op = k1[k1.hm < 600].sort_values("hm").groupby(["symbol", "d"]).o.first()
    m5 = pd.read_parquet(os.path.join(F, "cache/exit/bars5m_ext.parquet")); m5["d"] = m5.t.dt.strftime("%Y-%m-%d"); m5["hm"] = m5.t.dt.hour * 60 + m5.t.dt.minute
    k5 = m5[(m5.hm >= 570) & (m5.hm < 960)].merge(need, on=["symbol", "d"])
    early = k5.d.isin(["2026-11-27", "2026-12-24"]) & (k5.hm >= 780); k5 = k5[~early]
    p5 = k5.pivot_table(index=["symbol", "d"], columns="hm", values="c").reindex(columns=range(570, 960, 5)).ffill(axis=1)
    ix = pd.MultiIndex.from_frame(q[["ticker", "e"]])
    O = op.reindex(ix).to_numpy()
    q["O"] = O
    R5 = p5.reindex(ix).to_numpy() / O[:, None] - 1
    C1 = pv.reindex(ix).to_numpy() / O[:, None] - 1
    q["r_dclose"] = q.dc / q.do - 1
    g = q.set_index(["e", "rank"]); full = pd.MultiIndex.from_product([days, range(1, N + 1)])
    pos = pd.Series(np.arange(len(q)), index=pd.MultiIndex.from_frame(q[["e", "rank"]])).reindex(full)
    assert pos.notna().all(), pos[pos.isna()]
    pos = pos.to_numpy(int); sh = (len(days), N)
    A = {k: q[k].to_numpy(dtype=object if k == "ticker" else float)[pos].reshape(sh) for k in ("x", "ret2", "sd20", "ret1", "on", "intra", "gap_open", "r_next", "r_1000", "r_dclose", "ticker", "clv", "relvol", "rc", "s2")}
    A["R5"] = R5[pos].reshape(*sh, -1); A["C1"] = C1[pos].reshape(*sh, -1)
    i0 = np.where(days_all == days[0])[0][0]
    met = {(h, w): c.meter(s, w)[i0:] for h, s in sg.items() for w in (5, 10, 15, 20, 30, 40, 60)}
    A["on3"] = np.mean([met[.05, w] < 0 for w in c.WS], 0)
    S = {k: (days >= a) & (days <= b) for k, (a, b) in W.items()}
    return days, A, S, met
