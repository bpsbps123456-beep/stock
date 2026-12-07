"""대전제 후보 관문(2026-12-07, regime/protocol.md §4.2) — 사용자 초점 표에서 2026·9/1~12/4 모두 플러스(n≥15)인 변형 상위 12개
(+ 사용자 본안 근처 SMA30·SMA50 k=4 그날/다음 날 종가)를 8관문에 넣는다.
③ 대조 = 같은 전제가 켜진 시각의 '아무 봉' 진입(같은 base·청산)을 같은 달 분포로 거래 수만큼 뽑은 순차 성과 2,000회.
결과: ../regime/gates.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd

import atoms_regime as AR
import engine as E
import gates as G
import scan as S

OUT = E.ROOT / "regime"
RNG = np.random.default_rng(20261207)


def seq(base, k, filt, exit_name, cost_mult=1.0):
    ev, R, XT = S.load(base)
    s = E.EXIT_NAMES.index(exit_name)
    m = (ev.k.to_numpy() == k) if k is not None else np.ones(len(ev), bool)
    if filt != "ALL":
        m &= AR.regime_masks(ev.t_sig.to_numpy())[filt]
    sub = ev[m].reset_index(drop=True)
    r = R[m, s].copy()
    if cost_mult != 1.0:
        hs_in = E.exec_arrays(E.PAIRS[base[0]][1])["hs"][sub.ej.to_numpy()]
        r = (1 + r) * (1 - (cost_mult - 1) * hs_in) ** 2 - 1      # 청산 쪽도 같은 크기로 근사
    rep, take = E.strategy_report(sub, r, XT[m, s])
    return rep, sub[take].assign(ret=r[take])


def random_null(base, filt, exit_name, trades, n_draw=2000):
    """같은 전제 안 아무 봉 사건을 거래와 같은 달 분포·개수로 뽑아 순차 2026 복리."""
    p, s, mo, r, e, x = base
    evA, RA, XTA = S.load((p, s, mo, r, "all", x))
    si = E.EXIT_NAMES.index(exit_name)
    mA = AR.regime_masks(evA.t_sig.to_numpy())[filt] if filt != "ALL" else np.ones(len(evA), bool)
    mA &= E.window_mask(evA.sd_entry.to_numpy(), "y2026") & ~np.isnan(RA[:, si])
    pool = pd.DataFrame({"i": np.flatnonzero(mA), "m": E.month_of(evA.sd_entry.to_numpy()[mA])})
    need = pd.Series(E.month_of(trades.sd_entry.to_numpy())).value_counts()
    groups = {mm: g.i.to_numpy() for mm, g in pool.groupby("m")}
    out = []
    for _ in range(n_draw):
        idx = np.concatenate([RNG.choice(groups[mm], size=min(c, len(groups.get(mm, []))), replace=False)
                              for mm, c in need.items() if mm in groups and len(groups[mm])])
        idx.sort()
        rr = RA[idx, si]
        take = E.sequential(evA.t_entry.to_numpy()[idx], XTA[idx, si], rr)
        out.append(np.prod(1 + rr[take]) - 1)
    return np.array(out)


def neighbors(filt):
    _, kn, trig = filt.split(".")
    kind, n = kn[:3], int(kn[3:])
    i = AR.NS.index(n)
    return [f"reg.{kind}{AR.NS[j]}.{trig}" for j in (i - 1, i + 1) if 0 <= j < len(AR.NS)]


def gate(c):
    base = (c["pair"], 40, "24h", "co", c["entry"], c["exec"])
    rep, tr = seq(base, c["k"], c["filt"], c["exit"])
    d, g = {"y2026": rep["y2026"], "q4": rep["q4"], "h1": rep["h1"], "h2": rep["h2"], "monthly": rep["monthly"]}, {}
    g["y2026>0&q4>0"] = bool(rep["y2026"]["compound"] > 0 and rep["q4"]["n"] > 0 and rep["q4"]["compound"] > 0)
    hold = pd.read_csv(OUT / "hold_baseline.csv").set_index("regime")
    hk = c["filt"].replace("reg.", "").replace(".live", ".close")
    d["hold_y2026"] = hold.loc[hk, "y2026"] / 100 if hk in hold.index else np.nan
    g["beats_hold"] = bool(rep["y2026"]["compound"] > d["hold_y2026"])
    null = random_null(base, c["filt"], c["exit"], tr)
    d["null_median"], d["null_p"] = float(np.median(null)), float((null >= rep["y2026"]["compound"]).mean())
    g["beats_random_p<=0.10"] = d["null_p"] <= 0.10
    nb = [seq(base, c["k"], f, c["exit"])[0]["y2026"]["compound"] for f in neighbors(c["filt"])]
    d["neighbors"] = nb
    g["neighbors_half_positive"] = bool(np.mean([v > 0 for v in nb]) >= 0.5)
    offs = {}
    for off in (10, 20, 30):
        G.set_offset(off)
        offs[off] = seq(base, c["k"], c["filt"], c["exit"])[0]["y2026"]["compound"]
    G.set_offset(0)
    d["offsets"] = offs
    g["offsets_all_positive"] = bool(all(v > 0 for v in offs.values()))
    d["cost2x"] = seq(base, c["k"], c["filt"], c["exit"], cost_mult=2.0)[0]["y2026"]["compound"]
    g["cost2x_positive"] = bool(d["cost2x"] > 0)
    kb = (c["pair"], 40, "24h", "co", c["entry"], "kst")
    d["kst"] = seq(kb, c["k"], c["filt"], c["exit"])[0]["y2026"]["compound"]
    g["kst_positive"] = bool(d["kst"] > 0)
    mon = rep["monthly"]
    g["months_60pct"] = bool(len(mon) > 0 and np.mean([v > 0 for v in mon.values()]) >= 0.6)
    return all(g.values()), g, d


def main():
    u = pd.read_csv(OUT / "user_table.csv")
    v = u[(u.filt != "ALL") & (u.y2026_cum > 0) & (u.q4_cum > 0) & (u.y2026_n >= 15)].sort_values("y2026_cum", ascending=False)
    picks = v.drop_duplicates(["pair", "entry", "k", "filt"]).head(12)
    cands = [dict(pair=r.pair, entry=r.entry, exec=r.exec, k=int(r.k), filt=r.filt, exit=r.exit, why="초점 표 상위") for r in picks.itertuples()]
    for n in (30, 50):
        for ex in ("C0", "C1"):
            cands.append(dict(pair="SOXL>SOXS", entry="close", exec="free", k=4, filt=f"reg.sma{n}.close", exit=ex, why="사용자 본안 근처"))
    res = []
    for c in cands:
        ok, g, d = gate(c)
        res.append({**c, "pass": ok, "gates": g, "detail": d})
        print(ok, c["pair"], c["entry"], c["exec"], c["k"], c["filt"], c["exit"], round(d["y2026"]["compound"] * 100, 1),
              [k for k, vv in g.items() if not vv], flush=True)
    json.dump(res, open(OUT / "gates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


if __name__ == "__main__":
    main()
