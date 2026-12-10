"""통계 반박 검증 1: 재현 확인, 날짜 묶음 부트스트랩(B2·B17·A13·POSTHOC1), 무작위 대조 공정성·엄격한 대조.
출력: ../verify/stats_part1.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import engine as E
import verify_stats_lib as V

VER = E.ROOT / "verify"
out = {}

# ---------------------------------------------------------------- 0. 내 단일 청산 시뮬레이터가 POSTHOC1 거래를 그대로 내는지
ref = pd.read_csv(VER / "trades_POSTHOC1.csv")
ref_ns = pd.to_datetime(ref.entry_utc, utc=True).dt.as_unit("ns").astype("int64").to_numpy()
t_drop = V.rise_events(1, 5, 0.005, "d")
j_drop_all = V.entries_for(t_drop)                       # 2025-01-02 ~ 끝, 겹침 허용 원사건 진입 봉
tr_all = V.seq_sim(j_drop_all)                            # 전 구간 순차
j_drop_y = V.entries_for(t_drop, lo=V.W["Y"][0], hi=V.W["Y"][1])
tr_y = V.seq_sim(j_drop_y)                                # 2026만 따로 순차(엔진 sim과 같은 방식)
mine_min = tr_y.entry_ns.to_numpy() // E.NS_MIN
ref_min = ref_ns // E.NS_MIN
same = len(mine_min) == len(ref_min) and bool((mine_min == ref_min).all())
out["reproduce_POSTHOC1"] = dict(mine_n=int(len(tr_y)), ref_n=int(len(ref)), entries_identical=same,
                                 max_abs_ret_diff=float(np.abs(tr_y.ret.to_numpy() - ref.ret.to_numpy()).max()) if same else None,
                                 mine_cum=float(np.expm1(np.log1p(tr_y.ret).sum())), ref_cum=float(np.expm1(np.log1p(ref.ret).sum())))
print(out["reproduce_POSTHOC1"], flush=True)

# 엔진 공식 sim으로 2025도 교차 확인(가능하면)
try:
    import finalists as F
    sp = dict(a=0 * E.NA + E.ATOMS.index(("RISE", "d", 5, 0.005)), sb=-1, sc=-1, ctx=0, side="S",
              x=E.EXITS.index((list(E.TP).index(0.025), 0, 0)))
    eng25 = F.sim(sp, lo=V.W["Y25"][0], hi=V.W["Y25"][1])
    mine25 = V.seq_sim(V.entries_for(t_drop, lo=V.W["Y25"][0], hi=V.W["Y25"][1]))
    out["reproduce_POSTHOC1_2025"] = dict(engine_n=int(len(eng25)), mine_n=int(len(mine25)),
                                          engine_cum=float(np.expm1(np.log1p(eng25.ret.astype(float)).sum())),
                                          mine_cum=float(np.expm1(np.log1p(mine25.ret).sum())),
                                          identical_entries=bool(len(eng25) == len(mine25) and (eng25.entry_ns.to_numpy() == mine25.entry_ns.to_numpy()).all()))
    print(out["reproduce_POSTHOC1_2025"], flush=True)
    F._BARS.clear(); del F
except Exception as ex:   # noqa
    out["reproduce_POSTHOC1_2025"] = f"엔진 교차 확인 실패: {ex!r}"

# ---------------------------------------------------------------- 1. 날짜 묶음 부트스트랩
boot = {}
for name, key in (("B2", "Q4"), ("B17", "Q4"), ("A13", "H2"), ("A1", "H2"), ("B1", "Q4")):
    d = pd.read_csv(VER / f"trades_{name}.csv")
    ns = pd.to_datetime(d.entry_utc, utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    lo, hi = V.W[key]
    sel = (ns >= lo) & (ns < hi)
    r = d.ret.to_numpy(float)[sel]
    b = V.day_boot(r, V.kst_day(ns[sel]))
    b["window"] = key
    b["t_floor1pct"] = V.st(r)["t"]
    boot[name] = b
    print(name, b, flush=True)
ph = {}
for key in ("Y", "H1", "H2", "Q3", "Q4"):
    w = V.win(tr_y, key) if key != "Y" else tr_y
    ph[key] = V.day_boot(w.ret.to_numpy(), V.kst_day(w.entry_ns.to_numpy()))
for key in ("Y25", "BEAR25"):
    tr25 = V.seq_sim(V.entries_for(t_drop, lo=V.W[key][0], hi=V.W[key][1]))
    ph[key] = V.day_boot(tr25.ret.to_numpy(), V.kst_day(tr25.entry_ns.to_numpy()))
boot["POSTHOC1"] = ph
for k, v in ph.items():
    print("POSTHOC1", k, v, flush=True)
out["bootstrap"] = boot

# 세션별(미국 동부 시각) POSTHOC1 성적 — 얇은 시간대에 몰리는지
m = E.load_1m("SOXS")
def sess(ns):
    loc = pd.to_datetime(ns, utc=True).tz_convert(E.ET)
    mod = (loc.hour * 60 + loc.minute).to_numpy()
    return np.select([(mod >= 570) & (mod < 960), (mod >= 240) & (mod < 570), (mod >= 960) & (mod < 1200)],
                     ["regular", "pre", "after"], "overnight")
ses = {}
for key, tr in (("Y", tr_y), ("Y25", V.seq_sim(V.entries_for(t_drop, lo=V.W["Y25"][0], hi=V.W["Y25"][1])))):
    s = sess(tr.entry_ns.to_numpy())
    ses[key] = {k: dict(n=int((s == k).sum()), mean=float(tr.ret[s == k].mean()) if (s == k).any() else None,
                        tp_share=float((tr.kind[s == k] == 1).mean()) if (s == k).any() else None,
                        cum=float(np.expm1(np.log1p(tr.ret[s == k]).sum())))
                for k in ("overnight", "pre", "regular", "after")}
out["POSTHOC1_by_session"] = ses
print(ses, flush=True)

# ---------------------------------------------------------------- 2. 무작위 대조 공정성과 엄격한 대조
elig = np.flatnonzero(m["window"] & m["enter"] & (m["ns"] >= V.ALL[0]) & (m["ns"] < E.END_NS))
t_up = V.rise_events(1, 5, 0.005, "u")
t_any = V.rise_events(1, 5, 0.005, "a")
pools_all = {"any_minute(원본 rand_null 재현)": elig,
             "after_any_0.5%_5bar_move(양방향)": V.entries_for(t_any),
             "after_rise_only(+0.5% 5봉)": V.entries_for(t_up)}
null = {}
for key in ("Y", "H1", "H2", "Q4", "Y25"):
    lo, hi = V.W[key]
    sj = V.entries_for(t_drop, lo=lo, hi=hi)
    strat = V.seq_sim(sj)
    sr = strat.ret.to_numpy(float)
    res = dict(strategy=dict(raw_events=int(len(sj)), **V.st(sr)))
    for pname, pj in pools_all.items():
        pj = pj[(m["ns"][pj] >= lo) & (m["ns"][pj] < hi)]
        cums, means, ns_, fb = V.cell_null(sj, pj, draws=200, seed_key=f"{pname}|{key}")
        res[pname] = dict(pool_size=int(len(np.unique(pj))), fallback_picks=int(fb),
                          null_cum_median=float(np.median(cums)), null_cum_p90=float(np.percentile(cums, 90)),
                          null_mean_median=float(np.nanmedian(means)), null_mean_p90=float(np.nanpercentile(means, 90)),
                          null_trades_median=float(np.median(ns_)),
                          pct_cum=V.pct(float(np.expm1(np.log1p(sr).sum())), cums), pct_mean=V.pct(float(sr.mean()), means))
    # 방향 대조: 같은 청산으로 상승 사건(+0.5%) 뒤 SOXS 매수, 양방향 사건 뒤
    for nm, t_ in (("rise_events_direct", t_up), ("either_events_direct", t_any)):
        r2 = V.seq_sim(V.entries_for(t_, lo=lo, hi=hi)).ret.to_numpy(float)
        res[nm] = V.st(r2)
    null[key] = res
    print(key, json.dumps(res, ensure_ascii=False, default=float), flush=True)
out["null"] = null

json.dump(out, open(VER / "stats_part1.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("저장", VER / "stats_part1.json")
