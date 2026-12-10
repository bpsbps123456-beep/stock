"""통계 반박 검증 2: POSTHOC1(1m.RISE.d5.0.5% → SOXS 매수, 목표 2.5%, 60분) 이웃 지형.
변형 수: 신호 격자 36(분봉 1·2·3 × N 3·5·10 × 하락 0.3·0.5·0.75·1%) × 지연 0·1 = 72,
청산 격자 20(목표 1.5·2·2.5·3·4% × 기한 30·60·120분·한국 24시) × 지연 0·1 = 40(신호 격자와 2개 겹침 → 고유 110),
같은 청산의 아무 분 진입 비교 20. 합계 130 (<= 200).
전 구간(2025-01-02~2026-12-09)을 한 번 순차로 돌리고 진입 시각으로 창을 자른다(창 경계 한두 거래만 엔진과 다를 수 있음).
출력: ../verify/stats_part2.json, ../verify/stats_neighborhood.csv
"""
import json

import numpy as np
import pandas as pd

import engine as E
import verify_stats_lib as V

VER = E.ROOT / "verify"
m = E.load_1m("SOXS")
KEYS = ("Y", "H1", "H2", "Q4", "Y25", "BEAR25")
rows = []
_ev = {}


def ev(tf, N, r):
    k = (tf, N, r)
    if k not in _ev:
        _ev[k] = V.rise_events(tf, N, r, "d")
    return _ev[k]


def run(label, j, tp, dl, **meta):
    tr = V.seq_sim(j, "SOXS", tp, 0.0, dl)
    row = dict(group=label, tp=tp, deadline=str(dl), **meta)
    for k in KEYS:
        w = V.win(tr, k)
        s = V.st(w.ret.to_numpy(float))
        row[f"{k}_n"], row[f"{k}_mean"], row[f"{k}_t"], row[f"{k}_cum"] = s["n"], s["mean"], s["t"], s["cum"]
    rows.append(row)
    return row


# 같은 청산 아무 분 진입(빈손이면 바로 진입)
elig = np.flatnonzero(m["window"] & m["enter"] & (m["ns"] >= V.ALL[0]) & (m["ns"] < E.END_NS)).astype(np.int64)
TPS = (0.015, 0.02, 0.025, 0.03, 0.04)
DLS = (30, 60, 120, "KEND")
for tp in TPS:
    for dl in DLS:
        run("any_minute", elig, tp, dl, tf=None, N=None, r=None, delay=None)
        print("any", tp, dl, flush=True)

seen = set()
for delay in (0, 1):
    for tf in (1, 2, 3):
        for N in (3, 5, 10):
            for r in (0.003, 0.005, 0.0075, 0.01):
                key = (tf, N, r, 0.025, 60, delay)
                seen.add(key)
                run("signal_grid", V.entries_for(ev(tf, N, r), delay=delay), 0.025, 60, tf=tf, N=N, r=r, delay=delay)
        print("signal", delay, tf, flush=True)
    for tp in TPS:
        for dl in DLS:
            key = (1, 5, 0.005, tp, dl, delay)
            if key in seen:
                continue
            seen.add(key)
            run("exit_grid", V.entries_for(ev(1, 5, 0.005), delay=delay), tp, dl, tf=1, N=5, r=0.005, delay=delay)
    print("exit", delay, flush=True)

df = pd.DataFrame(rows)
# 같은 청산 아무 분 진입 대비 초과(거래당 평균 차)
base = df[df.group == "any_minute"].set_index(["tp", "deadline"])
for k in KEYS:
    df[f"{k}_excess_mean"] = [r[f"{k}_mean"] - base.loc[(r.tp, r.deadline), f"{k}_mean"] if r.group != "any_minute" else np.nan
                              for _, r in df.iterrows()]
df.to_csv(VER / "stats_neighborhood.csv", index=False, encoding="utf-8-sig")
var = df[df.group != "any_minute"]
summ = dict(variants_signal_and_exit=int(len(var)), any_minute_comparators=int((df.group == "any_minute").sum()),
            total_evaluated=int(len(df)))
for d in (0, 1):
    vv = var[var.delay == d]
    summ[f"delay{d}"] = {k: dict(share_mean_pos=float((vv[f"{k}_mean"] > 0).mean()),
                                 share_excess_pos=float((vv[f"{k}_excess_mean"] > 0).mean()),
                                 median_mean=float(vv[f"{k}_mean"].median()), median_excess=float(vv[f"{k}_excess_mean"].median()),
                                 share_t_ge2=float((vv[f"{k}_t"] >= 2).mean()))
                         for k in KEYS}
sg = var[var.group == "signal_grid"]
for d in (0, 1):
    s = sg[sg.delay == d]
    for k in ("H1", "H2", "Q4", "Y25"):
        summ[f"signal_grid_delay{d}_{k}_mean_by_r"] = s.groupby("r")[f"{k}_mean"].median().to_dict()
        summ[f"signal_grid_delay{d}_{k}_mean_by_N"] = s.groupby("N")[f"{k}_mean"].median().to_dict()
        summ[f"signal_grid_delay{d}_{k}_mean_by_tf"] = s.groupby("tf")[f"{k}_mean"].median().to_dict()
        summ[f"signal_grid_delay{d}_{k}_excess_by_r"] = s.groupby("r")[f"{k}_excess_mean"].median().to_dict()
        summ[f"signal_grid_delay{d}_{k}_excess_by_tf"] = s.groupby("tf")[f"{k}_excess_mean"].median().to_dict()
# POSTHOC1 자리 순위
for d in (0, 1):
    s = sg[sg.delay == d].copy()
    s["rankY"] = s["Y_t"].rank(ascending=False)
    me = s[(s.tf == 1) & (s.N == 5) & (s.r == 0.005)].iloc[0]
    summ[f"posthoc_rank_in_signal_grid_delay{d}_by_Y_t"] = f"{int(me.rankY)} / {len(s)}"
    summ[f"posthoc_delay{d}"] = {k: dict(n=int(me[f"{k}_n"]), mean=float(me[f"{k}_mean"]), t=float(me[f"{k}_t"]),
                                         cum=float(me[f"{k}_cum"]), excess=float(me[f"{k}_excess_mean"])) for k in KEYS}
json.dump(summ, open(VER / "stats_part2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
