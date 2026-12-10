"""통계 반박 검증 3: 표본(sample)·지형(land) 대비 POSTHOC1 t값의 이례성, 사용자 본안 360줄의 무작위 대조 백분위 집계.
출력: ../verify/stats_part3.json
"""
import json

import numpy as np
import pandas as pd

import engine as E
import grid as G

VER = E.ROOT / "verify"
RES = E.RESULTS
out = {}
z = np.load(RES / "grid_merged.npz")
WK = ("Y", "H1", "H2", "Q3", "Q4")
col = {f"{w}_{s}": 1 + 4 * i + k for i, w in enumerate(WK) for k, s in enumerate(("n", "mean", "t", "cum"))}

ph = pd.read_csv(VER / "trades_POSTHOC1.csv")
r = ph.ret.to_numpy(float)
s = E.stats(r)
ph_id = int(z["top_cumY_i"][0])
out["POSTHOC1"] = dict(id=ph_id, spec=str(G.spec_of(ph_id)["trig"]) + " → " + G.spec_of(ph_id)["side"] + " " + G.spec_of(ph_id)["exit"],
                       n=int(s["n"]), mean=float(s["mean"]), sd=float(r.std(ddof=1)), t=float(s["t"]), cum=float(s["cum"]),
                       selected_by="top_cumY 1위(2026 전체 누적, n>=30) = 2026 전체를 보고 고른 사후 선택")
tY = float(s["t"])

for nm in ("sample", "land"):
    a = z[nm]
    d = {}
    d["rows"] = int(len(a))
    if nm == "sample":
        x = (a[:, 0].astype(np.int64) % E.NX)
        sd = (a[:, 0].astype(np.int64) // E.NX) % 2
        d["exit_share_min_max"] = [float(np.bincount(x, minlength=E.NX).min() / len(a)), float(np.bincount(x, minlength=E.NX).max() / len(a))]
        d["side_S_share"] = float((sd == 0).mean())
        d["approx_sampling_rate"] = float(len(a) / int(z["tot"][0]))
    for thr in (30, 100, 1000):
        ok = a[:, col["Y_n"]] >= thr
        t = a[ok, col["Y_t"]]
        cum = a[ok, col["Y_cum"]]
        e = dict(configs=int(ok.sum()))
        if ok.sum():
            e.update(t_mean=float(t.mean()), t_sd=float(t.std()), t_p50=float(np.median(t)), t_p99=float(np.percentile(t, 99)),
                     t_p999=float(np.percentile(t, 99.9)), t_max=float(t.max()),
                     share_t_ge_posthoc=float((t >= tY).mean()), count_t_ge_posthoc=int((t >= tY).sum()),
                     z_of_posthoc=float((tY - t.mean()) / t.std()), share_t_pos=float((t > 0).mean()),
                     share_cum_ge_posthoc=float((cum >= s["cum"]).mean()))
            if nm == "sample":
                e["est_full_count_t_ge_posthoc"] = float((t >= tY).sum() / d["approx_sampling_rate"])
            # 쪽별
            sid = (a[ok, 0].astype(np.int64) // E.NX) % 2
            for k, lab in ((0, "S"), (1, "L")):
                tt = t[sid == k]
                if len(tt):
                    e[f"side_{lab}"] = dict(configs=int(len(tt)), t_mean=float(tt.mean()), t_p99=float(np.percentile(tt, 99)),
                                            t_max=float(tt.max()), share_t_ge_posthoc=float((tt >= tY).mean()))
        d[f"n_ge_{thr}"] = e
    out[nm] = d

# 지형(필터 없는 방아쇠 168 × 쪽 2 × 청산 112 전수)에서 POSTHOC1과 같은 청산·같은 쪽인 방아쇠 순위
land = z["land"]
ids = land[:, 0].astype(np.int64)
x = ids % E.NX
sd = (ids // E.NX) % 2
xp = ph_id % E.NX
m = (x == xp) & (sd == 0) & (land[:, col["Y_n"]] >= 100)
sub = land[m]
order = np.argsort(-sub[:, col["Y_t"]])
top = []
for i in order[:15]:
    sp = G.spec_of(int(sub[i, 0]))
    top.append(dict(trig=sp["trig"], Y_n=int(sub[i, col["Y_n"]]), Y_mean=float(sub[i, col["Y_mean"]]), Y_t=float(sub[i, col["Y_t"]]),
                    H1_mean=float(sub[i, col["H1_mean"]]), H2_mean=float(sub[i, col["H2_mean"]]), Q4_mean=float(sub[i, col["Q4_mean"]])))
out["land_same_exit_S_top15_by_t"] = top
out["land_same_exit_S_share_Ymean_pos"] = float((sub[:, col["Y_mean"]] > 0).mean())
out["land_same_exit_S_configs"] = int(len(sub))
# 같은 청산의 아무 분 진입(baselines)
b = pd.read_csv(RES / "baselines.csv")
bb = b[(b.side == "S") & (b.exit == E.EXIT_NAMES[xp])].iloc[0]
out["any_minute_same_exit_S"] = {k: float(bb[k]) for k in b.columns if k.endswith(("_n", "_cum", "_mean")) and pd.notna(bb[k])}

# ---------------------------------------------------------------- 5. 사용자 본안 360줄
u = pd.read_csv(RES / "user_table.csv")
p = u.null_pct_Y
n = len(u)
def grp(df):
    return dict(rows=int(len(df)), ge90=int((df.null_pct_Y >= 90).sum()), le10=int((df.null_pct_Y <= 10).sum()),
                Y_cum_pos=int((df.Y_cum > 0).sum()), median_pct=float(df.null_pct_Y.median()))
parts = u.spec.str.extract(r"^(?P<tf>\dm)\.RUN\.(?P<col>[rg])(?P<k>\d) → (?P<side>[SL]) TP3_SL(?P<sl>\d)_(?P<dl>\w+)$")
u = pd.concat([u, parts], axis=1)
from math import comb
binom_tail = lambda k, n, p: sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))
out["user_table"] = dict(
    rows=n, ge90=int((p >= 90).sum()), le10=int((p <= 10).sum()), expected_each_tail=n * 0.1,
    binom_p_ge90_if_independent=float(binom_tail(int((p >= 90).sum()), n, 0.1)),
    binom_p_le10_if_independent=float(binom_tail(int((p <= 10).sum()), n, 0.1)),
    median_pct=float(p.median()), Y_cum_pos=int((u.Y_cum > 0).sum()),
    note="null_pct_Y = 같은 청산·(달×한국 시) 칸 무작위 진입 200벌 2026 누적 대비 백분위(동률 0점 처리). 360줄은 서로 강하게 겹쳐(k 연속, 같은 사건 다른 청산) 독립이 아니다",
    by_group={f"{c}->{s}": grp(u[(u.col == c) & (u.side == s)]) for c, s in (("r", "S"), ("g", "S"), ("r", "L"))},
    by_tf={tf: grp(u[u.tf == tf]) for tf in ("1m", "2m", "3m")},
    by_deadline={dl: grp(u[u.dl == dl]) for dl in ("H60", "KEND", "C0", "C1")},
    by_sl={sl: grp(u[u.sl == sl]) for sl in ("0", "3")},
    top_ge90=u.sort_values("null_pct_Y", ascending=False).head(12)[["spec", "Y_n", "Y_cum", "null_pct_Y", "H2_cum", "Q4_cum", "Y25_cum"]].to_dict("records"),
    ge90_also_Y25_pos=int(((p >= 90) & (u.Y25_cum > 0)).sum()),
    ge90_also_H1_H2_pos=int(((p >= 90) & (u.H1_cum > 0) & (u.H2_cum > 0)).sum()),
)
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
json.dump(out, open(VER / "stats_part3.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
