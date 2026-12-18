"""최근 장세 재판정(BRIEF_recent.md). engine.py·analyze.py 결과(results/main)를 구간만 바꿔 다시 읽는다.

실행: py recent.py → ../results/recent/summary.json, monthly_delta.csv, start_sens.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A  # noqa: E402
import engine as E  # noqa: E402

OUT = E.OUT
ROUT = os.path.join(os.path.dirname(OUT), "recent")
U = E.UNIVERSES
EXP = [u for u in U if u != "U51"]
W = {"H2": ("2026-07-01", "2026-12-17"), "N2": ("2026-11-02", "2026-12-17"),
     "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-17")}
RISK = {"H1": ("2026-01-02", "2026-06-30"), "Y25": ("2025-03-10", "2025-12-31")}   # 장세 위험 한 줄용
STARTS = ["2026-06-01", "2026-07-01", "2026-08-03", "2026-09-01", "2026-10-01", "2026-11-02", "2026-12-01"]
END = "2026-12-17"
cum, sl, mdd = A.cum, A.sl, A.mdd


def pp(x):
    return round(float(x) * 100, 2)


def held_picks(u, k=3):
    p = pd.read_csv(os.path.join(OUT, f"picks_{u}.csv"))
    return p[(p["rank"] <= k) & p.held & (p.entry_date >= "2025-03-10") & (p.entry_date <= END)].copy()


def table(d, bench):
    out = {}
    for w, (a, b) in {**W, **RISK}.items():
        base = sl(d["U51"]["ret"], a, b)
        row = {}
        for u in U:
            r, ew = sl(d[u]["ret"], a, b), sl(d[u]["ew"], a, b)
            x = r - base
            row[u] = {"cum": pp(cum(r)), "ew": pp(cum(ew)), "vs_ew_pp": pp(cum(r) - cum(ew)),
                      "delta_vs_U51_pp": pp(cum(r) - cum(base)), "mdd": pp(mdd(r)), "n": int(len(r)),
                      "t_daily_delta": round(float(x.mean() / x.std() * np.sqrt(len(x))), 2) if u != "U51" else None,
                      "hit_vs_U51_pct": round(float((x > 0).mean()) * 100, 1) if u != "U51" else None}
        for bs in ("QQQ", "SOXX"):
            row[bs] = pp(cum(bench[bs].reindex(base.index).fillna(0)))
        out[w] = row
    return out


def without_best_day(d, u, a, b):
    r, base = sl(d[u]["ret"], a, b), sl(d["U51"]["ret"], a, b)
    bd = (r - base).idxmax()
    return {"best_day": bd, "best_day_gap_pp": pp((r - base).max()),
            "delta_without_pp": pp(cum(r.drop(bd)) - cum(base.drop(bd)))}


def contrib(u, a, b, k=3):
    h = held_picks(u, k)
    h = h[(h.entry_date >= a) & (h.entry_date <= b)]
    return (np.log1p(h.ret) / k).groupby(h.ticker).sum().sort_values(ascending=False)


def without_top_name(d, u, a, b, k=3):
    top = contrib(u, a, b, k)
    name = top.index[0]
    h = held_picks(u, k)
    h = h[h.ticker != name]
    r = h.groupby("entry_date")["ret"].mean().reindex(d[u].index).fillna(0.0)
    return {"name": name, "name_logpp": round(float(top.iloc[0]) * 100, 2),
            "delta_without_pp": pp(cum(sl(r, a, b)) - cum(sl(d["U51"]["ret"], a, b)))}


def criteria(d):
    out = {}
    for u in EXP:
        dl = {w: pp(cum(sl(d[u]["ret"], a, b)) - cum(sl(d["U51"]["ret"], a, b))) for w, (a, b) in W.items()}
        bd_h2 = without_best_day(d, u, *W["H2"])
        tn_h2 = without_top_name(d, u, *W["H2"])
        bd_n2 = without_best_day(d, u, *W["N2"])
        c = {"1_H2": dl["H2"], "2_N2": dl["N2"], "3_Q3": dl["Q3"], "3_Q4": dl["Q4"],
             "4_H2_without_best_day": bd_h2, "5_H2_without_top_name": tn_h2, "6_N2_without_best_day": bd_n2}
        passed = [dl["H2"] > 0, dl["N2"] > 0, dl["Q3"] > 0 and dl["Q4"] > 0, bd_h2["delta_without_pp"] > 0,
                  tn_h2["delta_without_pp"] > 0, bd_n2["delta_without_pp"] > 0]
        c["pass"] = passed
        c["n_pass"] = int(sum(passed))
        c["verdict"] = "최근 장세에서는 확대가 낫다 — 관찰 후보" if all(passed) else "최근 장세에서도 확대 이득 없음"
        out[u] = c
    return out


def bootstrap(d, block=5, reps=5000):
    rng = np.random.default_rng(20261219)
    out = {}
    for u in EXP:
        out[u] = {}
        for w in ("H2", "N2"):
            a, b = W[w]
            x = (np.log1p(sl(d[u]["ret"], a, b)) - np.log1p(sl(d["U51"]["ret"], a, b))).to_numpy()
            n = len(x)
            nb = int(np.ceil(n / block))
            starts = rng.integers(0, n - block + 1, size=(reps, nb))
            sums = np.array([x[(s[:, None] + np.arange(block)).ravel()[:n]].sum() for s in starts])
            out[u][w] = {"obs_logsum": round(float(x.sum()), 3), "p_gt0": round(float((sums > 0).mean()), 3)}
    return out


def rolling21(d):
    a, b = W["H2"]
    out = {}
    for u in EXP:
        x = np.log1p(sl(d[u]["ret"], a, b)) - np.log1p(sl(d["U51"]["ret"], a, b))
        roll = x.rolling(21).sum().dropna()
        out[u] = {"positive_pct": round(float((roll > 0).mean()) * 100, 1), "n_windows": int(len(roll)),
                  "last": round(float(roll.iloc[-1]) * 100, 2), "min": round(float(roll.min()) * 100, 2),
                  "max": round(float(roll.max()) * 100, 2)}
    return out


def k_sens():
    out = {}
    for k in (1, 3, 5, 10):
        d = A.load(k)
        out[f"K{k}"] = {w: {u: {"cum": pp(cum(sl(d[u]["ret"], a, b))),
                                "delta_vs_U51_pp": pp(cum(sl(d[u]["ret"], a, b)) - cum(sl(d["U51"]["ret"], a, b)))}
                            for u in U} for w, (a, b) in W.items()}
    return out


def moving_series(d, look):
    """analyze.moving_select와 같은 규칙(그달 첫 진입일 전날 종가에 아는 직전 look진입일 누적 1위)에 창만 바꾼다."""
    idx = d["U51"].index
    ret = pd.Series(np.nan, index=idx)
    chosen = {}
    for m in sorted({x[:7] for x in idx}):
        mi = [i for i, x in enumerate(idx) if x.startswith(m)]
        first = mi[0]
        if first < look + 1:
            continue
        win = idx[first - look - 1:first - 1]
        best = max(U, key=lambda u: (cum(d[u]["ret"].loc[win]), -U.index(u)))
        chosen[m] = best
        ret.iloc[mi] = d[best]["ret"].iloc[mi].to_numpy()
    return ret, chosen


def moving(d):
    out = {}
    for look in (21, 42, 63):
        r, ch = moving_series(d, look)
        out[f"look{look}"] = {"chosen_2026H2": {m: v for m, v in ch.items() if m >= "2026-07"}}
        for w, (a, b) in W.items():
            out[f"look{look}"][w] = {"cum": pp(cum(sl(r, a, b))),
                                     "delta_vs_U51_pp": pp(cum(sl(r, a, b)) - cum(sl(d["U51"]["ret"], a, b)))}
    out["mean_of_3"] = {w: round(float(np.mean([out[f"look{L}"][w]["delta_vs_U51_pp"] for L in (21, 42, 63)])), 2) for w in W}
    return out


def start_sens(d):
    rows = []
    for s in STARTS:
        base = cum(sl(d["U51"]["ret"], s, END))
        row = {"start": s, "U51_cum": pp(base)}
        for u in EXP:
            row[u] = pp(cum(sl(d[u]["ret"], s, END)) - base)
        rows.append(row)
    return rows


def semis_split(u, a, b, k=3):
    """N2 등에서 고른 종목을 반도체 51 종목·그 밖으로 나눈 기여(로그 %p, 날마다 1/k 비중)."""
    st = E.symbols_table()
    u51 = set(st.loc[st.semi51, "symbol"])
    h = held_picks(u, k)
    h = h[(h.entry_date >= a) & (h.entry_date <= b)]
    c = np.log1p(h.ret) / k
    semi = h.ticker.isin(u51)
    return {"share_picks_semis51_pct": round(float(semi.mean()) * 100, 1),
            "logpp_semis51": round(float(c[semi].sum()) * 100, 2), "logpp_other": round(float(c[~semi].sum()) * 100, 2),
            "n_picks": int(len(h))}


def turnover(d, u, k=3):
    p = held_picks(u, k)
    hold = p.groupby("entry_date")["ticker"].apply(set)
    prev, turn = set(), []
    for x in d[u].index:
        cur = hold.get(x, set())
        w_new = {t: 1 / len(cur) for t in cur} if cur else {}
        w_old = {t: 1 / len(prev) for t in prev} if prev else {}
        turn.append(sum(abs(w_new.get(t, 0) - w_old.get(t, 0)) for t in set(w_new) | set(w_old)))
        prev = cur
    return pd.Series(turn, index=d[u].index)


def spread(d):
    out = {}
    for u in U:
        t = turnover(d, u)
        out[u] = {f"{c * 100:g}%": {w: pp(cum(sl(d[u]["ret"] - c * t, a, b))) for w, (a, b) in (("H2", W["H2"]), ("N2", W["N2"]))}
                  for c in (0.001, 0.0025)}
    return out


def openfix():
    d = {u: pd.read_parquet(os.path.join(OUT, f"daily_{u}_K3_openfix.parquet")) for u in U}
    return {w: {u: {"cum": pp(cum(sl(d[u]["ret"], a, b))),
                    "delta_vs_U51_pp": pp(cum(sl(d[u]["ret"], a, b)) - cum(sl(d["U51"]["ret"], a, b)))} for u in U}
            for w, (a, b) in (("H2", W["H2"]), ("N2", W["N2"]))}


def monthly_delta(d):
    months = sorted({x[:7] for x in d["U51"].index if "2025-03" <= x[:7] and x <= END})
    rows = []
    for m in months:
        a, b = m + "-01", min(m + "-31", END)
        base = cum(sl(d["U51"]["ret"], a, b))
        rows.append({"month": m, "U51_cum": pp(base), **{u: pp(cum(sl(d[u]["ret"], a, b)) - base) for u in EXP}})
    return pd.DataFrame(rows).set_index("month")


def persistence(md):
    """지난 달 Δ 부호가 다음 달에도 같은 비율, 다음 달 Δ와의 순위 상관(유니버스별), 지난 달 1위 유니버스의 다음 달 Δ."""
    md = md[md.index >= "2025-04"]   # 2025-03은 3/10부터라 짧다
    out = {}
    for u in EXP:
        x = md[u].to_numpy()
        same = np.sign(x[1:]) == np.sign(x[:-1])
        out[u] = {"same_sign_pct": round(float(same.mean()) * 100, 1), "pairs": int(len(same)),
                  "corr_next": round(float(pd.Series(x[:-1]).corr(pd.Series(x[1:]), method="spearman")), 2)}
    full = md[EXP].copy()
    full.insert(0, "U51", 0.0)
    nxt = []
    for i in range(len(full) - 1):
        best = full.iloc[i].idxmax()
        nxt.append({"month": full.index[i + 1], "last_month_best": best, "next_delta_pp": float(full.iloc[i + 1][best])})
    nx = pd.DataFrame(nxt)
    out["follow_last_month_best"] = {"months": int(len(nx)), "mean_next_delta_pp": round(float(nx.next_delta_pp.mean()), 2),
                                     "positive_pct": round(float((nx.next_delta_pp > 0).mean()) * 100, 1),
                                     "since_2026_07": nx[nx.month >= "2026-07"].round(2).to_dict("records")}
    return out


def top_names(d):
    out = {}
    for u in U:
        out[u] = {}
        for w in ("H2", "N2"):
            c = contrib(u, *W[w])
            out[u][w] = {"top5": {t: round(v * 100, 2) for t, v in c.head(5).items()},
                         "bottom5": {t: round(v * 100, 2) for t, v in c.tail(5).items()}}
    return out


def main():
    os.makedirs(ROUT, exist_ok=True)
    d = A.load(3)
    bench = pd.read_parquet(os.path.join(OUT, "bench.parquet"))
    md = monthly_delta(d)
    res = {"windows": W, "risk_windows": RISK, "table": table(d, bench), "criteria": criteria(d),
           "bootstrap_5d": bootstrap(d), "rolling21_H2": rolling21(d), "k_sensitivity": k_sens(),
           "moving_select": moving(d), "start_sensitivity": start_sens(d),
           "semis_split": {u: {w: semis_split(u, *W[w]) for w in ("H2", "N2")} for u in U},
           "spread_sensitivity": spread(d), "openfix_sensitivity": openfix(),
           "persistence": persistence(md), "top_names": top_names(d)}
    md.to_csv(os.path.join(ROUT, "monthly_delta.csv"))
    pd.DataFrame(res["start_sensitivity"]).to_csv(os.path.join(ROUT, "start_sens.csv"), index=False)
    with open(os.path.join(ROUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    T = res["table"]
    for w in ("H2", "N2", "Q3", "Q4", "H1", "Y25"):
        print(w, {u: (T[w][u]["cum"], T[w][u]["delta_vs_U51_pp"], T[w][u]["vs_ew_pp"]) for u in U}, "QQQ", T[w]["QQQ"])
    for u, c in res["criteria"].items():
        print(u, c["n_pass"], c["pass"], c["4_H2_without_best_day"]["delta_without_pp"],
              c["5_H2_without_top_name"], c["6_N2_without_best_day"]["delta_without_pp"])


if __name__ == "__main__":
    main()
