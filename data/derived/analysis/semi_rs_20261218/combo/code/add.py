"""10세대 덧붙임(BRIEF_add.md): 급등 종목만 24:00에 먼저 팔기(T1), 온도계와 함께(T3), 남는 돈 채우기(T6). 출력 ../results/add.json, add_daily.csv. 실행: py -W ignore add.py"""
import json
import os

import numpy as np
import pandas as pd

import combo as c


def split_w(ret1, surge, k=3):
    """[진입일, k] 24:00에 먼저 파는 정도(문턱 평균), 온도계가 켜진 정도."""
    r = np.nan_to_num(ret1[:, :k])
    e = np.mean([r >= h for h in c.TH], 0)
    a = np.mean([c.meter(surge, W) < 0 for W in c.WS], 0)[:, None]
    return e, a


def tday(x):
    x = x[np.isfinite(x)]
    return {"mean": float(x.mean() * 100), "t": float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), "days": int(len(x))}


def wide(lo, hi, wins, ks):
    p = pd.read_parquet(os.path.join(c.CA, "wide.parquet"))
    p = p[(p.dvr >= lo) & (p.dvr <= hi) & p.r_next.notna() & p.r_h1.notna()].copy()
    q = p[p.s2.notna()].sort_values(["e", "s2", "s0", "ticker"], ascending=[True, False, False, True])
    q["rank"] = q.groupby("e").cumcount() + 1
    days = np.array(sorted(p.e.unique()))
    ew, e1 = (p.groupby("e")[z].mean().reindex(days).to_numpy() for z in ("r_next", "r_h1"))
    s = p[p.ret1 >= .05].groupby("e")
    sn, s1 = s.r_next.mean().reindex(days).to_numpy() - ew, s.r_h1.mean().reindex(days).to_numpy() - e1
    out = {}
    G = c.grid_of(q, ["ret1", "r_next", "r_h1"], max(ks))
    rn, r1 = np.nan_to_num(G["r_next"]), np.nan_to_num(G["r_h1"])
    for w, (a, b) in wins.items():
        z = (days >= a) & (days <= b)
        out[f"급등 초과|{w}"] = {"to_h1": tday(s1[z]), "to_next": tday(sn[z]), "after": tday((sn - s1)[z])}
        for k in ks:
            e, on = split_w(G["ret1"], sn, k)
            base = rn[:, :k].mean(1)
            t1 = (e * r1[:, :k] + (1 - e) * rn[:, :k]).mean(1)
            t3 = on[:, 0] * t1 + (1 - on[:, 0]) * base
            out[f"K{k}|{w}"] = {"base": c.cum(base[z]), "T1": c.cum(t1[z]), "T3": c.cum(t3[z]), "T1_t": tday((t1 - base)[z])["t"], "all_h1": c.cum(r1[:, :k].mean(1)[z])}
    return out


def main():
    rng = np.random.default_rng(c.SEED + 1)
    p = pd.read_parquet(os.path.join(c.CA, "panel.parquet"))
    D = c.build(p)
    dy = D["days"]
    S = {k: (dy >= a) & (dy <= b) for k, (a, b) in c.WINS.items()}
    x3, rn, r10, base = D["x"][:, :3], D["rn"][:, :3], D["r10"][:, :3], D["base"]
    e, on = split_w(x3, D["surge"])
    T1 = (e * r10 + (1 - e) * rn).mean(1)
    a = on[:, 0]
    R = {"T1": T1, "T3": a * T1 + (1 - a) * base}
    one = np.ones(len(dy))
    out = {"rules": {r: c.stats(v, base, one, S) for r, v in R.items()}, "null": {}, "judge": {}, "theta": {}, "months": {}}
    # 무작위: 같은 날 상위 3 안에서 먼저 팔 자리를 섞기
    for r in R:
        A = a[:, None] if r == "T3" else 1.0
        w = A * e
        out["null"][r] = {}
        for k in ("H2", "N2w"):
            ix = np.where(S[k])[0]
            o = np.argsort(rng.random((5000, len(ix), 3)), 2)
            we = w[ix][np.arange(len(ix))[None, :, None], o]
            v = (np.prod(1 + (we * r10[ix] + (1 - we) * rn[ix]).mean(2), 1) - 1) * 100
            real = c.cum(R[r][ix])
            out["null"][r][k] = {"pct": float((v < real).mean() * 100 + (v == real).mean() * 50), "null_median": float(np.median(v)), "share_early": float(w[ix].mean())}
    rr = {**{r: c.combo(D, *z) for r, z in c.RULES.items()}, **R}
    for k in ("H2", "N2w"):
        pv, mx = c.white(np.array([rr[r][S[k]] - base[S[k]] for r in rr]).T, rng)
        out[f"white13_{k}"] = {r: {"p": float(pv[j]), "p_max": mx[j]} for j, r in enumerate(rr)}
    W = {k: c.WINS[k] for k in ("H2", "N2w", "11월", "12월", "7~10월")}
    out["wide_101_500"] = wide(101, 500, W, (3, 10))
    out["regime_1_100"] = wide(1, 100, {"2025": ("2025-03-20", "2025-12-31"), "2026H1": ("2026-01-02", "2026-06-30"), "H2": c.WINS["H2"], "N2w": c.WINS["N2w"]}, (3,))
    b = {k: c.cum(base[s]) for k, s in S.items()}
    for r in R:
        o = out["rules"][r]
        j = {"1": o["H2"]["cum"] > max(b["H2"], 0), "2": o["N2w"]["cum"] > b["N2w"], "3": all(o[w]["cum"] >= b[w] for w in ("11월", "12월")), "4": all(o[w]["diff_wo_best3"] > 0 for w in ("H2", "N2w")),
             "5": out["null"][r]["H2"]["pct"] >= 95, "6": all(np.mean([out["wide_101_500"][f"K{k}|{w}"][r] - out["wide_101_500"][f"K{k}|{w}"]["base"] for k in (3, 10)]) > 0 for w in ("H2", "N2w")),
             "7": all(o[w]["cum"] > o[w]["base_scaled"] for w in ("H2", "N2w"))}
        out["judge"][r] = {**{k: bool(v) for k, v in j.items()}, "n": int(sum(j.values()))}
    for h in c.TH:
        f = np.nan_to_num(x3) >= h
        v, u = np.where(f, r10, rn).mean(1), np.where(f, 0, rn).mean(1)
        out["theta"][f"{h:.0%}"] = {k: {"T1": c.cum(v[s]), "S1c": c.cum(u[s]), "share": float(f[s].mean())} for k, s in S.items()}
    mo = np.array([d[:7] for d in dy])
    S1c = rr["S1c"]
    for m in sorted(set(mo[S["H2"]])):
        z = mo == m
        out["months"][m] = {"탭": c.cum(base[z]), "24:00": c.cum(D["P"]["없음"]["1000"][z]), "S1c": c.cum(S1c[z]), "S1f": c.cum(rr["S1f"][z]), "S3c": c.cum(rr["S3c"][z]), "T1": c.cum(T1[z]), "T3": c.cum(R["T3"][z]), "100평균": c.cum(D["ew"][z]), "온도계": float(a[z].mean())}
    # 급등 종목은 언제 무너지나(상위 100, 상위 20)
    q = p[p.e >= "2026-07-01"].copy()
    q["x"] = np.expm1(q.ret1)
    q["night"] = (1 + q.r_next) / (1 + q.r_1000) - 1
    out["when"] = {}
    for un, n in (("100종목", 100), ("가속 상위 20", 20), ("가속 상위 3", 3)):
        g = q.assign(**{z + "_x": q[z] - q.groupby("e")[z].transform("mean") for z in ("r_1000", "night", "r_next")})
        g = g[(g["rank"] <= n) & (g.x >= .05)]
        for w in ("H2", "7~10월", "N2w", "11월", "12월"):
            lo, hi = c.WINS[w]
            h = g[(g.e >= lo) & (g.e <= hi)].groupby("e")
            out["when"][f"{un}|{w}"] = {z: tday(h[z + "_x"].mean().to_numpy()) for z in ("r_1000", "night", "r_next")}
    # 남는 돈 채우기(12/22까지)
    m = pd.read_csv(os.path.join(c.F, "adapt", "results", "methods.csv"), index_col=0)
    n = len(m)
    idle = 1 - D["W"]["S1c"].sum(1)[:n]
    cols = [z for z in m.columns if z.endswith("|1000") and z != "E1|1000"]
    T6 = {z: S1c[:n] + idle * m[z].to_numpy() for z in cols}
    T6["11개 평균"] = np.mean([T6[z] for z in cols], 0)
    out["fill"] = {z: {k: c.cum(v[s[:n]]) for k, s in S.items()} for z, v in {"S1c 그대로": S1c[:n], "탭 규칙": base[:n], **T6}.items()}
    # T6 판정: 11개 평균(BRIEF_add). 5·6은 재지 않아 불합격, 7은 비중이 늘 1이라 기준과 같은 비교
    v, bs = T6["11개 평균"], base[:n]
    d6 = {k: float((v - bs)[s[:n]].sum() - np.sort((v - bs)[s[:n]])[-3:].sum()) * 100 for k, s in S.items()}
    f6, b6 = out["fill"]["11개 평균"], out["fill"]["탭 규칙"]
    j = {"1": f6["H2"] > max(b6["H2"], 0), "2": f6["N2w"] > b6["N2w"], "3": all(f6[w] >= b6[w] for w in ("11월", "12월")), "4": all(d6[w] > 0 for w in ("H2", "N2w")), "5": False, "6": False, "7": all(f6[w] > b6[w] for w in ("H2", "N2w"))}
    out["judge"]["T6"] = {**{k: bool(z) for k, z in j.items()}, "n": int(sum(j.values()))}
    out["fill_wo_best3"] = d6
    # 다음 진입일(12/28)에 쓸 온도계
    sv = np.r_[D["surge"], np.nan, np.nan]
    out["meter_next"] = {str(w): float(c.meter(sv, w)[len(dy) + 1] * 100) for w in c.WS}
    out["meter_last10"] = [[str(d), round(float(v) * 100, 2)] for d, v in zip(dy[-10:], D["surge"][-10:])]
    pd.DataFrame({"탭 규칙": base, **R, "S1c": S1c, "100종목 평균": D["ew"]}, index=dy).to_csv(os.path.join(c.RES, "add_daily.csv"), float_format="%.6f", index_label="entry")
    json.dump(out, open(os.path.join(c.RES, "add.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = lambda v: round(v, 1)
    for r in R:
        print(r, {k: f(v["cum"]) for k, v in out["rules"][r].items()}, out["judge"][r], {k: f(v["pct"]) for k, v in out["null"][r].items()}, "좋은3일뺌", {k: f(out["rules"][r][k]["diff_wo_best3"]) for k in ("H2", "N2w")}, "t", {k: round(out["rules"][r][k]["t"], 2) for k in ("H2", "N2w")})
    print("보정 p", {k: {r: round(out[f"white13_{k}"][r]["p_max"], 2) for r in ("S1c", "T1", "T3")} for k in ("H2", "N2w")})
    for k, v in out["months"].items():
        print(k, {a: f(b) if a != "온도계" else round(b, 2) for a, b in v.items()})
    for k, v in out["theta"].items():
        print(k, {a: (f(b["T1"]), f(b["S1c"]), round(b["share"], 2)) for a, b in v.items()})
    for t in ("wide_101_500", "regime_1_100"):
        for k, v in out[t].items():
            print(t, k, {a: (f(b) if not isinstance(b, dict) else (round(b["mean"], 2), round(b["t"], 2))) for a, b in v.items()})
    for k, v in out["when"].items():
        print(k, {a: (round(b["mean"], 2), round(b["t"], 2), b["days"]) for a, b in v.items()})
    for k, v in out["fill"].items():
        print(k, {a: f(b) for a, b in v.items()})
    print("온도계(다음 진입)", out["meter_next"], out["meter_last10"])


if __name__ == "__main__":
    main()
