"""10세대 — 설거지 피하기·죽은 자식 놓기·변곡점과 조합(BRIEF.md). 입력 ../../cache/combo/{panel,wide}.parquet, ../results/rates.csv, ../../adapt/results/methods.csv
출력 ../results/{summary.json, daily.csv, grid_daily.csv, walk.csv}. 실행: py -W ignore combo.py  (약 1분)"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
B_ = os.path.dirname(HERE)
F = os.path.dirname(B_)
RES, CA = os.path.join(B_, "results"), os.path.join(F, "cache", "combo")
sys.path.insert(0, os.path.abspath(os.path.join(F, "..", "..", "..", "..")))
from gbrc import overfit  # noqa: E402

TH, WS, LS, LAG, SEED = (.05, .06, .07, .08), (10, 20, 40), (2, 3, 4, 5, 6, 8, 10), (0, 1, 3, 5), 20261225
WINS = {"H2": ("2026-07-01", "2026-12-23"), "N2w": ("2026-11-02", "2026-12-23"), "11월": ("2026-11-01", "2026-11-30"), "12월": ("2026-12-01", "2026-12-23"),
        "Q4": ("2026-10-01", "2026-12-23"), "Q3": ("2026-07-01", "2026-09-30"), "7~10월": ("2026-07-01", "2026-10-31")}
FILT, PAUSE, EXIT, INF = ("없음", "S1c", "S1f", "S3c", "S3f", "S4c", "S5c"), ("없음", "K1", "K2"), ("NEXT", "1000", "HALF", "LOSER"), ("없음", "R1c", "R1x", "R2h")
RULES = {"S1c": ("S1c", "없음", "NEXT", "없음"), "S1f": ("S1f", "없음", "NEXT", "없음"), "S3c": ("S3c", "없음", "NEXT", "없음"), "S3f": ("S3f", "없음", "NEXT", "없음"),
         "S4c": ("S4c", "없음", "NEXT", "없음"), "S5c": ("S5c", "없음", "NEXT", "없음"), "K1": ("없음", "K1", "NEXT", "없음"), "K2": ("없음", "K2", "NEXT", "없음"),
         "R1c": ("없음", "없음", "NEXT", "R1c"), "R1x": ("없음", "없음", "NEXT", "R1x"), "R2h": ("없음", "없음", "NEXT", "R2h")}
cum = lambda x: float(np.prod(1 + np.asarray(x)) - 1) * 100


def grid_of(p, cols, n):
    """[진입일, 순위 1..n] 배열들."""
    g = p[p["rank"] <= n]
    ix = pd.MultiIndex.from_product([sorted(p.e.unique()), range(1, n + 1)])
    g = g.set_index(["e", "rank"])[cols].reindex(ix)
    return {c: g[c].to_numpy(float).reshape(-1, n) for c in cols}


def meter(surge, W):
    """급등 온도계: 진입일 s에 쓸 수 있는 s−W−1..s−2의 평균(없는 날 제외). 음수면 추격이 지는 장."""
    m = np.full(len(surge), np.nan)
    for s in range(3, len(surge)):
        v = surge[max(0, s - W - 1):s - 1]
        m[s] = np.nanmean(v) if np.isfinite(v).any() else np.nan
    return m


def trail(x, L):
    """최근 L진입일(s−L−1..s−2) 로그 누적이 0보다 크면 1. 자료가 모자란 앞쪽은 1."""
    c = np.r_[0, np.cumsum(np.log1p(x))]
    o = np.ones(len(x))
    s = np.arange(L + 1, len(x))
    o[s] = (c[s - 1] - c[s - 1 - L]) > 0
    return o


def fill_w(flag, k=3):
    """앞에서부터 표시 없는 k개에 1/k."""
    ok = ~flag
    return (ok & (np.cumsum(ok, -1) <= k)) / k


def filters(ret1, pos, none, surge, n=20, k=3):
    """{빼기 이름: [진입일, n] 비중(문턱·창 평균)}, 온도계가 켜진 정도 a."""
    base = np.zeros((len(ret1), n))
    base[:, :k] = 1 / k
    r = np.nan_to_num(ret1, nan=0.0)
    c = lambda fl: np.where(fl, 0, base)
    a = np.mean([meter(surge, W) < 0 for W in WS], 0)[:, None]
    S1c, S1f = np.mean([c(r >= h) for h in TH], 0), np.mean([fill_w(r >= h, k) for h in TH], 0)
    out = {"없음": base, "S1c": S1c, "S1f": S1f, "S3c": a * S1c + (1 - a) * base, "S3f": a * S1f + (1 - a) * base}
    if pos is not None:
        out["S4c"] = np.mean([c((r >= h) & (np.nan_to_num(pos) >= 1)) for h in TH], 0)
        out["S5c"] = np.mean([c((r >= h) & (none == 0)) for h in TH], 0)
    return out, a[:, 0]


def shocks(days):
    """결정일별 금리 충격(+1 긴축, −1 완화)과 QQQ 변곡. days: 진입일 목록. 값은 전날까지."""
    q = pd.read_csv(os.path.join(RES, "rates.csv"), index_col=0)
    d5 = q.ff_dec27.diff(5)
    z = d5 / d5.rolling(60).std().shift(1)
    sg = np.sign(z.where(z.abs() >= 1, 0)).fillna(0)
    turn = (np.sign(q.qqq / q.qqq.shift(20) - 1) != np.sign(q.qqq / q.qqq.shift(5) - 1)).astype(float)
    pos = {d: i for i, d in enumerate(q.index)}
    dec = np.array([pos[d] - 1 for d in days])                  # 결정일 = 진입 전 거래일
    return sg.to_numpy()[dec], turn.to_numpy()[dec], z.to_numpy()[dec]


def after(hit, lag, h=5):
    """결정일 충격 hit(진입일 번호로 맞춤)에서 lag진입일 뒤부터 h진입일 동안 1."""
    o = np.zeros(len(hit), bool)
    for u in np.where(hit)[0]:
        o[u + lag:u + lag + h] = True
    return o


def build(p):
    days = sorted(p.e.unique())
    G = grid_of(p, ["ret1", "r_next", "r_1000", "n_pos", "n_news"], 20)
    x = np.expm1(G["ret1"])
    rn, r10 = np.nan_to_num(G["r_next"]), np.nan_to_num(G["r_1000"])
    A = p.assign(x=np.expm1(p.ret1)).groupby("e")
    ew = A.r_next.mean().to_numpy()
    surge = p.assign(x=np.expm1(p.ret1)).query("x >= .05").groupby("e").r_next.mean().reindex(days).to_numpy() - ew
    W, a = filters(x, G["n_pos"], np.where(np.isfinite(G["n_news"]), G["n_news"], 1), surge)
    lose = np.where(r10 < 0, r10, rn)
    P = {f: {"NEXT": (w * rn).sum(1), "1000": (w * r10).sum(1), "LOSER": (w * lose).sum(1)} for f, w in W.items()}
    for f in P:
        P[f]["HALF"] = (P[f]["NEXT"] + P[f]["1000"]) / 2
    base = P["없음"]["NEXT"]
    top10 = np.nanmean(G["r_next"][:, :10], 1)
    pau = {"없음": np.ones(len(days)), "K1": np.mean([trail(base, L) for L in LS], 0), "K2": np.mean([trail(top10 - ew, L) for L in LS], 0)}
    sg, turn, z = shocks(days)
    one = np.ones(len(days))
    inf = {"없음": (one, 0 * one), "R1c": (1 - np.mean([after(sg > 0, l) for l in LAG], 0), 0 * one), "R1x": (one, np.mean([after(sg != 0, l) for l in LAG], 0)),
           "R2h": (1 - turn / 2, 0 * one)}
    return dict(days=np.array(days), G=G, x=x, rn=rn, r10=r10, ew=ew, surge=surge, W=W, a=a, P=P, pau=pau, inf=inf, sg=sg, z=z, turn=turn, base=base)


def combo(D, f, k, e, i):
    m, x = D["inf"][i]
    return D["pau"][k] * m * ((1 - x) * D["P"][f][e] + x * D["P"][f]["1000"])


def expo(D, f, k, i):
    return D["W"][f].sum(1) * D["pau"][k] * D["inf"][i][0]


def stats(r, b, ex, S):
    o = {}
    for n, s in S.items():
        d = np.sort((r - b)[s])[::-1]
        o[n] = {"cum": cum(r[s]), "base": cum(b[s]), "diff_sum": float(d.sum() * 100), "diff_wo_best3": float(d[3:].sum() * 100), "expo": float(ex[s].mean()), "base_scaled": cum(b[s] * ex[s].mean()),
                "t": float(d.mean() / d.std(ddof=1) * np.sqrt(len(d))) if d.std() > 0 else 0.0, "wo_best3": cum(np.sort(r[s])[:-3])}
    return o


def block_perm(n, rng, b=5):
    bl = [np.arange(i, min(i + b, n)) for i in range(0, n, b)]
    return np.concatenate([bl[j] for j in rng.permutation(len(bl))])


def null_pct(D, name, S, rng, n=5000):
    """무작위 대조 백분위(누적 기준). 빼기는 같은 날 안에서 표시를 섞고, 쉬기는 켜고 끈 날을 5일 묶음으로 섞는다."""
    f, k, e, i = RULES[name]
    out = {}
    for w, s in S.items():
        if w not in ("H2", "N2w"):
            continue
        ix = np.where(s)[0]
        real = cum(combo(D, *RULES[name])[ix])
        v = np.empty(n)
        if f in ("S1c", "S3c", "S4c", "S5c"):
            w3, r3 = D["W"][f][ix, :3], D["rn"][ix, :3]
            o = np.argsort(rng.random((n, len(ix), 3)), 2)
            v = (np.prod(1 + (w3[np.arange(len(ix))[None, :, None], o] * r3).sum(2), 1) - 1) * 100
        elif f in ("S1f", "S3f"):
            x, r = np.nan_to_num(D["x"][ix]), D["rn"][ix]
            a = D["a"][ix, None] if f == "S3f" else 1.0
            for j in range(0, n, 500):
                o = np.argsort(rng.random((500, len(ix), 20)), 2)
                xx = x[np.arange(len(ix))[None, :, None], o]
                ww = np.mean([fill_w(xx >= h) for h in TH], 0)
                ww = a * ww + (1 - a) * D["W"]["없음"][ix]
                v[j:j + 500] = (np.prod(1 + (ww * r).sum(2), 1) - 1) * 100
        else:
            m, x = D["pau"][k] * D["inf"][i][0], D["inf"][i][1]
            for j in range(n):
                q = ix[block_perm(len(ix), rng)]
                v[j] = cum(m[q] * ((1 - x[q]) * D["base"][ix] + x[q] * D["P"]["없음"]["1000"][ix]))
        out[w] = {"pct": float((v < real).mean() * 100 + (v == real).mean() * 50), "null_median": float(np.median(v))}
    return out


def white(diff, rng, n=5000, b=5):
    """규칙 여러 개 중 최고를 고른 효과 보정(5일 묶음 원형 재추출, 표준화 통계). [일, 규칙] → (규칙별 p, 최고 보정 p)."""
    T, K = diff.shape
    mu, sd = diff.mean(0), diff.std(0, ddof=1) / np.sqrt(T)
    t0, Z = mu / sd, diff - mu
    st = rng.integers(0, T, (n, int(np.ceil(T / b))))
    ix = ((st[:, :, None] + np.arange(b)) % T).reshape(n, -1)[:, :T]
    t = Z[ix].mean(1) / sd
    return (t >= t0).mean(0), {k: float((t.max(1) >= v).mean()) for k, v in enumerate(t0)}


def wide_rep(lo, hi, wins, ks=(3, 10)):
    """101~500위(또는 1~100위) 되풀이. 다음 날 시가 매도만."""
    p = pd.read_parquet(os.path.join(CA, "wide.parquet"))
    p = p[(p.dvr >= lo) & (p.dvr <= hi) & p.r_next.notna()].copy()
    q = p[p.s2.notna()].sort_values(["e", "s2", "s0", "ticker"], ascending=[True, False, False, True])
    q["rank"] = q.groupby("e").cumcount() + 1
    days = sorted(p.e.unique())
    ew = p.groupby("e").r_next.mean().reindex(days).to_numpy()
    surge = p[p.ret1 >= .05].groupby("e").r_next.mean().reindex(days).to_numpy() - ew
    ns = p[p.ret1 >= .05].groupby("e").size().reindex(days).fillna(0).to_numpy()
    out = {"surge_excess": {w: {"mean": float(np.nanmean(surge[s])) * 100, "t": float(np.nanmean(surge[s]) / np.nanstd(surge[s], ddof=1) * np.sqrt(np.isfinite(surge[s]).sum())), "n": int(ns[s].sum())}
                            for w, (a, b) in wins.items() for s in [(np.array(days) >= a) & (np.array(days) <= b)] if s.any()}}
    G = grid_of(q, ["ret1", "r_next"], 20)
    rn = np.nan_to_num(G["r_next"])
    for k in ks:
        W, _ = filters(G["ret1"], None, None, surge, n=20, k=k)
        base = (W["없음"] * rn).sum(1)
        kk = np.mean([trail(base, L) for L in LS], 0)
        r = {**{f: (W[f] * rn).sum(1) for f in ("S1c", "S1f", "S3c", "S3f")}, "K1": kk * base}
        for w, (a, b) in wins.items():
            s = (np.array(days) >= a) & (np.array(days) <= b)
            if s.any():
                out[f"K{k}|{w}"] = {"base": cum(base[s]), "n_days": int(s.sum()), **{f: cum(v[s]) for f, v in r.items()}, **{f"{f}_t": float((v - base)[s].mean() / (v - base)[s].std(ddof=1) * np.sqrt(s.sum())) for f, v in r.items()}}
    return out


def main():
    rng = np.random.default_rng(SEED)
    p = pd.read_parquet(os.path.join(CA, "panel.parquet"))
    D = build(p)
    dy = D["days"]
    S = {k: (dy >= a) & (dy <= b) for k, (a, b) in WINS.items()}
    m = pd.read_csv(os.path.join(F, "adapt", "results", "methods.csv"), index_col=0)
    assert np.abs(D["base"][:len(m)] - m["E1|NEXT"].to_numpy()).max() < 1e-6 and list(m.index) == list(dy[:len(m)])
    out = {"days": {k: int(s.sum()) for k, s in S.items()}, "rules": {}, "judge": {}, "null": {}}
    # 규칙 11개
    rr = {r: combo(D, *c) for r, c in RULES.items()}
    for r, c in RULES.items():
        out["rules"][r] = stats(rr[r], D["base"], expo(D, c[0], c[1], c[3]), S)
        out["null"][r] = null_pct(D, r, S, rng)
    for w in ("H2", "N2w"):
        pv, mx = white(np.array([rr[r][S[w]] - D["base"][S[w]] for r in RULES]).T, rng)
        for j, r in enumerate(RULES):
            out["null"][r][w].update(p_boot=float(pv[j]), p_max=mx[j])
    # 되풀이
    wide = {k: WINS[k] for k in ("H2", "N2w", "11월", "12월", "7~10월")}
    out["wide_101_500"] = wide_rep(101, 500, wide)
    out["regime_1_100"] = wide_rep(1, 100, {"2025": ("2025-03-20", "2025-12-31"), "2026H1": ("2026-01-02", "2026-06-30"), "H2": WINS["H2"], "N2w": WINS["N2w"]}, ks=(3,))
    late = {}
    for r in ("K1", "K2", "R1c", "R1x", "R2h"):
        f, k, e, i = RULES[r]
        g = lambda v, d: np.r_[np.full(1, d), v[:-1]]
        mm, x = g(D["pau"][k] * D["inf"][i][0], 1.), g(D["inf"][i][1], 0.)
        late[r] = {w: cum((mm * ((1 - x) * D["base"] + x * D["P"]["없음"]["1000"]))[S[w]]) for w in S}
    out["late1"] = late
    for r in RULES:
        o, b = out["rules"][r], {w: out["rules"][r][w]["base"] for w in S}
        W5 = out["wide_101_500"]
        rep = (all(np.mean([W5[f"K{k}|{w}"][r] - W5[f"K{k}|{w}"]["base"] for k in (3, 10)]) > 0 for w in ("H2", "N2w")) if r in ("S1c", "S1f", "S3c", "S3f")
               else all(late[r][w] > b[w] for w in ("H2", "N2w")) if r in late else False)
        j = {"1": o["H2"]["cum"] > max(b["H2"], 0), "2": o["N2w"]["cum"] > b["N2w"], "3": all(o[w]["cum"] >= b[w] for w in ("11월", "12월")), "4": all(o[w]["diff_wo_best3"] > 0 for w in ("H2", "N2w")),
             "5": out["null"][r]["H2"]["pct"] >= 95, "6": bool(rep), "7": all(o[w]["cum"] > o[w]["base_scaled"] for w in ("H2", "N2w"))}
        out["judge"][r] = {**{k: bool(v) for k, v in j.items()}, "n": int(sum(j.values()))}
    # 표 1 금리 충격 시차
    st = lambda h: np.where(h & ~np.r_[False, h[:-1]])[0]
    ev = {}
    for nm, h in (("긴축", D["sg"] > 0), ("완화", D["sg"] < 0)):
        for l in (0, 1, 2, 3, 5, 10):
            u = [s + l for s in st(h) if S["H2"][s] and s + l < len(dy)]
            ev[f"{nm}|{l}"] = {"n": len(u), "accel": float(D["base"][u].mean() * 100), "accel_ew": float((D["base"] - D["ew"])[u].mean() * 100), "surge_ew": float(np.nanmean(D["surge"][u]) * 100), "ew": float(D["ew"][u].mean() * 100)}
        ev[f"{nm}|starts"] = [dy[s] for s in st(h) if S["H2"][s]]
    ev["평소"] = {"accel": float(D["base"][S["H2"]].mean() * 100), "accel_ew": float((D["base"] - D["ew"])[S["H2"]].mean() * 100), "surge_ew": float(np.nanmean(D["surge"][S["H2"]]) * 100)}
    out["rate_lags"] = ev
    out["meter_on"] = {w: float(D["a"][s].mean()) for w, s in S.items()}
    out["meter_on_month"] = pd.Series(D["a"], index=[d[:7] for d in dy]).groupby(level=0).mean().round(3).to_dict()
    # 표 2 급등 × 뉴스
    q = p[p.e >= "2026-07-01"].copy()
    q["x"] = np.expm1(q.ret1)
    q["ex"] = q.r_next - q.groupby("e").r_next.transform("mean")
    q["ex10"] = q.r_1000 - q.groupby("e").r_1000.transform("mean")
    q["news"] = np.where(q.n_pos >= 1, "회사 호재", np.where(q.n_news >= 1, "그 밖의 기사", "기사 없음"))
    tb = {}
    for un, g0 in (("100종목", q), ("가속 상위 20", q[q["rank"] <= 20])):
        for sn, g1 in (("+5% 이상", g0[g0.x >= .05]), ("+5% 미만", g0[g0.x < .05])):
            for nn in ("회사 호재", "그 밖의 기사", "기사 없음", "전체"):
                g = g1 if nn == "전체" else g1[g1.news == nn]
                for w in ("H2", "7~10월", "N2w", "11월", "12월"):
                    a, b = WINS[w]
                    h = g[(g.e >= a) & (g.e <= b)]
                    dd = h.groupby("e").ex.mean()
                    tb[f"{un}|{sn}|{nn}|{w}"] = {"n": len(h), "days": len(dd), "ex": float(h.ex.mean() * 100), "ex_day": float(dd.mean() * 100), "t": float(dd.mean() / dd.std(ddof=1) * np.sqrt(len(dd))) if len(dd) > 2 else None, "ex_1000": float(h.ex10.mean() * 100)}
    out["surge_news"] = tb
    # 격자와 이동 전방
    cells = list(itertools.product(FILT, PAUSE, EXIT, INF))
    X = np.array([combo(D, *c) for c in cells]).T
    nm = ["|".join(c) for c in cells]
    pd.DataFrame(X, index=dy, columns=nm).to_csv(os.path.join(RES, "grid_daily.csv"), float_format="%.6f", index_label="entry")
    C = np.vstack([np.zeros(len(cells)), np.cumsum(np.log1p(X), 0)])
    wk = np.array([pd.Timestamp(str(d)).toordinal() - 1 for d in dy]) // 7
    mo = np.array([d[:7] for d in dy])
    walk, rows = {}, []
    for per, g in (("매달", mo), ("매주", wk)):
        first = np.where(np.r_[True, g[1:] != g[:-1]])[0]
        for L in (21, 42, 63):
            for how in ("1위", "상위 10%"):
                r = np.full(len(dy), np.nan)
                for j, s in enumerate(first):
                    if dy[s] < "2026-09-01":
                        continue
                    en = first[j + 1] if j + 1 < len(first) else len(dy)
                    z = C[s - 1] - C[s - 1 - L]
                    pick = [int(z.argmax())] if how == "1위" else np.argsort(-z)[:34]
                    r[s:en] = X[s:en][:, pick].mean(1)
                    if how == "1위":
                        rows.append({"주기": per, "L": L, "from": dy[s], "pick": nm[pick[0]], "ret": cum(r[s:en]), "tab": cum(D["base"][s:en]), "mean336": cum(X[s:en].mean(1))})
                walk[f"{per}|{L}|{how}"] = {w: cum(r[S[w] & np.isfinite(r)]) for w in ("N2w", "11월", "12월", "Q4")} | {"9월~": cum(r[np.isfinite(r)])}
    z = dy >= "2026-09-01"
    walk["탭 규칙"] = {w: cum(D["base"][S[w]]) for w in ("N2w", "11월", "12월", "Q4")} | {"9월~": cum(D["base"][z])}
    walk["336개 평균"] = {w: cum(X.mean(1)[S[w]]) for w in ("N2w", "11월", "12월", "Q4")} | {"9월~": cum(X.mean(1)[z])}
    out["walk"] = walk
    pd.DataFrame(rows).to_csv(os.path.join(RES, "walk.csv"), index=False, float_format="%.3f")
    top = lambda w: [(nm[j], cum(X[S[w], j])) for j in np.argsort(-C[np.where(S[w])[0][-1] + 1] + C[np.where(S[w])[0][0]])[:8]]
    out["grid_top"] = {w: top(w) for w in ("H2", "N2w", "11월", "12월")}
    out["grid_share_above_tab"] = {w: float(np.mean([cum(X[S[w], j]) > cum(D["base"][S[w]]) for j in range(len(cells))])) for w in S}
    Y = X[S["H2"]]
    best = int((Y.mean(0) / Y.std(0, ddof=1)).argmax())
    out["overfit"] = {"best": nm[best], "line": overfit.report_line(Y, best, 10)}
    # 반반 섞기
    sl, bb = {}, D["base"][:len(m)]
    dm = np.array(m.index)
    for c in [c for c in m.columns if c not in ("E1|NEXT", "CASH", "QQQ")]:
        h = (bb + m[c].to_numpy()) / 2
        sl[c] = {w: cum(h[(dm >= a) & (dm <= b)]) for w, (a, b) in WINS.items()} | {"corr_H2": float(np.corrcoef(bb[dm >= "2026-07-01"], m[c][dm >= "2026-07-01"])[0, 1])}
    out["sleeve"] = sl
    dd = pd.DataFrame({"탭 규칙": D["base"], **rr, "100종목 평균": D["ew"], "급등−평균": D["surge"], "온도계": D["a"], "금리충격": D["sg"], "QQQ변곡": D["turn"]}, index=dy)
    dd.to_csv(os.path.join(RES, "daily.csv"), float_format="%.6f", index_label="entry")
    json.dump(out, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = lambda v: f"{v:+7.1f}"
    print("규칙     ", *[f"{w:>7}" for w in S], "| 통과 | 대조% H2/N2w | 최고 보정 p | 비중")
    print("탭 규칙  ", *[f(cum(D["base"][s])) for s in S.values()])
    for r in RULES:
        o = out["rules"][r]
        j = out["judge"][r]
        print(f"{r:8}", *[f(o[w]["cum"]) for w in S], "|", j["n"], "".join("O" if j[str(i)] else "x" for i in range(1, 8)), "|", f"{out['null'][r]['H2']['pct']:.0f}/{out['null'][r]['N2w']['pct']:.0f}", "|", f"{out['null'][r]['H2']['p_max']:.2f}/{out['null'][r]['N2w']['p_max']:.2f}", "|", f"{o['H2']['expo']:.2f}/{o['N2w']['expo']:.2f}")


if __name__ == "__main__":
    main()
