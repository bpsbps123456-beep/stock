"""K(종목 수) 결론 반박 시도 — 독립 재계산.

k_choice.py·engine.py를 import하지 않는다. 원자료(cache/yf60m_wide, alp30m_patch, alp30m_delisted,
alp1d_wide_raw, alp1d_wide)와 inputs/symbols.csv에서 60분봉 판·N100 구성·S2 순위·수익을 다시 만든다.
대조용으로만 results/main/picks_N100.csv를 읽어 순위·수익이 같은지 확인한다.

비용 0%가 본값. 주 구간 H2·N2·Q3·Q4, H1·Y25는 장세 위험 참고.
실행: py k_attack.py  → ../../results/recent/verify_k_attack.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
WIDE = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = os.path.dirname(WIDE)
CACHE = os.path.join(BASE, "cache")
OUTP = os.path.join(WIDE, "results", "recent", "verify_k_attack.json")

HALF = {"2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27"}
PATCH = {"2025-07-03", "2025-11-28", "2025-12-24", "2026-11-05", "2026-11-27"}
DELISTED = {"AZPN", "CHAC", "COEP", "GV", "IAC", "PHH", "RDUS", "RSLS", "SWIN"}
FIRST_ENTRY, LAST_ENTRY = "2025-03-10", "2026-12-17"
WIN = {"H2": ("2026-07-01", "2026-12-17"), "N2": ("2026-11-02", "2026-12-17"),
       "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-17")}
RISK = {"H1": ("2026-01-02", "2026-06-30"), "Y25": ("2025-03-10", "2025-12-31")}
DISJ = {"Q3": ("2026-07-01", "2026-09-30"), "OCT": ("2026-10-01", "2026-10-31"), "N2": ("2026-11-02", "2026-12-17")}
ALLW = {**WIN, **RISK}
SEED = 7319
NSIM = 20000
CAND_RANK = 300


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ───────────── 판 ─────────────
def sessions():
    s = pd.read_parquet(os.path.join(CACHE, "yf60m_wide", "SPY.parquet"))
    t = s.index.tz_convert("America/New_York")
    mins = t.hour * 60 + t.minute
    return sorted({str(d) for d in t[(mins >= 570) & (mins < 960)].date})


def slots_from_yahoo(df):
    t = df.index.tz_convert("America/New_York")
    mins = np.asarray(t.hour * 60 + t.minute)
    v = df["Volume"].to_numpy(float)
    traded = (v > 0) | (df["High"].to_numpy() > df["Low"].to_numpy())
    keep = (np.isfinite(v) & traded & df["Open"].notna().to_numpy() & df["Close"].notna().to_numpy()
            & (mins >= 570) & (mins < 960) & ((mins - 570) % 60 == 0))
    day = np.array([str(x) for x in t.date])
    keep &= ~np.isin(day, list(PATCH))
    return pd.DataFrame({"d": day[keep], "k": (mins[keep] - 570) // 60,
                         "o": df["Open"].to_numpy()[keep], "c": df["Close"].to_numpy()[keep]})


def slots_from_30m(t, o, c, v):
    t = pd.DatetimeIndex(t).tz_convert("America/New_York")
    mins = np.asarray(t.hour * 60 + t.minute)
    day = np.array([str(x) for x in t.date])
    end = np.where(np.isin(day, list(HALF)), 780, 960)
    keep = (mins >= 570) & (mins < end) & ((mins - 570) % 30 == 0) & (np.asarray(v) > 0)
    g = pd.DataFrame({"d": day[keep], "m": mins[keep], "k": (mins[keep] - 570) // 60,
                      "o": np.asarray(o)[keep], "c": np.asarray(c)[keep]}).sort_values(["d", "m"])
    return g.groupby(["d", "k"]).agg(o=("o", "first"), c=("c", "last")).reset_index()


class Board:
    def __init__(self, days):
        self.days = days
        self.pos = {d: i for i, d in enumerate(days)}
        self.nb = np.array([4 if d in HALF else 7 for d in days])
        self.start = np.concatenate([[0], np.cumsum(self.nb)])
        self.tick, rows = [], {"C": [], "P": [], "O9": [], "FO": []}
        self.rows = rows

    def put(self, sym, g):
        g = g[g["d"].isin(self.pos.keys())].copy()
        di = g["d"].map(self.pos).to_numpy()
        k = g["k"].to_numpy().astype(int)
        ok = k < self.nb[di]
        g, di, k = g[ok], di[ok], k[ok]
        if not len(g):
            return
        nd, nbar = len(self.days), int(self.start[-1])
        C = np.full(nbar, np.nan)
        C[self.start[di] + k] = g["c"].to_numpy()
        C = pd.Series(C).ffill().to_numpy().copy()
        P = np.zeros(nd, bool)
        P[di] = True
        for i in np.where(~P)[0]:
            C[self.start[i]:self.start[i + 1]] = np.nan
        O9 = np.full(nd, np.nan)
        z = k == 0
        O9[di[z]] = g["o"].to_numpy()[z]
        FO = np.full(nd, np.nan)
        f = pd.DataFrame({"di": di, "k": k, "o": g["o"].to_numpy()}).sort_values(["di", "k"]).groupby("di")["o"].first()
        FO[f.index.to_numpy()] = f.to_numpy()
        self.tick.append(sym)
        for nm, arr in (("C", C), ("P", P), ("O9", O9), ("FO", FO)):
            self.rows[nm].append(arr)

    def done(self):
        for nm in ("C", "P", "O9", "FO"):
            setattr(self, nm, np.vstack(self.rows[nm]))
        self.LC = self.C[:, self.start[1:] - 1]
        self.ix = {t: i for i, t in enumerate(self.tick)}
        return self


def dv_table(days):
    d = pd.read_parquet(os.path.join(CACHE, "alp1d_wide_raw.parquet"))
    spy_sess = sorted(d.loc[d.symbol == "SPY", "date"].unique())
    vw = d["VWAP"].where(d["VWAP"].notna(), d["Close"])
    d = d.assign(dv=np.where(d["Volume"] > 0, d["Volume"] * vw, 0.0))
    dv = d.pivot(index="date", columns="symbol", values="dv").reindex(spy_sess)
    pos = dv > 0
    has = pos.any()
    firstpos = pos.idxmax()
    out = dv.fillna(0.0)
    idx = np.array(out.index)
    for s in out.columns:
        if not has[s]:
            out[s] = np.nan
        else:
            out.loc[idx < firstpos[s], s] = np.nan
    med = out.rolling(20, min_periods=1).median().reindex(days)
    close = d.pivot(index="date", columns="symbol", values="Close").reindex(days)
    return med, close


def build():
    days = sessions()
    log("sessions", len(days), days[0], days[-1])
    st = pd.read_csv(os.path.join(WIDE, "inputs", "symbols.csv"))
    nas = sorted(set(st.loc[st.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"]))
    med, close = dv_table(days)
    cols = [s for s in nas if s in med.columns]
    m = med[cols].fillna(0.0)
    # 후보: 어느 날이든 나스닥 DV20 상위 CAND_RANK 안(가격·체결 조건 전)
    rk = m.rank(axis=1, ascending=False, method="first")
    u51 = set(st.loc[st.semi51.astype(bool), "symbol"])
    cand = sorted(set(rk.columns[(rk <= CAND_RANK).any()]) | u51)
    log("candidates", len(cand))
    patch = pd.read_parquet(os.path.join(CACHE, "alp30m_patch.parquet"))
    pg = {s: slots_from_30m(g["t"], g["Open"], g["Close"], g["Volume"]) for s, g in patch.groupby("symbol") if s in cand}
    B = Board(days)
    for s in cand:
        f = os.path.join(CACHE, "yf60m_wide", f"{s}.parquet")
        if os.path.exists(f):
            g = slots_from_yahoo(pd.read_parquet(f))
            if s in pg and len(g):
                have = set(g["d"])
                pk = pg[s]
                keep = []
                for d in pk["d"]:
                    i = B.pos.get(d)
                    keep.append(i is not None and ((i > 0 and days[i - 1] in have) or (i + 1 < len(days) and days[i + 1] in have)))
                g = pd.concat([g, pk[np.array(keep, bool)][["d", "k", "o", "c"]]])
            B.put(s, g)
        elif s in DELISTED:
            f = os.path.join(CACHE, "alp30m_delisted", f"{s}.parquet")
            if os.path.exists(f):
                x = pd.read_parquet(f)
                B.put(s, slots_from_30m(x.index, x["Open"], x["Close"], x["Volume"]))
    B.done()
    DV = med.reindex(columns=B.tick).fillna(0.0).to_numpy().T
    RAW = close.reindex(columns=B.tick).to_numpy().T
    PX = np.where(np.isfinite(RAW), RAW, B.LC)
    # 전체 나스닥 DV 순위(검증용: 100번째 구성 종목이 후보 범위 안인지)
    full_rank = rk.reindex(columns=B.tick).to_numpy().T
    B.isnas = np.array([t in set(nas) for t in B.tick])
    B.u51 = np.array([i for i, t in enumerate(B.tick) if t in u51])
    log("board", len(B.tick))
    return B, DV, PX, full_rank


def n100(B, DV, PX, full_rank, i):
    T = np.array(B.tick)
    ok = B.isnas & B.P[:, i - 4:i + 1].all(1) & np.nan_to_num(PX[:, i] >= 5.0, nan=False)
    idx = np.where(ok)[0]
    idx = idx[np.lexsort((T[idx], -DV[idx, i]))][:100]
    assert len(idx) == 100
    assert np.nanmax(full_rank[idx, i]) < CAND_RANK, (B.days[i], np.nanmax(full_rank[idx, i]))
    return idx


def fit_slope(X):
    n = X.shape[1]
    L = np.cumsum(X, 1)
    kk = np.arange(1, n + 1) - (n + 1) / 2
    return (L * kk).sum(1) / (kk * kk).sum() * 7


def run(B, DV, PX, full_rank, O9, uni="N100"):
    C = B.C
    R = np.full_like(C, np.nan)
    R[:, 1:] = C[:, 1:] / C[:, :-1] - 1
    LR = np.log1p(R)
    days = B.days
    out = []
    for i in range(4, len(days) - 1):
        e = i + 1
        if days[e] < FIRST_ENTRY or days[e] > LAST_ENTRY:
            continue
        M = n100(B, DV, PX, full_rank, i) if uni == "N100" else B.u51
        a, b, c = B.start[i - 3], B.start[i - 1], B.start[i + 1]
        cols = np.arange(a, c)
        with np.errstate(invalid="ignore"):
            Bm = np.nanmean(R[np.ix_(M, cols)], 0)
        X = LR[np.ix_(M, cols)] - np.log1p(Bm)
        valid = np.isfinite(X).all(1) & B.P[M, i - 3:i + 1].all(1)
        no = b - a
        s2 = fit_slope(X[:, no:]) - fit_slope(X[:, :no])
        s1r = fit_slope(X[:, no:])
        s0 = X[:, no:].sum(1)
        ent = O9[M, e]
        x1, x2 = O9[M, e + 1], B.FO[M, e + 1]
        ex = np.where(np.isfinite(x1), x1, np.where(np.isfinite(x2), x2, B.LC[M, e]))
        ret = ex / ent - 1
        gap = np.where(np.isfinite(x1), x1 / B.LC[M, e] - 1, np.nan)  # e 종가 → e+1 시가(보유 중 밤사이)
        egap = ent / B.LC[M, i] - 1                                    # t 종가 → e 시가(진입 갭)
        tk = np.array([B.tick[m] for m in M])
        v = np.where(valid)[0]
        order = v[np.lexsort((tk[v], -s0[v], -s2[v]))]
        out.append(dict(entry=days[e], tk=tk, ret=ret, held=np.isfinite(ent), valid=valid, s2=s2, s0=s0, s1r=s1r,
                        order=order, gap=gap, egap=egap,
                        ew=float(np.nanmean(ret[np.isfinite(ret)]))))
    return out


# ───────────── 통계 ─────────────
def cum(x):
    return float(np.prod(1 + np.asarray(x, float)) - 1)


def pp(x):
    return None if x is None or not np.isfinite(x) else round(float(x) * 100, 2)


def tst(x):
    x = np.asarray(x, float)
    sd = x.std(ddof=1)
    return None if len(x) < 2 or sd == 0 else round(float(x.mean() / sd * np.sqrt(len(x))), 2)


def nwt(x, L=5):
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    g = [e @ e / n] + [(e[j:] @ e[:-j]) / n for j in range(1, L + 1)]
    v = g[0] + 2 * sum((1 - j / (L + 1)) * g[j] for j in range(1, L + 1))
    return round(float(x.mean() / np.sqrt(v / n)), 2) if v > 0 else None


def boot(a, b, rng, nb=5000, blk=5):
    a, b = np.log1p(np.asarray(a, float)), np.log1p(np.asarray(b, float))
    n = len(a)
    k = -(-n // blk)
    st = rng.integers(0, n, (nb, k))
    ix = ((st[:, :, None] + np.arange(blk)) % n).reshape(nb, -1)[:, :n]
    return round(float((a[ix].sum(1) > b[ix].sum(1)).mean()), 3)


def kser(D, k, key="order"):
    r = []
    for d in D:
        o = d[key][:k]
        h = o[d["held"][o]]
        r.append(float(np.mean(d["ret"][h])) if len(h) else 0.0)
    return pd.Series(r, index=[d["entry"] for d in D])


def wsel(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def main():
    rng = np.random.default_rng(SEED)
    B, DV, PX, full_rank = build()
    D = run(B, DV, PX, full_rank, B.O9)
    log("entries", len(D), D[0]["entry"], D[-1]["entry"])
    res = {"meta": {"code": "k_attack.py(독립, k_choice·engine import 없음)", "cost": "0%",
                    "windows": WIN, "risk_ref": RISK, "disjoint": DISJ, "seed": SEED, "nsim": NSIM}}

    # 0) 엔진 picks와 대조
    ref = pd.read_csv(os.path.join(WIDE, "results", "main", "picks_N100.csv"), dtype={"entry_date": str})
    mine = []
    for d in D:
        for r, j in enumerate(d["order"][:10], 1):
            mine.append((d["entry"], r, d["tk"][j], d["ret"][j]))
    mine = pd.DataFrame(mine, columns=["entry_date", "rank", "ticker", "ret"])
    ref = ref[(ref.entry_date >= FIRST_ENTRY) & (ref.entry_date <= LAST_ENTRY)]
    mg = ref.merge(mine, on=["entry_date", "rank"], how="outer", suffixes=("_e", "_m"))
    tick_mis = int((mg.ticker_e != mg.ticker_m).sum())
    ret_mis = int((~np.isclose(mg.ret_e, mg.ret_m, atol=1e-9, equal_nan=True)).sum())
    res["parity_vs_engine_picks"] = {"rows": int(len(mg)), "ticker_mismatch": tick_mis, "ret_mismatch": ret_mis,
                                     "examples": mg[(mg.ticker_e != mg.ticker_m)].head(5).astype(str).to_dict("records")}
    log("parity", tick_mis, ret_mis)

    S = {k: kser(D, k) for k in range(1, 11)}
    idx = S[1].index
    # 순위별
    rank_ser = {}
    for r in range(1, 11):
        rank_ser[r] = pd.Series([d["ret"][d["order"][r - 1]] for d in D], index=idx)
    res["rank_means"] = {w: {str(r): {"mean_pct": round(float(wsel(rank_ser[r], a, b).mean()) * 100, 3),
                                      "t": tst(wsel(rank_ser[r], a, b))} for r in range(1, 11)}
                         for w, (a, b) in ALLW.items()}
    res["k_cum_pct"] = {w: {str(k): pp(cum(wsel(S[k], a, b))) for k in range(1, 11)} for w, (a, b) in ALLW.items()}

    # 짝 차이 재계산
    pairs = {}
    for ka, kb in ((1, 3), (3, 5), (1, 5)):
        pw = {}
        for w, (a, b) in {**ALLW, **{"OCT": DISJ["OCT"]}}.items():
            ra, rb = wsel(S[ka], a, b), wsel(S[kb], a, b)
            dd = (ra - rb).to_numpy()
            pw[w] = {"n": len(dd), "mean_diff_pct": round(dd.mean() * 100, 3), "t": tst(dd), "nw_t": nwt(dd),
                     "cum_a": pp(cum(ra)), "cum_b": pp(cum(rb)), "p_boot": boot(ra, rb, rng)}
        pairs[f"K{ka}-K{kb}"] = pw
    res["pairs"] = pairs

    # ① 무작위 1·3종목 귀무, 상위 3 안에서 1위 라벨 섞기, 단순 대안(S0·S1최근)
    null = {}
    for w, (a, b) in ALLW.items():
        Dw = [d for d in D if a <= d["entry"] <= b]
        pools = [d["ret"][d["valid"] & d["held"] & np.isfinite(d["ret"])] for d in Dw]
        m1 = np.zeros(NSIM)
        m3 = np.zeros(NSIM)
        for p in pools:
            n = len(p)
            m1 += p[rng.integers(0, n, NSIM)]
            pick3 = np.argpartition(rng.random((NSIM, n)), 3, axis=1)[:, :3]
            m3 += p[pick3].mean(1)
        m1 /= len(pools)
        m3 /= len(pools)
        o1 = float(wsel(S[1], a, b).mean())
        o3 = float(wsel(S[3], a, b).mean())
        # 상위 3 안에서 1위가 특별한가: 매일 상위 3 중 하나를 무작위로 '1위'로 삼은 K1-K3
        top3 = np.array([d["ret"][d["order"][:3]] for d in Dw])
        diff_obs = float((top3[:, 0] - top3.mean(1)).mean())
        pick = rng.integers(0, 3, (NSIM, len(Dw)))
        diff_null = (top3[np.arange(len(Dw)), pick] - top3.mean(1)).mean(1)
        # 상위 10 안 순위 라벨 섞기 → K=1..10 누적의 최대(선택 편향)
        top10 = np.array([d["ret"][d["order"][:10]] for d in Dw])
        nsh = 4000
        perm = np.argsort(rng.random((nsh, len(Dw), 10)), axis=2)
        sh = np.take_along_axis(np.broadcast_to(top10, (nsh,) + top10.shape), perm, axis=2)
        cm = np.cumsum(sh, axis=2) / np.arange(1, 11)
        cums = np.exp(np.log1p(cm).sum(1)) - 1     # nsh × 10
        best_null = cums.max(1)
        obs_c = np.array([cum(wsel(S[k], a, b)) for k in range(1, 11)])
        kbest_null = cums.argmax(1) + 1
        null[w] = {
            "n_days": len(Dw), "mean_pool_size": round(float(np.mean([len(p) for p in pools])), 1),
            "K1_mean_pct": round(o1 * 100, 3), "rand1_mean_pct": round(float(m1.mean()) * 100, 3),
            "rand1_p_ge_K1": round(float((m1 >= o1).mean()), 4),
            "rand1_q05_q95_pct": [round(float(np.quantile(m1, q)) * 100, 3) for q in (0.05, 0.95)],
            "K3_mean_pct": round(o3 * 100, 3), "rand3_mean_pct": round(float(m3.mean()) * 100, 3),
            "rand3_p_ge_K3": round(float((m3 >= o3).mean()), 4),
            "top3_rank1_minus_avg_obs_pct": round(diff_obs * 100, 3),
            "top3_label_shuffle_p_ge_obs": round(float((diff_null >= diff_obs).mean()), 4),
            "best_K_obs": int(obs_c.argmax() + 1), "best_K_cum_obs_pct": pp(obs_c.max()),
            "shuffle10_p_bestcum_ge_obs": round(float((best_null >= obs_c.max()).mean()), 4),
            "shuffle10_p_K1_cum_ge_obs": round(float((cums[:, 0] >= obs_c[0]).mean()), 4),
            "shuffle10_share_bestK_is_1": round(float((kbest_null == 1).mean()), 3),
            "shuffle10_share_bestK_is_10": round(float((kbest_null == 10).mean()), 3),
            "shuffle10_share_K1_worst": round(float((cums.argmin(1) == 0).mean()), 3),
        }
    res["null_tests"] = null
    # 같은 순열이 4개 주 창 모두에서 K1을 최고로 만드는 확률(겹친 창이라 독립 아님)
    Dall = [d for d in D if WIN["H2"][0] <= d["entry"] <= WIN["H2"][1]]
    top10 = np.array([d["ret"][d["order"][:10]] for d in Dall])
    ent = np.array([d["entry"] for d in Dall])
    nsh = 4000
    perm = np.argsort(rng.random((nsh, len(Dall), 10)), axis=2)
    sh = np.take_along_axis(np.broadcast_to(top10, (nsh,) + top10.shape), perm, axis=2)
    lg = np.log1p(np.cumsum(sh, axis=2) / np.arange(1, 11))
    allbest = np.ones(nsh, bool)
    disjbest = np.ones(nsh, bool)
    for w, (a, b) in WIN.items():
        msk = (ent >= a) & (ent <= b)
        allbest &= lg[:, msk].sum(1).argmax(1) == 0
    for w in ("Q3", "Q4"):
        a, b = WIN[w]
        msk = (ent >= a) & (ent <= b)
        disjbest &= lg[:, msk].sum(1).argmax(1) == 0
    obs_best = {w: int(np.argmax([cum(wsel(S[k], *WIN[w])) for k in range(1, 11)]) + 1) for w in WIN}
    res["overlap"] = {"obs_best_K_by_window": obs_best,
                      "shuffle_P_K1_best_in_all4": round(float(allbest.mean()), 4),
                      "shuffle_P_K1_best_in_Q3_and_Q4": round(float(disjbest.mean()), 4),
                      "note": "H2=Q3∪Q4, N2⊂Q4. 서로 겹치지 않는 조각은 Q3·OCT·N2."}

    # 단순 대안 순위
    alt = {}
    for nm, key in (("S0", "s0"), ("S1recent", "s1r")):
        for d in D:
            v = np.where(d["valid"])[0]
            d["ord_" + nm] = v[np.lexsort((d["tk"][v], -d[key][v]))]
        alt[nm] = {k: kser(D, k, "ord_" + nm) for k in (1, 3, 5)}
    res["alt_rankers"] = {w: {**{f"S2_K{k}": pp(cum(wsel(S[k], a, b))) for k in (1, 3, 5)},
                              **{f"{nm}_K{k}": pp(cum(wsel(alt[nm][k], a, b))) for nm in alt for k in (1, 3, 5)},
                              "EW": pp(cum(wsel(pd.Series([d["ew"] for d in D], index=idx), a, b)))}
                          for w, (a, b) in ALLW.items()}
    same1 = np.mean([d["order"][0] == d["ord_S0"][0] for d in D if "2026-07-01" <= d["entry"] <= "2026-12-17"])
    res["alt_rankers"]["H2_share_same_top1_S2_vs_S0"] = round(float(same1), 3)

    # ② 집중도: K1-K3 차이가 며칠·몇 종목·갭 큰 날에 몰렸나
    conc = {}
    for w, (a, b) in ALLW.items():
        Dw = [d for d in D if a <= d["entry"] <= b]
        r1, r3 = wsel(S[1], a, b), wsel(S[3], a, b)
        dd = r1 - r3
        t1 = pd.Series([d["tk"][d["order"][0]] for d in Dw], index=r1.index)
        g1 = pd.Series([d["gap"][d["order"][0]] for d in Dw], index=r1.index)
        e1 = pd.Series([d["egap"][d["order"][0]] for d in Dw], index=r1.index)
        lgap = np.log1p(r1) - np.log1p(r3)
        top = dd.sort_values(ascending=False)
        c = {"n": len(dd), "cum_gap_log_pp": round(float(lgap.sum()) * 100, 2),
             "mean_diff_pct": round(float(dd.mean()) * 100, 3)}
        for nb in (1, 2, 3, 5):
            rest = dd.drop(top.index[:nb])
            c[f"wo_top{nb}_diffdays"] = {"mean_diff_pct": round(float(rest.mean()) * 100, 3), "t": tst(rest),
                                          "K1_cum": pp(cum(r1.drop(top.index[:nb]))), "K3_cum": pp(cum(r3.drop(top.index[:nb])))}
        c["top_diff_days"] = [{"entry": i, "K1": t1[i], "diff_pct": pp(dd[i]), "K1_ret_pct": pp(r1[i]),
                               "night_gap_pct": pp(g1[i]), "entry_gap_pct": pp(e1[i])} for i in top.index[:5]]
        # 한 종목 빼기(그 종목이 1위인 날을 뺌)
        byt = lgap.groupby(t1).sum().sort_values(ascending=False)
        lot = []
        for t in byt.index[:3]:
            keep = t1 != t
            lot.append({"ticker": t, "days": int((~keep).sum()), "log_gap_pp": round(float(byt[t]) * 100, 2),
                        "mean_diff_wo_pct": round(float(dd[keep].mean()) * 100, 3), "t_wo": tst(dd[keep]),
                        "K1_cum_wo": pp(cum(r1[keep])), "K3_cum_wo": pp(cum(r3[keep]))})
        c["leave_one_ticker"] = lot
        # 갭 큰 날: K1 종목 밤사이 갭(e 종가→e+1 시가) |갭| ≥ 5%
        big = (g1.abs() >= 0.05)
        c["bigNightGap5"] = {"days": int(big.sum()), "log_gap_pp_on": round(float(lgap[big].sum()) * 100, 2),
                             "log_gap_pp_off": round(float(lgap[~big].sum()) * 100, 2),
                             "mean_diff_off_pct": round(float(dd[~big].mean()) * 100, 3), "t_off": tst(dd[~big]),
                             "K1_cum_off": pp(cum(r1[~big])), "K3_cum_off": pp(cum(r3[~big]))}
        # 부분: 장중(e 시가→e 종가)과 밤사이 갭 로그 합, K1
        intr = pd.Series([np.log(B.LC[B.ix[d["tk"][d["order"][0]]], B.pos[d["entry"]]] /
                                 B.O9[B.ix[d["tk"][d["order"][0]]], B.pos[d["entry"]]]) for d in Dw], index=r1.index)
        c["K1_log_split_pp"] = {"intraday": round(float(intr.sum()) * 100, 2),
                                "overnight": round(float((np.log1p(r1) - intr).sum()) * 100, 2)}
        conc[w] = c
    res["concentration_K1_minus_K3"] = conc

    # K3-K5 집중도(최근 창)
    c35 = {}
    for w in ("N2", "Q4", "H2"):
        a, b = WIN[w]
        dd = wsel(S[3], a, b) - wsel(S[5], a, b)
        top = dd.sort_values(ascending=False)
        c35[w] = {f"wo_top{nb}": {"mean_pct": round(float(dd.drop(top.index[:nb]).mean()) * 100, 3),
                                  "t": tst(dd.drop(top.index[:nb])), "nw_t": nwt(dd.drop(top.index[:nb]).to_numpy())}
                  for nb in (0, 1, 3, 5)}
        # 순위 4·5 평균 vs 1~3 평균(같은 것) + 상위 5 라벨 섞기 귀무
        Dw = [d for d in D if a <= d["entry"] <= b]
        t5 = np.array([d["ret"][d["order"][:5]] for d in Dw])
        obs = float((t5[:, :3].mean(1) - t5.mean(1)).mean())
        perm = np.argsort(rng.random((NSIM, len(Dw), 5)), axis=2)
        shv = np.take_along_axis(np.broadcast_to(t5, (NSIM,) + t5.shape), perm, axis=2)
        nl = (shv[:, :, :3].mean(2) - shv.mean(2)).mean(1)
        c35[w]["top5_label_shuffle_p_ge_obs"] = round(float((nl >= obs).mean()), 4)
    res["K3_minus_K5_attack"] = c35

    # 이동 K 재계산
    df = pd.DataFrame({k: S[k] for k in (1, 3, 5)})
    lgk = np.log1p(df)
    mv = {}
    for L in (21, 42, 63):
        tr = lgk.rolling(L).sum().shift(1)
        ok = tr.notna().all(axis=1)
        ch = pd.Series(np.nan, index=df.index)
        ch[ok] = tr[ok].idxmax(1)
        rr = pd.Series([df.at[i, int(c)] if c == c else np.nan for i, c in ch.items()], index=df.index)
        mv[str(L)] = {w: pp(cum(wsel(rr, a, b).dropna())) for w, (a, b) in ALLW.items()}
    res["moving_k_cum_pct"] = mv

    # 스프레드 민감도(K3, 편도 0.1%) 재계산
    def newnames(k):
        prev, out = None, []
        for d in D:
            s = set(d["tk"][d["order"][:k]])
            out.append(k if prev is None else len(s - prev))
            prev = s
        return pd.Series(out, index=idx, dtype=float)
    sp = {}
    for k in (1, 3):
        nn = newnames(k)
        sp[f"K{k}"] = {w: {"cum0": pp(cum(wsel(S[k], a, b))),
                           "cum_s10": pp(cum(wsel(S[k] - nn / k * 2 * 0.001, a, b))),
                           "new_per_day": round(float(wsel(nn, a, b).mean()), 2)} for w, (a, b) in WIN.items()}
    res["spread_check"] = sp

    # 보충: K1 자체 최고일 제거·변동성·종목 빼기(1차 집중도 숫자 대조), 기준선
    sup = {}
    for w in ("H2", "N2"):
        a, b = WIN[w]
        r1, r3, r5 = (wsel(S[k], a, b) for k in (1, 3, 5))
        Dw = [d for d in D if a <= d["entry"] <= b]
        t1 = pd.Series([d["tk"][d["order"][0]] for d in Dw], index=r1.index)
        x = {"K1_wo_best": [pp(cum(r1.drop(r1.nlargest(n).index))) for n in (1, 2, 3)],
             "K3_wo_best": [pp(cum(r3.drop(r3.nlargest(n).index))) for n in (1, 2, 3)],
             "K5_wo_best1": pp(cum(r5.drop(r5.nlargest(1).index))),
             "sd_day_pct": {"K1": pp(r1.std(ddof=1)), "K3": pp(r3.std(ddof=1))},
             "worst_day_pct": {"K1": pp(r1.min()), "K3": pp(r3.min())},
             "n_unique_K1": int(t1.nunique()), "t_mean": {"K1": tst(r1), "K3": tst(r3)}}
        contrib = np.log1p(r1).groupby(t1).sum().sort_values(ascending=False)
        x["K1_ticker_out"] = [{"ticker": t, "days": int((t1 == t).sum()), "logsum_pp": pp(contrib[t]),
                               "K1_cum_wo": pp(cum(r1.where(t1 != t, 0.0)))} for t in contrib.index[:3]]
        sup[w] = x
    res["supplement_K1"] = sup

    # U51 대조(고정 51종목)
    DU = run(B, DV, PX, full_rank, B.O9, uni="U51")
    refu = pd.read_csv(os.path.join(WIDE, "results", "main", "picks_U51.csv"), dtype={"entry_date": str})
    refu = refu[(refu.entry_date >= FIRST_ENTRY) & (refu.entry_date <= LAST_ENTRY)]
    mu = pd.DataFrame([(d["entry"], r, d["tk"][j], d["ret"][j]) for d in DU for r, j in enumerate(d["order"][:10], 1)],
                      columns=["entry_date", "rank", "ticker", "ret"])
    mgu = refu.merge(mu, on=["entry_date", "rank"], how="outer", suffixes=("_e", "_m"))
    SU = {k: kser(DU, k) for k in (1, 3, 5)}
    uo = {"parity_ticker_mismatch": int((mgu.ticker_e != mgu.ticker_m).sum()),
          "parity_ret_mismatch": int((~np.isclose(mgu.ret_e, mgu.ret_m, atol=1e-9, equal_nan=True)).sum()),
          "n_u51_on_board": int(len(B.u51))}
    for w, (a, b) in {**ALLW, "OCT": DISJ["OCT"]}.items():
        r1, r3, r5 = (wsel(SU[k], a, b) for k in (1, 3, 5))
        d13, d35 = (r1 - r3).to_numpy(), (r3 - r5).to_numpy()
        Dw = [d for d in DU if a <= d["entry"] <= b]
        top3 = np.array([d["ret"][d["order"][:3]] for d in Dw])
        obs = float((top3[:, 0] - top3.mean(1)).mean())
        pk = rng.integers(0, 3, (NSIM, len(Dw)))
        nl = (top3[np.arange(len(Dw)), pk] - top3.mean(1)).mean(1)
        uo[w] = {"K1": pp(cum(r1)), "K3": pp(cum(r3)), "K5": pp(cum(r5)),
                 "rank1_mean_pct": round(float(top3[:, 0].mean()) * 100, 3), "rank1_t": tst(top3[:, 0]),
                 "K1-K3_mean_pct": round(d13.mean() * 100, 3), "K1-K3_t": tst(d13), "K1-K3_nw_t": nwt(d13),
                 "K1-K3_p_boot": boot(r1, r3, rng), "top3_label_shuffle_p": round(float((nl >= obs).mean()), 4),
                 "K3-K5_mean_pct": round(d35.mean() * 100, 3), "K3-K5_nw_t": nwt(d35), "K3-K5_p_boot": boot(r3, r5, rng)}
        # U51 K1-K3 집중: 차이 최고 3일 제거
        dd = r1 - r3
        uo[w]["K1-K3_wo_top3_mean_pct"] = round(float(dd.drop(dd.nlargest(3).index).mean()) * 100, 3)
    res["U51"] = uo

    # ⑤ Alpaca 시가 보정(독립 구현)
    ad = pd.read_parquet(os.path.join(CACHE, "alp1d_wide.parquet"))
    ao = ad.pivot(index="date", columns="symbol", values="Open").reindex(index=B.days, columns=B.tick).to_numpy().T
    ac = ad.pivot(index="date", columns="symbol", values="Close").reindex(index=B.days, columns=B.tick).to_numpy().T
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = ao * (B.LC / ac)
        bad = np.isfinite(B.O9) & np.isfinite(norm) & (np.abs(B.O9 / norm - 1) > 0.02)
    O9f = np.where(bad, norm, B.O9)
    Df = run(B, DV, PX, full_rank, O9f)
    Sf = {k: kser(Df, k) for k in (1, 2, 3, 5)}
    of = {"cells_fixed_in_board": int(bad.sum())}
    for w, (a, b) in ALLW.items():
        r1, r3, r5 = wsel(Sf[1], a, b), wsel(Sf[3], a, b), wsel(Sf[5], a, b)
        d13, d35 = (r1 - r3).to_numpy(), (r3 - r5).to_numpy()
        of[w] = {"K1": pp(cum(r1)), "K2": pp(cum(wsel(Sf[2], a, b))), "K3": pp(cum(r3)), "K5": pp(cum(r5)),
                 "K1-K3_mean_pct": round(d13.mean() * 100, 3), "K1-K3_nw_t": nwt(d13), "K1-K3_p_boot": boot(r1, r3, rng),
                 "K3-K5_mean_pct": round(d35.mean() * 100, 3), "K3-K5_nw_t": nwt(d35), "K3-K5_p_boot": boot(r3, r5, rng)}
    res["openfix"] = of

    os.makedirs(os.path.dirname(OUTP), exist_ok=True)
    with open(OUTP, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log("wrote", OUTP)


if __name__ == "__main__":
    main()
