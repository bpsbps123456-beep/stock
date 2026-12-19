"""나스닥 상위 100 2일 가속(S2|60m|W2) 실제 매매 종목 수(K) 고르기 근거.

입력(다시 받지 않음): ../results/main/picks_{N100,U51}.csv, rows_*.csv, picks_*_openfix.csv, bench.parquet
출력: ../results/recent/k_choice.json
실행: py k_choice.py

규칙: 비용 0%가 본값, 편도 0.1%·0.25% 스프레드는 민감도 칸만. 판정 주 구간 H2(07-01..12-17)·N2(11-02..12-17),
분기 Q3·Q4. H1·Y25는 장세 위험 참고만. 탐색 범위: 같은 2026 창의 6세대, 설정 K 10개(1·3·5·10은 이미 봄).
하루 K 수익 = rank<=K이고 held인 종목 ret 평균(없으면 0) = engine.daily_k. 채점 = rows.scored이고 진입일이 창 안.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
sys.path.insert(0, ROOT)
import engine as E  # noqa: E402
from gbrc import manifest  # noqa: E402

MAIN = os.path.join(os.path.dirname(HERE), "results", "main")
ROUT = os.path.join(os.path.dirname(HERE), "results", "recent")
UNIS = ["N100", "U51"]
KS = list(range(1, 11))
W = {"H2": ("2026-07-01", "2026-12-17"), "N2": ("2026-11-02", "2026-12-17"),
     "Q3": ("2026-07-01", "2026-09-30"), "Q4": ("2026-10-01", "2026-12-17")}
RISK = {"H1": ("2026-01-02", "2026-06-30"), "Y25": ("2025-03-10", "2025-12-31")}
ALLW = {**W, **RISK}
SPREADS = {"s10bp": 0.001, "s25bp": 0.0025}
LOOKBACKS = [21, 42, 63]
MOVE_KS = [1, 3, 5]
SEED = 20261219
NBOOT = 5000
BLOCK = 5
NW_LAG = 5


def pp(x):
    return round(float(x) * 100, 2)


def cum(s):
    return float(np.prod(1 + np.asarray(s, float)) - 1)


def mdd(r):
    v = np.cumprod(1 + np.asarray(r, float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], v]))[1:]
    return float((v / peak - 1).min()) if len(v) else 0.0


def sl(s, a, b):
    return s[(s.index >= a) & (s.index <= b)]


def tstat(x):
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return None
    return round(float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))), 2)


def nw_t(x, lag=NW_LAG):
    """Newey-West(Bartlett) 표준오차로 평균의 t."""
    x = np.asarray(x, float)
    n = len(x)
    if n < lag + 2:
        return None
    e = x - x.mean()
    s = e @ e / n
    for j in range(1, lag + 1):
        s += 2 * (1 - j / (lag + 1)) * (e[j:] @ e[:-j]) / n
    if s <= 0:
        return None
    return round(float(x.mean() / np.sqrt(s / n)), 2)


def block_boot_p(a, b, rng):
    """원형 이동 5일 블록 부트스트랩(두 계열을 같은 날로 묶어 뽑음): P(누적 a > 누적 b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    nb = int(np.ceil(n / BLOCK))
    starts = rng.integers(0, n, size=(NBOOT, nb))
    idx = (starts[:, :, None] + np.arange(BLOCK)[None, None, :]).reshape(NBOOT, -1)[:, :n] % n
    la, lb = np.log1p(a)[idx].sum(1), np.log1p(b)[idx].sum(1)
    return round(float((la > lb).mean()), 4)


def load(u, suffix=""):
    picks = pd.read_csv(os.path.join(MAIN, f"picks_{u}{suffix}.csv"))
    rows = pd.read_csv(os.path.join(MAIN, f"rows_{u}.csv"))
    return picks, rows


def daily(picks, rows, k):
    d = E.daily_k(rows, picks, k)
    return d[d.scored.astype(bool)]


def turnover(picks, entries, k):
    """하루 새로 사는 종목 수(전날 상위 K에 없던 종목). 첫날은 K."""
    p = picks[(picks["rank"] <= k) & picks.held]
    sets = p.groupby("entry_date")["ticker"].apply(set).reindex(entries)
    out, prev = [], None
    for s in sets:
        s = s if isinstance(s, set) else set()
        out.append(len(s) if prev is None else len(s - prev))
        prev = s
    return pd.Series(out, index=entries, dtype=float)


def k_table(series, newn, k):
    res = {}
    for w, (a, b) in ALLW.items():
        r = sl(series, a, b)
        nn = sl(newn, a, b)
        chg = nn / k
        row = {"n_days": int(len(r)), "cum_pct": pp(cum(r)), "mdd_pct": pp(mdd(r)),
               "worst_day_pct": pp(r.min()), "best_day_pct": pp(r.max()),
               "sd_day_pct": pp(r.std(ddof=1)), "mean_day_pct": round(float(r.mean()) * 100, 3),
               "t_mean": tstat(r), "hit_pct": round(float((r > 0).mean()) * 100, 1),
               "cum_wo_best1_pct": pp(cum(r.drop(r.nlargest(1).index))),
               "cum_wo_best3_pct": pp(cum(r.drop(r.nlargest(3).index))),
               "avg_new_names_per_day": round(float(nn.mean()), 2)}
        for nm, s in SPREADS.items():
            row[f"cum_spread_{nm}_pct"] = pp(cum(r - chg * 2 * s))
        res[w] = row
    return res


def moving_k(series_by_k, lb):
    df = pd.DataFrame({k: series_by_k[k] for k in MOVE_KS})
    lg = np.log1p(df)
    trail = lg.rolling(lb, min_periods=lb).sum().shift(1)   # 그날 결과는 선택에 안 씀
    ok = trail.notna().all(axis=1)
    choice = pd.Series(np.nan, index=df.index)
    choice[ok] = trail[ok].idxmax(axis=1).astype(float)      # 동점이면 앞(작은 K)
    ret = pd.Series([df.at[i, int(c)] if pd.notna(c) else np.nan for i, c in zip(df.index, choice)], index=df.index)
    return ret, choice


def main():
    bench = pd.read_parquet(os.path.join(MAIN, "bench.parquet"))
    bench.index = bench.index.astype(str)
    out = {"meta": {"rule": "S2|60m|W2, t 종가 결정 → t+1 시가 매수 → t+2 시가 매도",
                    "cost_base": "0%", "spread_sensitivity": "편도 0.1%·0.25%, 바뀐 비중(새 종목/K)×2×스프레드를 그날 수익에서 뺌",
                    "windows": ALLW, "main_windows": list(W), "risk_reference_only": list(RISK),
                    "search": "같은 2026 창 6세대 탐색, 설정 K 10개(1·3·5·10은 이미 봄), 이동 전방 검증 L 3개 × K후보 3개",
                    "moving_k": "K∈{1,3,5} 중 지난 L 진입일 로그누적 최대(그날 제외, 동점 작은 K), L∈{21,42,63} 평균·최악",
                    "bootstrap": f"원형 이동 {BLOCK}일 블록 {NBOOT}회, 시드 {SEED}, 두 계열 같은 날 묶음",
                    "newey_west_lag": NW_LAG}}
    files = []
    for u in UNIS:
        files += [os.path.join(MAIN, f"picks_{u}.csv"), os.path.join(MAIN, f"rows_{u}.csv"),
                  os.path.join(MAIN, f"picks_{u}_openfix.csv")]
    files.append(os.path.join(MAIN, "bench.parquet"))
    m = manifest.build(files, provider="semi_rs_20261218/wide results/main(엔진 산출)")
    out["meta"]["inputs_sha12"] = manifest.sha12(m)
    out["meta"]["inputs"] = m

    rng = np.random.default_rng(SEED)
    out["universes"] = {}
    for u in UNIS:
        picks, rows = load(u)
        ser, newn = {}, {}
        for k in KS:
            d = daily(picks, rows, k)
            assert (d.n_held == k).all(), (u, k, "held<k")
            ser[k] = d["ret"]
            newn[k] = turnover(picks, d.index, k)
        # 엔진 저장값과 대조
        for k in (1, 3, 5, 10):
            ref = pd.read_parquet(os.path.join(MAIN, f"daily_{u}_K{k}.parquet"))["ret"]
            assert np.allclose(ser[k].reindex(ref.index).values, ref.values, atol=1e-12), (u, k)
        U = {"k_table": {k: k_table(ser[k], newn[k], k) for k in KS}}
        # 기준선
        U["bench_cum_pct"] = {w: {b: pp(cum(bench[b].reindex(sl(ser[1], a, bb).index).fillna(0)))
                                  for b in ("QQQ", "SOXX")} | {"ew": pp(cum(sl(daily(picks, rows, 1)["ew"], a, bb)))}
                              for w, (a, bb) in ALLW.items()}
        # 2) 순위별
        rk = {}
        for r in KS:
            p = picks[(picks["rank"] == r) & picks.held].set_index("entry_date")["ret"].reindex(ser[1].index)
            rk[r] = {w: {"mean_pct": round(float(sl(p, a, b).mean()) * 100, 3), "t": tstat(sl(p, a, b).dropna()),
                         "cum_pct": pp(cum(sl(p, a, b).fillna(0)))}
                     for w, (a, b) in ALLW.items()}
        U["rank_means"] = rk
        # 3) 짝 차이
        pairs = {}
        for ka, kb in ((1, 3), (3, 5), (1, 5)):
            pw = {}
            for w, (a, b) in ALLW.items():
                ra, rb = sl(ser[ka], a, b), sl(ser[kb], a, b)
                dd = (ra - rb).values
                pw[w] = {"n": int(len(dd)), "mean_diff_pct": round(float(dd.mean()) * 100, 3), "t": tstat(dd),
                         "nw_t": nw_t(dd), "cum_a_pct": pp(cum(ra)), "cum_b_pct": pp(cum(rb)),
                         "cum_gap_pp": pp(cum(ra) - cum(rb)),
                         "p_boot_cum_a_gt_b": block_boot_p(ra.values, rb.values, rng),
                         "days_a_better_pct": round(float((dd > 0).mean()) * 100, 1)}
            pairs[f"K{ka}_vs_K{kb}"] = pw
        U["pairs"] = pairs
        # 4) 이동 전방 검증
        mv = {}
        for lb in LOOKBACKS:
            ret, ch = moving_k(ser, lb)
            mv[lb] = {}
            for w, (a, b) in ALLW.items():
                r = sl(ret, a, b)
                c = sl(ch, a, b)
                mv[lb][w] = {"n": int(r.notna().sum()), "cum_pct": pp(cum(r.dropna())), "mdd_pct": pp(mdd(r.dropna())),
                             "worst_day_pct": pp(r.min()),
                             "share_K": {str(k): round(float((c == k).mean()) * 100, 1) for k in MOVE_KS}}
        mvs = {}
        for w in ALLW:
            v = [mv[lb][w]["cum_pct"] for lb in LOOKBACKS]
            mvs[w] = {"by_L": dict(zip(map(str, LOOKBACKS), v)), "mean_cum_pct": round(float(np.mean(v)), 2),
                      "worst_cum_pct": min(v), "best_cum_pct": max(v),
                      "fixed": {f"K{k}": U["k_table"][k][w]["cum_pct"] for k in MOVE_KS},
                      "share_K_by_L": {str(lb): mv[lb][w]["share_K"] for lb in LOOKBACKS},
                      "mdd_by_L": {str(lb): mv[lb][w]["mdd_pct"] for lb in LOOKBACKS}}
        U["moving_k"] = mvs
        # 5) 집중도(K1)
        conc = {}
        p1 = picks[(picks["rank"] == 1) & picks.held].set_index("entry_date")
        for w, (a, b) in ALLW.items():
            r = sl(ser[1], a, b)
            tk = p1["ticker"].reindex(r.index)
            best = r.sort_values(ascending=False)
            c = {"cum_pct": pp(cum(r)),
                 "best_days": [{"entry": i, "ticker": tk[i], "ret_pct": pp(best[i])} for i in best.index[:3]]}
            for nb in (1, 2, 3):
                c[f"wo_best{nb}_pct"] = pp(cum(r.drop(best.index[:nb])))
            contrib = np.log1p(r).groupby(tk).sum().sort_values(ascending=False)
            top = []
            for t in contrib.index[:3]:
                rr = r.where(tk != t, 0.0)
                top.append({"ticker": t, "days": int((tk == t).sum()), "logsum_pct": pp(contrib[t]),
                            "cum_without_pct": pp(cum(rr))})
            c["top_tickers"] = top
            c["n_unique_tickers"] = int(tk.nunique())
            # K3 비교용 최고 3일 의존
            r3 = sl(ser[3], a, b)
            c["K3_wo_best3_pct"] = pp(cum(r3.drop(r3.nlargest(3).index)))
            conc[w] = c
        U["concentration_K1"] = conc
        # 6) 시가 보정
        pf, _ = load(u, "_openfix")
        of = {}
        for k in (1, 2, 3):
            d = daily(pf, rows, k)
            of[f"K{k}"] = {w: {"base_cum_pct": U["k_table"][k][w]["cum_pct"], "openfix_cum_pct": pp(cum(sl(d["ret"], a, b))),
                               "openfix_mdd_pct": pp(mdd(sl(d["ret"], a, b))),
                               "openfix_worst_day_pct": pp(sl(d["ret"], a, b).min())}
                           for w, (a, b) in ALLW.items()}
        U["openfix"] = of
        out["universes"][u] = U

    os.makedirs(ROUT, exist_ok=True)
    with open(os.path.join(ROUT, "k_choice.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("inputs_sha12", out["meta"]["inputs_sha12"])


if __name__ == "__main__":
    main()
