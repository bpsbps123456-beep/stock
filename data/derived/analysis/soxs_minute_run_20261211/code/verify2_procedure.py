"""반박 검증 2(2026-12-11): 같은 고르는 절차(B50·Bcum)가 앞선 분기 쌍에서도 통했나.

표본(grid_merged.npz 'sample', 해시 1/500) 중 2026 거래 50건 이상 설정을 분기마다 새로 시작하는 순차 거래로 다시 재고
(Q1 01-02~03-31, Q2 04-01~06-30, Q3 07-01~09-30, Q4 10-01~12-09, 방아쇠 봉 마감 시각 기준),
Q1→Q2, Q2→Q3, Q3→Q4 쌍마다 B50(선택 분기 n≥50·평균>0, t 1% 하한)과 Bcum(n≥30·평균>0, 누적) 절차를 다시 돌린다.
비용 본값 0%. 편도 0.1%·지연 1분은 값싼 관문 대용(G7·G8)으로만.
사용: py verify2_procedure.py [최대 설정 수, 기본 전부]
결과: ../verify/verify2_procedure.json, ../verify/verify2_procedure_configs.csv
"""
import json
import sys
import time

import numba as nb
import numpy as np
import pandas as pd

import engine as E
import grid as G

T = lambda s: pd.Timestamp(s, tz=E.ET).value
QW = {"Q1": (T("2026-01-02"), T("2026-04-01")), "Q2": (T("2026-04-01"), T("2026-07-01")),
      "Q3": (T("2026-07-01"), T("2026-10-01")), "Q4": (T("2026-10-01"), E.END_NS)}
QS = list(QW)
PAIRS = [("Q1", "Q2"), ("Q2", "Q3"), ("Q3", "Q4")]
VER = E.ROOT / "verify"
SEED = 20261211


@nb.njit(cache=True)
def seq_take(j, col, X, x):
    took = np.empty(len(j), np.int64)
    n, free = 0, -1
    for p in range(len(j)):
        if col[p] < 0 or j[p] <= free:
            continue
        took[n] = p
        n += 1
        free = X[x, col[p]]
    return took[:n]


def qstats(r, mon):
    n = len(r)
    if n == 0:
        return (0, np.nan, np.nan, 0.0, 0.0, np.nan)
    mu = r.mean()
    sd = r.std(ddof=1) if n > 1 else 0.0
    t = mu / max(sd, E.SD_FLOOR) * np.sqrt(n)
    cum = float(np.expm1(np.log1p(r).sum()))
    cost = float(np.expm1(np.log1p(r - 0.002).sum()))
    um = np.unique(mon)
    mp = np.mean([np.expm1(np.log1p(r[mon == u]).sum()) > 0 for u in um])
    return (n, mu, t, cum, cost, mp)


def simulate(ids):
    P = G.prep()
    tabs = P["tabs"]
    dec = np.array([G.decode(i) for i in ids])          # a, comb, ctx, side, x
    order = np.argsort(dec[:, 0], kind="stable")
    cols = ["n", "mean", "t", "cum", "cost01", "mpos"]
    res = np.full((len(ids), len(QS), len(cols)), np.nan)
    d1 = np.full((len(ids), len(QS)), np.nan)            # 지연 1분 누적
    t0 = time.time()
    done = 0
    for a in np.unique(dec[:, 0]):
        rows = order[dec[order, 0] == a]
        t, St, blw, sides = G.trigger_data(int(a), P)
        cb = G.combos(int(a))
        qi = np.full(len(t), -1)
        for k, q in enumerate(QS):
            qi[(t >= QW[q][0]) & (t < QW[q][1])] = k
        j1s = []
        for sd in E.SIDES:
            m = P["ms"][sd]
            j1 = E.entry_index(m, t, 1)
            j1s.append((j1.astype(np.int64), np.where(j1 >= 0, tabs[sd][2][np.maximum(j1, 0)], -1).astype(np.int64)))
        for r_ in rows:
            _, comb, ctx, side, x = dec[r_]
            sb, sc = cb[comb]
            ok = np.ones(len(t), bool)
            if sb >= 0:
                ok &= St[:, sb]
            if sc >= 0:
                ok &= St[:, sc]
            if ctx == 1:
                ok &= blw
            elif ctx == 2:
                ok &= ~blw
            sd = E.SIDES[side]
            R, X = tabs[sd][0], tabs[sd][1]
            eb, ec, em = sides[side]
            for k in range(len(QS)):
                sel = np.flatnonzero(ok & (qi == k))
                tk = seq_take(eb[sel], ec[sel], X, x)
                q = ec[sel][tk]
                res[r_, k] = qstats(R[x, q].astype(float), em[sel][tk])
                jj, cc = j1s[side]
                tk1 = seq_take(jj[sel], cc[sel], X, x)
                d1[r_, k] = float(np.expm1(np.log1p(R[x, cc[sel][tk1]].astype(float)).sum()))
        done += len(rows)
        del St
        print(f"a={a} {done}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    return res, d1, cols, P


def check_against_sim(ids, res, P, n=6):
    """finalists.sim(분기 창, 새 순차)과 대조."""
    import finalists as F
    F._BARS[(0, 0, 0)] = (P["B"], P["S"], P["EV"])
    rng = np.random.default_rng(1)
    out = []
    for r_ in rng.choice(len(ids), n, replace=False):
        sp = F.spec_from_id(int(ids[r_]))
        for k, q in enumerate(QS):
            st = F.wstats(F.sim(sp, lo=QW[q][0], hi=QW[q][1]))
            out.append(dict(id=int(ids[r_]), q=q, sim_n=st["n"], sim_cum=st["cum"], mine_n=int(res[r_, k, 0]),
                            mine_cum=float(res[r_, k, 3]), match=bool(st["n"] == res[r_, k, 0] and abs(st["cum"] - res[r_, k, 3]) < 1e-6)))
    return out


def binom_sf(k, n, p):
    from math import comb
    return float(sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


T_BINS = [-np.inf, -2, -1, 0, 1, 2, 3, 4, 6, 8, np.inf]
C_BINS = [-np.inf, -0.5, -0.25, 0, 0.25, 0.5, 1, 2, np.inf]


def pair_report(ids, res, d1, sel_q, nxt_q, pool_mask, top=20):
    a, b = QS.index(sel_q), QS.index(nxt_q)
    S, N = res[:, a], res[:, b]
    nt = N[:, 0] > 0
    npos = nt & (N[:, 3] > 0)
    out = {}
    for key, nmin, score_col, bins in (("B50", 50, 2, T_BINS), ("Bcum", 30, 3, C_BINS)):
        el_curve = pool_mask & (S[:, 0] >= nmin)
        sc = S[:, score_col]
        bi = np.digitize(sc[el_curve], bins[1:-1])
        curve = []
        for k in range(len(bins) - 1):
            m = bi == k
            tr_ = nt[el_curve][m]
            curve.append(dict(bin=f"{bins[k]:g}~{bins[k + 1]:g}", configs=int(m.sum()), next_traded=int(tr_.sum()),
                              next_pos=int(npos[el_curve][m].sum()),
                              pos_share=float(npos[el_curve][m].sum() / tr_.sum()) if tr_.sum() else None,
                              next_cum_median=float(np.median(N[el_curve][m][tr_, 3])) if tr_.sum() else None))
        elig = el_curve & (S[:, 1] > 0)
        idx = np.flatnonzero(elig)
        rank = idx[np.argsort(-sc[idx], kind="stable")][:top]
        base_tr = elig & nt
        base_rate = float(npos[base_tr].sum() / base_tr.sum()) if base_tr.sum() else None
        all_tr = pool_mask & nt
        base_all = float(npos[all_tr].sum() / all_tr.sum())
        # 값싼 관문 대용(확인 분기): G1 누적>0·평균>0, G2 t≥1.5, G6 달 60%↑, G7 지연 1분 누적>0, G8 편도 0.1% 누적>0
        def cheap(rows):
            g1 = (N[rows, 3] > 0) & (N[rows, 1] > 0)
            g2 = N[rows, 2] >= 1.5
            g6 = N[rows, 5] >= 0.6
            g7 = d1[rows, b] > 0
            g8 = N[rows, 4] > 0
            return dict(G1=int(g1.sum()), G2=int(g2.sum()), G6=int(g6.sum()), G7=int(g7.sum()), G8=int(g8.sum()),
                        all5=int((g1 & g2 & g6 & g7 & g8).sum()))
        brows = np.flatnonzero(base_tr)
        cb = cheap(brows)
        top_rows = [dict(id=int(ids[r]), sel_n=int(S[r, 0]), sel_score=float(sc[r]), sel_cum=float(S[r, 3]),
                         next_n=int(N[r, 0]), next_cum=float(N[r, 3]), next_mean=float(N[r, 1]) if N[r, 0] else None,
                         next_t=float(N[r, 2]) if N[r, 0] else None, spec=G.spec_of(int(ids[r]))["trig"] + " | " +
                         " & ".join(G.spec_of(int(ids[r]))["states"]) + " " + G.spec_of(int(ids[r]))["ctx"] + " → " +
                         G.spec_of(int(ids[r]))["side"] + " " + G.spec_of(int(ids[r]))["exit"]) for r in rank]
        kpos = int(sum(1 for r in rank if N[r, 0] > 0 and N[r, 3] > 0))
        distinct = len({(int(S[r, 0]), round(float(S[r, 3]), 6)) for r in rank})
        nc = N[rank, 3]
        out[key] = dict(pool_eligible=int(elig.sum()), curve=curve,
                        top1=top_rows[0] if top_rows else None,
                        top20_next_pos=kpos, top20_n=len(rank), top20_distinct_sel=distinct,
                        top20_next_cum_median=float(np.median(nc)) if len(nc) else None,
                        top20_next_cum_mean=float(np.mean(nc)) if len(nc) else None,
                        top20_next_cum_compounded_eq=float(np.mean(nc)) if len(nc) else None,
                        top20_side_S=int(sum(1 for r in rank if G.decode(ids[r])[3] == 0)),
                        base_rate_eligible=base_rate, base_rate_all_traded=base_all,
                        base_next_cum_median=float(np.median(N[base_tr, 3])) if base_tr.sum() else None,
                        binom_p_top20_ge=binom_sf(kpos, len(rank), base_rate) if base_rate is not None and len(rank) else None,
                        cheap_gates_top20=cheap(rank), cheap_gates_base_share={k: v / max(len(brows), 1) for k, v in cb.items()},
                        top20=top_rows)
    return out


def gate_chance():
    g = pd.read_csv(E.RESULTS / "gates.csv")
    gs = pd.read_csv(E.RESULTS / "gates_sens.csv")
    g["score_key"] = g["split"]
    allg = pd.concat([g, gs], ignore_index=True)
    Gs = [f"G{i}" for i in range(1, 10)]
    out = {"evaluations": int(len(allg)), "observed_all_pass": int(allg.all_pass.sum()),
           "observed_by_key": allg.groupby("score_key").all_pass.sum().astype(int).to_dict()}
    for lab, d in (("all160", allg), ("prereg40", g), ("sens120", gs), ("Bsplit80", allg[allg.score_key.str.startswith("B")]),
                   ("Asplit80", allg[allg.score_key.str.startswith("A")])):
        p = d[Gs].astype(float).mean()
        out[lab] = dict(n=int(len(d)), rates=p.round(4).to_dict(), prod=float(p.prod()), expected=float(len(d) * p.prod()),
                        observed=int(d.all_pass.sum()))
    # 그룹별 비율을 따로 곱해 더한 기대(점수 키마다 통과율이 다름)
    out["expected_sum_by_key"] = float(sum(len(d) * d[Gs].astype(float).mean().prod() for _, d in allg.groupby("score_key")))
    # 상관: 관문 쌍 phi, 확인 구간 부호 계열(G1·G7·G8·G9)의 결합 대 곱
    X = allg[Gs].astype(float)
    out["phi"] = X.corr().round(3).to_dict()
    fam = ["G1", "G7", "G8", "G9"]
    out["sign_family"] = dict(joint=float(X[fam].prod(1).mean()), product=float(X[fam].mean().prod()))
    out["G1_given"] = {k: float(X.loc[X.G1 == 1, k].mean()) for k in Gs}
    # 중복: 같은 확인 구간 (n, 누적)을 낸 통과 설정
    ap = allg[allg.all_pass]
    out["all_pass_distinct_conf_trades"] = int(len({(int(r.conf_n), round(float(r.conf_cum), 6)) for r in ap.itertuples()}))
    out["all_pass_list"] = [f"{r.score_key}#{r.rank} n{int(r.conf_n)} {r.conf_cum:+.3f}" for r in ap.itertuples()]
    out["distinct_conf_trades_160"] = int(len({(r.split, int(r.conf_n), round(float(r.conf_cum), 6)) for r in allg.itertuples()}))
    return out


def main():
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    z = np.load(E.RESULTS / "grid_merged.npz")
    samp = z["sample"]
    del z
    ok = samp[:, 1] >= 50
    ids_all = samp[ok, 0].astype(np.int64)
    sampQ = samp[ok][:, [13, 14, 15, 16, 17, 18, 19, 20]]   # 연속 순차의 Q3·Q4 (n, mean, t, cum)
    del samp
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(ids_all))
    if lim:
        perm = perm[:lim]
    ids = ids_all[perm]
    sampQ = sampQ[perm]
    sub20 = np.zeros(len(ids), bool)
    sub20[:min(20000, len(ids))] = True                        # 무작위 20,000(과제 지정)
    res, d1, cols, P = simulate(ids)
    rec = {"configs_simulated": int(len(ids)), "sample_total_rows": int(len(ok)), "sample_n2026_ge50": int(ok.sum()),
           "quarters": {q: [str(pd.Timestamp(v[0], tz="UTC").tz_convert(E.ET)), str(pd.Timestamp(v[1], tz="UTC").tz_convert(E.ET))]
                        for q, v in QW.items()},
           "note": "분기마다 순차 새로 시작, 방아쇠 봉 마감 시각으로 분기 배정, 청산은 분기 밖으로 넘어갈 수 있음. 비용 0%"}
    rec["check_vs_finalists_sim"] = check_against_sim(ids, res, P)
    # 연속 순차(표본 열)와 새 순차 Q3·Q4 일치
    for k, q in ((2, "Q3"), (3, "Q4")):
        c0 = 0 if q == "Q3" else 4
        dn = np.abs(res[:, k, 0] - sampQ[:, c0])
        rec[f"vs_sample_{q}"] = dict(n_equal=float((dn == 0).mean()), n_within1=float((dn <= 1).mean()),
                                    sign_cum_equal=float((np.sign(res[:, k, 3]) == np.sign(sampQ[:, c0 + 3])).mean()))
    # 분기별 전체 분포
    rec["quarter_base"] = {q: dict(traded=int((res[:, k, 0] > 0).sum()),
                                   pos_share=float(((res[:, k, 3] > 0) & (res[:, k, 0] > 0)).sum() / max((res[:, k, 0] > 0).sum(), 1)),
                                   side_S_pos=float(((res[:, k, 3] > 0) & (res[:, k, 0] > 0) & (np.array([G.decode(i)[3] for i in ids]) == 0)).sum()
                                                    / max(((res[:, k, 0] > 0) & (np.array([G.decode(i)[3] for i in ids]) == 0)).sum(), 1)))
                           for k, q in enumerate(QS)}
    rec["pairs"] = {}
    for pool_lab, pm in (("all_simulated", np.ones(len(ids), bool)), ("random20000", sub20)):
        for sq, nq in PAIRS:
            rec["pairs"].setdefault(f"{sq}->{nq}", {})[pool_lab] = pair_report(ids, res, d1, sq, nq, pm)
    # 같은 분기 쌍의 전체 격자 결과(Q3→Q4, gates_sens.csv 상위 20)와 나란히
    gs = pd.read_csv(E.RESULTS / "gates_sens.csv")
    rec["full_grid_Q3_Q4_top20"] = {k: dict(conf_pos=int((d.conf_cum > 0).sum()), conf_cum_median=float(d.conf_cum.median()),
                                            all_pass=int(d.all_pass.sum()))
                                    for k, d in gs[gs.score_key.isin(["B50", "Bcum"])].groupby("score_key")}
    rec["gate_chance"] = gate_chance()
    json.dump(rec, open(VER / "verify2_procedure.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    df = pd.DataFrame({"id": ids, "in_random20000": sub20})
    for k, q in enumerate(QS):
        for c, nm in enumerate(cols):
            df[f"{q}_{nm}"] = res[:, k, c]
        df[f"{q}_delay1_cum"] = d1[:, k]
    df.to_csv(VER / "verify2_procedure_configs.csv", index=False, float_format="%.5g")
    print(json.dumps({k: rec[k] for k in ("configs_simulated", "vs_sample_Q3", "vs_sample_Q4", "quarter_base")}, default=float))


if __name__ == "__main__":
    main()
