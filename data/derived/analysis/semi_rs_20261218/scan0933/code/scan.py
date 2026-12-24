"""23:33 스캔 — 주 계산(BRIEF.md). 가격 판은 ../../exit/code/run.py의 Px를 쓴다.
출력: ../results/daily.csv(모양|익절|손절|매도시각별 하루 수익), daily_ew.csv, picks.csv, summary.json. 실행: py -W ignore scan.py (약 30초)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "exit", "code"))
import run as M  # noqa: E402
from gbrc import overfit  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "results")
TPS, SLS, STOPS = (None, .01, .02, .03, .05), (None, .02), ("2400", "CLOSE", "NEXT")
SHAPES = ["S1", "S2", "S3", "S4", "S5", "S6"]
LABEL = {"S1": "시가 대비", "S2": "전일 대비", "S3": "깨끗한 상승", "S4": "거래량 급증", "S5": "프리장 고점 돌파", "S6": "가속+모양", "S3x": "깨끗+첫봉 양봉", "S0": "대조(내린 순)"}
EXTRA = ["S3x", "S0"]   # 설명용. 180개 묶음·판정·전방 확인에서 뺀다
WINS = {k: v for k, v in M.WINS.items() if k != "live3"}
ND = 2000


def rules():
    return [(tp, sl, st) for tp in TPS for sl in SLS for st in STOPS]


def rname(r):
    tp, sl, st = r
    return f"TP{int(tp*100) if tp else 0}|SL{int(sl*100) if sl else 0}|{st}"


def outcomes(p, d, M_, k_ent):
    """세션 d, 종목 M_의 규칙별 수익 [종목, 규칙]과 익절 여부. k_ent: 산 가격 = 1분 칸 k_ent의 종가, 따라가기는 k_ent+1부터."""
    ent = p.C1[M_, d, k_ent]
    n5 = (p.close_min[d] - 570) // 5
    O = np.hstack([p.o1[M_, d, k_ent + 1:35], p.o5[M_, d, 66 + 7:66 + n5]])
    H = np.hstack([p.h1[M_, d, k_ent + 1:35], p.h5[M_, d, 66 + 7:66 + n5]])
    L = np.hstack([p.l1[M_, d, k_ent + 1:35], p.l5[M_, d, 66 + 7:66 + n5]])
    n10 = 30 - (k_ent + 1)                       # 10:00 전에 끝나는 1분봉 수
    H, L = np.where(np.isfinite(H), H, -np.inf), np.where(np.isfinite(L), L, np.inf)
    end = {"2400": (n10, p.C1[M_, d, 29]), "CLOSE": (H.shape[1], p.R5[M_, d, n5 - 1]), "NEXT": (H.shape[1], p.O[M_, d + 1])}
    out, tpf = [], []
    for tp, sl, st in rules():
        n, last = end[st]
        big = 10 ** 6
        ht = H[:, :n] >= (ent * (1 + tp))[:, None] if tp else np.zeros((len(M_), n), bool)
        hs = L[:, :n] <= (ent * (1 - sl))[:, None] if sl else np.zeros((len(M_), n), bool)
        it = np.where(ht.any(1), ht.argmax(1), big)
        is_ = np.where(hs.any(1), hs.argmax(1), big)
        px = np.where(np.isfinite(last), last, p.R5[M_, d, n5 - 1])
        px = np.where(it < big, ent * (1 + tp) if tp else px, px)
        if sl:
            o = O[np.arange(len(M_)), np.minimum(is_, O.shape[1] - 1)]
            px = np.where(is_ <= it, np.where(is_ < big, np.fmin(ent * (1 - sl), o), px), px)
        out.append(px / ent - 1)
        tpf.append((it < big) & (it < is_))
    return np.array(out).T, np.array(tpf).T


def shapes(p, d, M_, rank10, rv):
    """09:33까지 자료로 만든 모양 점수: {모양: 순위 순 M_ 안 번호 목록}."""
    c = p.C1[M_, d, :3]
    o = p.O[M_, d]
    hi, lo = np.nanmax(p.h1[M_, d, :3], 1), np.nanmin(p.l1[M_, d, :3], 1)
    r0 = c[:, 2] / o - 1
    prev = p.reg_close[M_, d - 1]
    r1 = c[:, 2] / prev - 1
    pre = p.h5[M_, d, :66]
    pmh = np.where(np.isfinite(pre).any(1), np.nanmax(np.where(np.isfinite(pre), pre, -np.inf), 1), np.nan)
    # BRIEF 문구: 종가 3개가 계속 높아지고 위쪽 20% 안. 1차 계산은 '첫 봉 종가 > 시가'를 더 넣어 BRIEF와 달랐다(독립 재계산이 찾음) → 설명용 S3x로만 남김
    clean = (c[:, 1] > c[:, 0]) & (c[:, 2] > c[:, 1]) & ((c[:, 2] - lo) >= .8 * (hi - lo))
    in10 = np.isin(M_, rank10)

    def top(score, ok):
        ok = ok & np.isfinite(score)
        ix = np.where(ok)[0]
        return ix[np.lexsort((M_[ix], -score[ix]))][:3]
    t = np.ones(len(M_), bool)
    return {"S1": top(r0, t), "S2": top(r1, t), "S3": top(r0, clean), "S3x": top(r0, clean & (c[:, 0] > o)), "S4": top(rv[M_], r0 > 0), "S5": top(r0, (c[:, 2] > pmh) & (r0 > 0)),
            "S6": top(r0, in10), "S0": top(-r0, t)}, r0


def main():
    p = M.Px()
    p.reg_close = p.reg(960)
    mem = json.load(open(os.path.join(M.RES, "members_h2.json"), encoding="utf-8"))
    base = pd.read_csv(os.path.join(M.RES, "daily.csv"), index_col=0)
    # 첫 3분 거래량: 6월(준비) + 7월부터
    j = pd.read_parquet(os.path.join(M.CACHE, "bars1m_open_june.parquet"))
    b = pd.read_parquet(os.path.join(M.CACHE, "bars1m_open.parquet"), columns=["symbol", "t", "v"])
    v = pd.concat([j[["symbol", "t", "v"]], b], ignore_index=True)
    tt = v.t.dt.tz_convert("America/New_York")
    v = v[(tt.dt.hour * 60 + tt.dt.minute) < 573].assign(d=tt.dt.strftime("%Y-%m-%d"))
    pv = v.pivot_table(index="d", columns="symbol", values="v", aggfunc="sum").sort_index().reindex(columns=p.sym)
    rel = (pv / pv.shift(1).rolling(14, min_periods=5).mean())
    ent = sorted((x["entry"], x) for x in mem.values() if x["entry"] <= "2026-12-22")
    ent = [(e, x) for e, x in ent]
    RL = rules()
    names = [rname(r) for r in RL]
    rng = np.random.default_rng(M.SEED)
    rows, ews, pk = {}, {}, []
    alt = {kk: {} for kk in (2, 4)}
    altew = {kk: {} for kk in (2, 4)}
    rnd = []
    tpavg = {st: [i for i, r in enumerate(RL) if r[0] and not r[1] and r[2] == st] for st in STOPS}
    for e, x in ent:
        d = p.di[e]
        M_ = np.array([p.si[s] for s in x["members"] if s in p.si])
        M_ = M_[np.isfinite(p.O[M_, d]) & np.isfinite(p.C1[M_, d, 3])]
        r10 = [p.si[s] for s in x["ranking"]]
        sh, r0 = shapes(p, d, M_, r10, rel.loc[e].to_numpy())
        X, T = outcomes(p, d, M_, 3)
        assert np.isfinite(X).all(), e
        ews[e] = dict(zip(names, X.mean(0)))
        row = {}
        for s, ix in sh.items():
            z = X[ix].sum(0) / 3 if len(ix) else np.zeros(len(RL))
            row.update({f"{s}|{n}": a for n, a in zip(names, z)})
            for q, i in enumerate(ix, 1):
                pk.append({"entry": e, "shape": s, "rank": q, "ticker": p.sym[M_[i]], "r0933": r0[i], "px": p.C1[M_[i], d, 3],
                           **{n: X[i, a] for a, n in enumerate(names) if "SL0" in n}, **{n + "|hit": T[i, a] for a, n in enumerate(names) if "SL0" in n}})
        rows[e] = row
        G = np.stack([X[:, tpavg[st]].mean(1) for st in STOPS], 1)
        dr = np.argsort(rng.random((ND, len(M_))), 1)[:, :3]
        rnd.append(G[dr].mean(1))
        for kk in alt:
            X2, _ = outcomes(p, d, M_, kk)
            alt[kk][e] = {f"{s}|{n}": a for s, ix in sh.items() for n, a in zip(names, X2[ix].sum(0) / 3 if len(ix) else np.zeros(len(RL)))}
            altew[kk][e] = dict(zip(names, X2.mean(0)))
    R, W = pd.DataFrame(rows).T, pd.DataFrame(ews).T
    R.to_csv(os.path.join(RES, "daily.csv"), float_format="%.8f")
    W.to_csv(os.path.join(RES, "daily_ew.csv"), float_format="%.8f")
    P = pd.DataFrame(pk)
    P.to_csv(os.path.join(RES, "picks.csv"), index=False, float_format="%.6f")
    rnd = np.array(rnd)   # [날, 추첨, 매도시각]
    tab = base.loc[R.index, M.BASE]
    S = {"blocks": {}, "settings": {}, "judge": {}}
    dates = R.index

    def block(df, s, st):
        cs = [f"{s}|{names[i]}" if s else names[i] for i in tpavg[st]]
        return df[cs].mean(axis=1)
    for s in SHAPES + EXTRA:
        for st in STOPS:
            x, w = block(R, s, st), block(W, None, st)
            o = {}
            for nm, (a, b_) in WINS.items():
                q, u, tb = x.loc[a:b_].to_numpy(), w.loc[a:b_].to_numpy(), tab.loc[a:b_].to_numpy()
                od = np.argsort(-(np.log1p(q) - np.log1p(u)))
                sel = (dates >= a) & (dates <= b_)
                rc = np.prod(1 + rnd[sel][:, :, STOPS.index(st)], 0) - 1
                ex = lambda drop: (M.cum(np.delete(q, od[:drop])) - M.cum(np.delete(u, od[:drop]))) * 100
                g = P[(P["shape"] == s) & (P.entry >= a) & (P.entry <= b_)]
                per = g[[names[i] for i in tpavg[st]]].to_numpy().ravel()
                o[nm] = {"cum": M.cum(q), "ew": M.cum(u), "excess_pp": ex(0), "excess_wo1": ex(1), "excess_wo3": ex(3), "nw_t": M.nw_t(q - u),
                         "tab": M.cum(tb), "rnd_pct": float((rc < M.cum(q)).mean() * 100), "sd": float(q.std(ddof=1)), "mdd": M.mdd(q),
                         "win": float((per > 0).mean()), "avg_win": float(per[per > 0].mean()), "avg_loss": float(per[per <= 0].mean()), "n_pick": int(len(g)),
                         "cum_s10": M.cum(q - .002), "cum_s25": M.cum(q - .005)}
                for kk, tag in ((2, "buy0933"), (4, "buy0935")):
                    A, B = pd.DataFrame(alt[kk]).T, pd.DataFrame(altew[kk]).T
                    o[nm][tag] = M.cum(block(A, s, st).loc[a:b_])
                    o[nm][tag + "_ew"] = M.cum(block(B, None, st).loc[a:b_])
            S["blocks"][f"{s}|{st}"] = o
            c = {"1": all(o[k]["cum"] > 0 and o[k]["excess_pp"] > 0 for k in ("H2", "N2")), "2": all(o[k]["excess_pp"] > 0 for k in ("Q3", "Q4")),
                 "3": o["H2"]["excess_wo3"] > 0, "4": o["N2"]["excess_wo1"] > 0, "5": o["H2"]["rnd_pct"] >= 95,
                 "6": all(o[k]["cum"] > o[k]["tab"] for k in ("H2", "N2"))}
            S["judge"][f"{s}|{st}"] = {**{k: bool(v_) for k, v_ in c.items()}, "n_pass": int(sum(c.values())), "judged": s not in EXTRA and st != "CLOSE"}
    cols = [c for c in R.columns if c.split("|")[0] in SHAPES]
    for c in R.columns:
        S["settings"][c] = {k: {"cum": M.cum(R.loc[a:b_, c]), "ew": M.cum(W.loc[a:b_, c.split("|", 1)[1]])} for k, (a, b_) in WINS.items()}
    q3 = {c: S["settings"][c]["Q3"]["cum"] for c in cols}
    best = max(q3, key=q3.get)
    q4 = {c: S["settings"][c]["Q4"]["cum"] for c in cols}
    S["forward"] = {"q3_best": best, "q3": q3[best], "q4": q4[best], "q4_rank": int(1 + sum(v_ > q4[best] for v_ in q4.values())), "pool": len(cols),
                    "q4_tab": M.cum(tab.loc[WINS["Q4"][0]:]), "q4_ew_same": S["settings"][best]["Q4"]["ew"]}
    lg = np.log1p(R[cols])
    for L_ in (21, 42, 63):
        tr = lg.rolling(L_).sum().shift(2)
        ok = tr.notna().all(axis=1)
        ch = tr[ok].idxmax(axis=1)
        rr = pd.Series([R.at[e, c] for e, c in ch.items()], index=ch.index)
        for k in ("H2", "N2", "Q4"):
            a, b_ = WINS[k]
            z = rr.loc[a:b_]
            S["forward"][f"move{L_}_{k}"] = {"n": len(z), "cum": M.cum(z), "tab": M.cum(tab.loc[z.index])}
    H = R.loc[WINS["H2"][0]:WINS["H2"][1], cols]
    bi = int(np.argmax([M.cum(H[c]) for c in cols]))
    S["overfit"] = {"best": cols[bi], "cum": M.cum(H[cols[bi]]), "line": overfit.report_line(H.to_numpy(), bi, 8)}
    json.dump(S, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    f = lambda z: f"{z*100:+.1f}"
    for k, o in S["blocks"].items():
        s, st = k.split("|")
        print(f"{LABEL[s]:<10}{st:<6}", " ".join(f"{w}: {f(o[w]['cum'])} ew{f(o[w]['ew'])} t{o[w]['nw_t']} r{o[w]['rnd_pct']:.0f} |" for w in ("H2", "N2", "Q3", "Q4")),
              f"승률 {o['H2']['win']:.0%} +{o['H2']['avg_win']*100:.1f}/{o['H2']['avg_loss']*100:.1f} n{o['H2']['n_pick']} 0933 {f(o['H2']['buy0933'])} 0935 {f(o['H2']['buy0935'])}", S["judge"][k]["n_pass"])
    print("탭", {k: f(M.cum(tab.loc[a:b_])) for k, (a, b_) in WINS.items()})
    print(json.dumps(S["forward"], ensure_ascii=False))
    print(S["overfit"])


if __name__ == "__main__":
    main()
