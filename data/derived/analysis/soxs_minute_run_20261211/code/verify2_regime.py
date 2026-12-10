"""검증2 렌즈: 사후 민감도 9개 전체 통과 설정이 그냥 SOXS 추세에 대한 레버리지 베팅인가.

- 2025-01~2026-12 월별(달마다 새 순차) 수익 vs SOXS 월 수익, SOXX<EMA20 비율 상관
- 시장 노출 시간, 같은 보유 구간 SOXS 보유(노출 일치) vs 전략, 같은 길이 무작위 시점 보유 대조
- 월 플러스/마이너스, 최장 연속 손실 달, 2026 순차 MDD(청산 기준·보유 중 최저가 기준), 시작일 1/2·7/1·10/1
출력: verify/verify2_regime.json. 비용 본값 0%(0.1% 편도는 민감도 칸).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402
import finalists as F  # noqa: E402

OUT = E.ROOT / "verify" / "verify2_regime.json"
NS_MIN = E.NS_MIN
T = F.T

CFG = [("A100#8", 124249891), ("B50#3", 1271459), ("B50#4", 1281539), ("B50#5", 8099), ("B50#9", 31054499),
       ("B50#16", 269791219), ("B50#19", 32508707), ("Bcum#5", 1101475), ("Bcum#8", 1091393)]

M = E.load_1m("SOXS")
NS, O, H, L, C = M["ns"], M["o"], M["h"], M["l"], M["c"]
CL, BELOW = F.REG


def month_edges():
    out = []
    for y in (2025, 2026):
        for mo in range(1, 13):
            lo = T(f"{y}-{mo:02d}-01")
            hi = T(f"{y + (mo == 12)}-{mo % 12 + 1:02d}-01")
            lo = max(lo, T("2025-01-02"))
            hi = min(hi, E.END_NS)
            if lo < hi:
                out.append((f"{y}-{mo:02d}", lo, hi))
    return out


MONTHS = month_edges()


def soxs_hold(lo, hi):
    sel = np.flatnonzero((NS >= lo) & (NS < hi))
    return float(C[sel[-1]] / O[sel[0]] - 1) if len(sel) else np.nan


def below_share(lo, hi):
    k = np.flatnonzero((CL >= lo) & (CL < hi))
    if not len(k):
        return np.nan, np.nan
    same = float(BELOW[k].mean())
    prev = float(BELOW[np.maximum(k - 1, 0)].mean())   # 그날 맥락으로 쓰이는 값(전일 종가)
    return same, prev


def enrich(tr):
    """거래별: 진입·청산 봉, 노출 일치 보유 수익(청산 봉 종가/시가), 보유 시간, 보유 중 최저가 수익."""
    if len(tr) == 0:
        return tr.assign(j=[], xb=[], hold_c=[], hold_o=[], dur_ns=[], mae=[])
    j = np.searchsorted(NS, tr.entry_ns.to_numpy())
    xb = np.searchsorted(NS, tr.exit_ns.to_numpy())
    e = O[j]
    ret = tr.ret.to_numpy()
    kind = tr.kind.to_numpy()
    xp_strat = e * (1 + ret)
    # 목표·손절 청산 봉은 봉 안 체결이라 같은 분을 보유하면 그 봉 종가(또는 시가)로 나간다. 기한 청산은 원래 시장가.
    hold_c = np.where(kind == 0, xp_strat, C[xb]) / e - 1
    hold_o = np.where(kind == 0, xp_strat, np.where(xb > j, O[xb], e)) / e - 1
    mae = np.array([L[a:b + 1].min() / O[a] - 1 for a, b in zip(j, xb)])
    dur = NS[xb] + NS_MIN - NS[j]
    return tr.assign(j=j, xb=xb, hold_c=hold_c, hold_o=hold_o, dur_ns=dur, mae=mae)


def cum(r):
    r = np.asarray(r, float)
    return float(np.prod(1 + r) - 1) if len(r) else 0.0


def mdd_closed(r):
    eq = np.r_[1.0, np.cumprod(1 + np.asarray(r, float))]
    pk = np.maximum.accumulate(eq)
    return float((eq / pk - 1).min())


def mdd_mtm(r, mae):
    """청산 기준 곡선에 거래 중 최저가(손절 없음이라 중요)를 더한 최대 낙폭."""
    r, mae = np.asarray(r, float), np.asarray(mae, float)
    eq, pk, worst = 1.0, 1.0, 0.0
    for a, b in zip(r, mae):
        worst = min(worst, eq * (1 + b) / pk - 1)
        eq *= 1 + a
        pk = max(pk, eq)
        worst = min(worst, eq / pk - 1)
    return float(worst)


_POOL = {}


def rand_duration_null(tr, lo, hi, draws=500, seed=0):
    """같은 (월 × 한국 시각 1시간) 칸의 무작위 진입, 같은 보유 시간만큼 SOXS 보유(청산 규칙 없음) → 누적 draws개."""
    if len(tr) == 0:
        return np.zeros(draws)
    key = (lo, hi)
    if key not in _POOL:
        elig = np.flatnonzero(M["window"] & M["enter"] & (NS >= lo) & (NS < min(hi, E.END_NS)))
        cell = M["month"][elig] * 24 + M["khour"][elig]
        order = np.argsort(cell, kind="stable")
        _POOL[key] = (elig[order], cell[order])
    el, cs = _POOL[key]
    want = M["month"][tr.j.to_numpy()] * 24 + M["khour"][tr.j.to_numpy()]
    a = np.searchsorted(cs, want, "left")
    b = np.searchsorted(cs, want, "right")
    ok = b > a
    a, b, dur = a[ok], b[ok], tr.dur_ns.to_numpy()[ok]
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for d in range(draws):
        q = el[a + (rng.random(len(a)) * (b - a)).astype(np.int64)]
        tend = NS[q] + dur - NS_MIN
        x = np.maximum(np.searchsorted(NS, tend, "right") - 1, q)
        out[d] = np.prod(C[x] / O[q])
    return out - 1


def longest_neg(signs):
    best = cur = 0
    for s in signs:
        cur = cur + 1 if s < 0 else 0
        best = max(best, cur)
    return best


def corr(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return dict(pearson=None, spearman=None, n=int(ok.sum()))
    return dict(pearson=float(np.corrcoef(x[ok], y[ok])[0, 1]),
                spearman=float(pd.Series(x[ok]).rank().corr(pd.Series(y[ok]).rank())), n=int(ok.sum()))


def window_block(sp, lo, hi, seed):
    tr = enrich(F.sim(sp, lo=lo, hi=hi))
    r = tr.ret.to_numpy() if len(tr) else np.array([])
    soxs = soxs_hold(lo, hi)
    tot_log = np.log1p(soxs)
    in_log = float(np.log1p(tr.hold_c).sum()) if len(tr) else 0.0
    sel = (NS >= lo) & (NS < hi)
    nbar = int(sel.sum())
    inbar = int((tr.xb - tr.j + 1).sum()) if len(tr) else 0
    null = rand_duration_null(tr, lo, hi, seed=seed)
    sc = cum(r)
    tp = tr.kind.to_numpy() == 1 if len(tr) else np.array([], bool)
    return dict(
        n=int(len(tr)), strat_cum=sc, strat_mean=float(r.mean()) if len(r) else None,
        hold_same_minutes_cum_barclose=cum(tr.hold_c) if len(tr) else 0.0,
        hold_same_minutes_cum_baropen=cum(tr.hold_o) if len(tr) else 0.0,
        strat_minus_hold_mean_per_trade_barclose=float((tr.ret - tr.hold_c).mean()) if len(tr) else None,
        tp_trades=int(tp.sum()),
        tp_exit_bar_close_above_tp_share=float((tr.hold_c[tp] >= tr.ret[tp]).mean()) if tp.any() else None,
        time_in_market_calendar=float(tr.dur_ns.sum() / (hi - lo)) if len(tr) else 0.0,
        time_in_market_soxs_bars=float(inbar / nbar) if nbar else None,
        median_hold_min=float(np.median(tr.dur_ns) / NS_MIN) if len(tr) else None,
        soxs_hold_window=soxs,
        soxs_return_in_position=float(np.expm1(in_log)), soxs_return_out_of_position=float(np.expm1(tot_log - in_log)),
        rand_same_duration_hold_median=float(np.median(null)), rand_same_duration_hold_p10_p90=[float(np.percentile(null, 10)), float(np.percentile(null, 90))],
        strat_pct_vs_rand_same_duration=float((null < sc).mean() * 100 + (null == sc).mean() * 50),
        mdd_closed=mdd_closed(r) if len(r) else 0.0, mdd_mtm=mdd_mtm(r, tr.mae) if len(r) else 0.0,
        worst_trade=float(r.min()) if len(r) else None, worst_mae=float(tr.mae.min()) if len(tr) else None,
        cum_cost01=cum(r - 0.002) if len(r) else 0.0), tr


def main():
    res = dict(note="verify2 regime lens. 비용 본값 0%. 월별은 달마다 새 순차(방아쇠가 그 달 안). 노출 일치 보유 = 같은 진입 봉 시가→같은 청산(목표·손절은 청산 봉 종가 또는 시가, 기한은 같은 가격). "
                    "무작위 같은 길이 보유 = 같은 (월×한국 1시간) 칸 무작위 진입 후 같은 시간 SOXS 보유 500벌.",
               months=[m[0] for m in MONTHS], soxs_month={}, below_share_same={}, below_share_prevclose={}, configs={})
    soxs_m = np.array([soxs_hold(lo, hi) for _, lo, hi in MONTHS])
    bs = [below_share(lo, hi) for _, lo, hi in MONTHS]
    for (k, _, _), s, (b0, b1) in zip(MONTHS, soxs_m, bs):
        res["soxs_month"][k], res["below_share_same"][k], res["below_share_prevclose"][k] = float(s), b0, b1
    below_prev = np.array([b[1] for b in bs])
    is26 = np.array([k.startswith("2026") for k, _, _ in MONTHS])
    allm = []
    for ci, (name, cid) in enumerate(CFG):
        sp = F.spec_from_id(cid)
        mret, mn, mexp, mhold = [], [], [], []
        for k, lo, hi in MONTHS:
            tr = enrich(F.sim(sp, lo=lo, hi=hi))
            mret.append(cum(tr.ret) if len(tr) else 0.0)
            mn.append(int(len(tr)))
            mexp.append(float(tr.dur_ns.sum() / (hi - lo)) if len(tr) else 0.0)
            mhold.append(cum(tr.hold_c) if len(tr) else 0.0)
        mret, mn, mexp = np.array(mret), np.array(mn), np.array(mexp)
        traded = mn > 0
        sign = np.where(~traded, 0, np.sign(mret)).astype(int)
        lr = np.log1p(mret)
        ls = np.log1p(soxs_m)
        beta = np.polyfit(ls, lr, 1) if len(ls) > 2 else [np.nan, np.nan]
        r2 = corr(ls, lr)["pearson"] ** 2
        expo_model = mexp * ls       # 노출 비율 × SOXS 월 로그 수익(수동 노출 모형)
        cfg = dict(spec=F.describe(sp), id=cid,
                   monthly=dict(ret={k: float(v) for (k, _, _), v in zip(MONTHS, mret)},
                                n={k: int(v) for (k, _, _), v in zip(MONTHS, mn)},
                                time_in_market={k: float(v) for (k, _, _), v in zip(MONTHS, mexp)},
                                hold_same_minutes={k: float(v) for (k, _, _), v in zip(MONTHS, mhold)}),
                   corr_vs_soxs_month=dict(all=corr(mret, soxs_m), y2026=corr(mret[is26], soxs_m[is26]), y2025=corr(mret[~is26], soxs_m[~is26])),
                   corr_vs_below_share_prevclose=dict(all=corr(mret, below_prev), y2026=corr(mret[is26], below_prev[is26]), y2025=corr(mret[~is26], below_prev[~is26])),
                   corr_vs_exposure_x_soxs=corr(lr, expo_model),
                   beta_log_vs_soxs_log=dict(beta=float(beta[0]), alpha_month=float(beta[1]), r2=float(r2)),
                   months_pos=int((sign > 0).sum()), months_neg=int((sign < 0).sum()), months_no_trade=int((sign == 0).sum()),
                   months_pos_2026=int((sign[is26] > 0).sum()), months_neg_2026=int((sign[is26] < 0).sum()),
                   sign_string="".join({1: "+", -1: "-", 0: "0"}[s] for s in sign),
                   longest_neg_streak_strict=longest_neg(sign), longest_neg_streak_skip_no_trade=longest_neg(sign[sign != 0]),
                   windows={}, start_dates={})
        allm.append(mret)
        for wi, w in enumerate(("Y", "H1", "Q3", "Q4", "Y25")):
            lo, hi = F.W[w]
            blk, _ = window_block(sp, lo, hi, seed=1000 * ci + wi)
            cfg["windows"][w] = blk
        for sd in ("2026-01-02", "2026-07-01", "2026-10-01"):
            lo, hi = T(sd), E.END_NS
            tr = enrich(F.sim(sp, lo=lo, hi=hi))
            r = tr.ret.to_numpy()
            sub = [(k, v) for (k, a, _), v in zip(MONTHS, mret) if a >= lo]
            cfg["start_dates"][sd] = dict(n=int(len(r)), cum=cum(r), cum_cost01=cum(r - 0.002), mdd_closed=mdd_closed(r),
                                          mdd_mtm=mdd_mtm(r, tr.mae) if len(r) else 0.0, soxs_hold=soxs_hold(lo, hi),
                                          months_pos=int(sum(v > 0 for _, v in sub)), months_neg=int(sum(v < 0 for _, v in sub)))
        res["configs"][name] = cfg
        print(name, cfg["spec"], "corrSOXS", round(cfg["corr_vs_soxs_month"]["all"]["pearson"], 2),
              "pos/neg", cfg["months_pos"], cfg["months_neg"], cfg["sign_string"], flush=True)
    A = np.array(allm)
    eqw = A.mean(0)
    res["equal_weight_9"] = dict(monthly={k: float(v) for (k, _, _), v in zip(MONTHS, eqw)},
                                 corr_vs_soxs_month=corr(eqw, soxs_m), corr_vs_below_share_prevclose=corr(eqw, below_prev),
                                 pairwise_monthly_corr_median=float(np.median(np.corrcoef(A)[np.triu_indices(len(A), 1)])))
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    main()
