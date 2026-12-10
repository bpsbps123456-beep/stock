"""통계 반박 검증(verify_stats*) 공용: 단일 청산 순차 시뮬레이터와 사용자 정의 RISE 원자.

엔진(engine.py)의 정의를 그대로 따른다: 진입 = 방아쇠 봉 마감 뒤 첫 1분봉 시가(entry_index),
목표 = 고가 >= 진입가*(1+tp)*1.0002면 tp, 손절 먼저, 기한 = min(진입+H분, 한국 24시) 전 마지막 봉 종가.
112개 청산 표를 만들지 않아 메모리가 작다.
"""
import zlib

import numba as nb
import numpy as np
import pandas as pd

import engine as E

T = lambda s: pd.Timestamp(s, tz=E.ET).value
W = {"Y": (T("2026-01-02"), E.END_NS), "H1": (T("2026-01-02"), T("2026-07-01")), "H2": (T("2026-07-01"), E.END_NS),
     "Q3": (T("2026-07-01"), T("2026-10-01")), "Q4": (T("2026-10-01"), E.END_NS),
     "Y25": (T("2025-01-02"), T("2026-01-01")), "BEAR25": (T("2025-01-22"), T("2025-04-09"))}
ALL = (T("2025-01-02"), E.END_NS)


def rise_events(tf, N, r, direction, off=0):
    """SOXS tf분봉 종가가 N봉 전 대비 -r 이하(d)/+r 이상(u)/둘 중 하나(a, 각 방향 사건의 합집합)가 되는 봉 마감 시각."""
    b = E.tf_bars(tf, off)
    pos = E._seg_pos(b["start"], E.GAP_NS)
    c = b["c"]
    ch = np.full(len(c), np.nan)
    ch[N:] = c[N:] / c[:-N] - 1
    ok = pos >= N
    out = np.zeros(len(c), bool)
    for d in (("u", "d") if direction == "a" else (direction,)):
        s = ok & ((ch >= r) if d == "u" else (ch <= -r))
        prev = np.zeros_like(s)
        prev[1:] = s[:-1]
        prev[pos == 0] = False
        out |= s & ~prev
    return b["end"][out]


def entries_for(t, sym="SOXS", delay=0, lo=ALL[0], hi=ALL[1]):
    m = E.load_1m(sym)
    t = t[(t >= lo) & (t < hi)]
    j = E.entry_index(m, t, delay)
    return j[j >= 0].astype(np.int64)


def deadline_idx(m, j, dl):
    """dl: 정수(분) = min(진입+분, 한국 24시), 'KEND' = 한국 24시."""
    t0 = m["ns"][j]
    kend = m["kend"][j]
    dt = kend if dl == "KEND" else np.minimum(t0 + int(dl) * E.NS_MIN, kend)
    L = np.searchsorted(m["ns"], dt, "left") - 1
    return np.maximum(L, j).astype(np.int64)


@nb.njit(cache=True)
def _seq_sim(j, L, o, h, lo, c, tp, sl, touch):
    n = len(j)
    ret = np.empty(n)
    xb = np.empty(n, np.int64)
    kd = np.empty(n, np.int8)
    took = np.empty(n, np.int64)
    m, free = 0, -1
    for p in range(n):
        jj = j[p]
        if jj <= free:
            continue
        e = o[jj]
        tgt = e * (1 + tp) * touch
        stop = e * (1 - sl)
        r, x, k = c[L[p]] / e - 1, L[p], 0
        for q in range(jj, L[p] + 1):
            if sl > 0 and lo[q] <= stop:
                r, x, k = min(o[q], stop) / e - 1, q, 2
                break
            if h[q] >= tgt:
                r, x, k = tp, q, 1
                break
        ret[m], xb[m], kd[m], took[m] = r, x, k, jj
        m += 1
        free = x
    return took[:m], xb[:m], ret[:m], kd[:m]


def seq_sim(j, sym="SOXS", tp=0.025, sl=0.0, dl=60):
    """정렬된 진입 봉 → 순차 거래 DataFrame(entry_ns, exit_ns, ret, kind)."""
    m = E.load_1m(sym)
    j = np.sort(np.asarray(j, np.int64))
    if len(j) == 0:
        return pd.DataFrame(columns=["entry_ns", "exit_ns", "ret", "kind", "j"])
    L = deadline_idx(m, j, dl)
    took, xb, r, k = _seq_sim(j, L, m["o"], m["h"], m["l"], m["c"], tp, sl, E.TOUCH)
    return pd.DataFrame({"entry_ns": m["ns"][took], "exit_ns": m["ns"][xb], "ret": r, "kind": k, "j": took})


def win(tr, key):
    lo, hi = W[key]
    return tr.loc[(tr.entry_ns >= lo) & (tr.entry_ns < hi)]


def st(r):
    s = E.stats(np.asarray(r, float))
    return {k: (float(v) if v == v else None) for k, v in s.items()}


def kst_day(ns):
    return pd.to_datetime(np.asarray(ns), utc=True).tz_convert(E.KST).strftime("%Y-%m-%d").to_numpy()


def day_boot(ret, day, reps=10000, seed=1):
    """날짜(한국 날짜) 묶음 부트스트랩: 날짜를 복원 추출해 거래당 평균(합/수)과 복리 누적의 95% 구간."""
    ret = np.asarray(ret, float)
    if len(ret) < 2:
        return None
    u, inv = np.unique(day, return_inverse=True)
    S = np.bincount(inv, weights=ret)
    N = np.bincount(inv).astype(float)
    LG = np.bincount(inv, weights=np.log1p(ret))
    rng = np.random.default_rng(seed)
    D = len(u)
    means = np.empty(reps)
    cums = np.empty(reps)
    for b in range(0, reps, 1000):
        k = min(1000, reps - b)
        idx = rng.integers(0, D, (k, D))
        means[b:b + k] = S[idx].sum(1) / N[idx].sum(1)
        cums[b:b + k] = np.expm1(LG[idx].sum(1))
    # 거래 단위(묶음 무시) 부트스트랩: 비교용
    idx = rng.integers(0, len(ret), (2000, len(ret)))
    tm = ret[idx].mean(1)
    return dict(n=int(len(ret)), days=int(D), mean=float(ret.mean()), mean_ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                p_mean_le0=float((means <= 0).mean()), cum=float(np.expm1(np.log1p(ret).sum())),
                cum_ci95=[float(np.percentile(cums, 2.5)), float(np.percentile(cums, 97.5))],
                iid_mean_ci95=[float(np.percentile(tm, 2.5)), float(np.percentile(tm, 97.5))],
                max_trades_one_day=int(N.max()))


def cell_null(strat_j, pool_j, sym="SOXS", tp=0.025, sl=0.0, dl=60, draws=200, seed_key="x"):
    """finalists.rand_null과 같은 방식(같은 (ET 달 × 한국 시) 칸별 원사건 수만큼 풀에서 복원 추출 → 같은 청산 순차).
    풀 칸이 비면 같은 달 풀 전체에서 뽑는다(원본은 그 몫을 버린다) — 그 수를 따로 센다."""
    m = E.load_1m(sym)
    cellf = lambda j: m["month"][j] * 24 + m["khour"][j]
    pool_j = np.unique(pool_j)
    pc = cellf(pool_j)
    order = np.argsort(pc, kind="stable")
    cs = pc[order]
    pm = m["month"][pool_j]
    want = cellf(strat_j)
    uc, cnt = np.unique(want, return_counts=True)
    rng = np.random.default_rng(zlib.crc32(seed_key.encode()))
    cums, means, ns = np.empty(draws), np.empty(draws), np.empty(draws)
    fallback = 0
    for d in range(draws):
        picks = []
        for cc, n in zip(uc, cnt):
            a, b = np.searchsorted(cs, cc, "left"), np.searchsorted(cs, cc, "right")
            if b > a:
                picks.append(pool_j[order[a + rng.integers(0, b - a, n)]])
            else:
                same = np.flatnonzero(pm == cc // 24)
                if len(same):
                    picks.append(pool_j[same[rng.integers(0, len(same), n)]])
                    if d == 0:
                        fallback += n
        q = np.sort(np.concatenate(picks)) if picks else np.empty(0, np.int64)
        tr = seq_sim(q, sym, tp, sl, dl)
        r = tr["ret"].to_numpy(float)
        cums[d] = np.expm1(np.log1p(r).sum()) if len(r) else 0.0
        means[d] = r.mean() if len(r) else np.nan
        ns[d] = len(r)
    return cums, means, ns, fallback


def pct(x, null):
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    return float((null < x).mean() * 100 + (null == x).mean() * 50)
