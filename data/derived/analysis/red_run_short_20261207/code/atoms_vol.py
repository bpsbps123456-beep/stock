"""연속 음봉 숏 — 거래량 계열 필터 원자(2026-12-07, 계열 'vol').

24시간 세션은 야간 거래량이 아주 작으므로 거래량은 '같은 시각대(봉 시작 시각) 직전 20세션 평균 대비 상대 거래량'(rv)으로 잰다.
시각대 평균은 같은 시각대의 앞선 봉만 쓴다(shift(1) 로 그 봉 자신 제외, 최소 10세션). BTC 는 UTC 시작 분을 시각대로 쓴다.
모든 값은 마지막 완성 봉 i_feat 이하(일봉은 asof)만 쓴다. 캐시 열쇠에 엔진의 자료 잘라내기 시각을 넣어 미래정보 점검을 속이지 않는다.

실행: py atoms_vol.py  → 미래정보 점검 4경우, 선별(S.CORE), lift, 선택편향 표를 results/ 에 쓴다.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 여러 에이전트 동시 실행 시 BLAS 스레드 과다 → 선별 100배 느려짐
    os.environ.setdefault(_v, "1")
from functools import lru_cache  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time

import numpy as np
import pandas as pd

import engine as E
import scan as S

SLOT_N, SLOT_MIN = 20, 10


def _slot(sym, start):
    if sym in E.CRYPTO:
        return ((start % E.NS_DAY) // E.NS_MIN).astype(np.int64)
    loc = pd.DatetimeIndex(start, tz="UTC").tz_convert(E.ET)
    return (loc.hour * 60 + loc.minute).to_numpy(np.int64)


def _slot_rel(x, slot):
    """x / (같은 시각대 앞선 SLOT_N 개 평균). 0 평균은 NaN."""
    s = pd.Series(x, dtype=float)
    base = s.groupby(slot).transform(lambda q: q.shift(1).rolling(SLOT_N, min_periods=SLOT_MIN).mean())
    base = base.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(base > 0, x / base, np.nan)


@lru_cache(None)
def _feat(sym, size, mode, trunc):
    """봉 단위 거래량 특징(trunc 는 캐시 열쇠용)."""
    b = E.bars(sym, size, mode)
    st = b["start"].to_numpy()
    v = b["volume"].to_numpy(float)
    n = b["trades"].to_numpy(float)
    slot = _slot(sym, st)
    rv = _slot_rel(v, slot)
    rt = _slot_rel(n, slot)
    with np.errstate(divide="ignore", invalid="ignore"):
        ats = np.where(n > 0, v / n, np.nan)
    rats = _slot_rel(np.nan_to_num(ats, nan=0.0), slot)
    rats = np.where(np.isnan(ats), np.nan, rats)
    # 세션 누적 거래량(세션 = 주식 sd, BTC UTC 날짜) vs 같은 시각대 누적 평균
    sess = (st // E.NS_DAY) if sym in E.CRYPTO else b["sd"].to_numpy()
    cumv = pd.Series(v).groupby(sess).cumsum().to_numpy()
    srv = _slot_rel(cumv, slot)
    # 세션 VWAP(대표가 (h+l+c)/3)
    tp = (b["high"].to_numpy() + b["low"].to_numpy() + b["close"].to_numpy()) / 3
    cpv = pd.Series(tp * v).groupby(sess).cumsum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = np.where(cumv > 0, cpv / cumv, np.nan)
    return {"rv": rv, "rt": rt, "rats": rats, "srv": srv, "vwap": vwap, "end": b["end"].to_numpy()}


def feat(sym, size, mode):
    return _feat(sym, size, mode, E._TRUNC["ns"])


@lru_cache(None)
def _daily_rel(sym, trunc):
    d = E.daily(sym)
    v = d["volume"].to_numpy(float)
    base = pd.Series(v).shift(1).rolling(20, min_periods=10).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(base > 0, v / base, np.nan)


def atoms(ctx):
    f = feat(ctx.src, ctx.size, ctx.mode)
    rv, rt, rats = f["rv"], f["rt"], f["rats"]
    nb = len(rv)
    i = ctx.i
    rs = ctx.run_start()
    L = i - rs + 1                       # 완성 음봉 수(close: k, break: k−1)
    red = E.red_mask(ctx.b, ctx.red)

    def at(a, j):
        j = np.asarray(j)
        return np.where(j >= 0, np.asarray(a, float)[np.clip(j, 0, nb - 1)], np.nan)

    rv_last, rv_prev = at(rv, i), at(rv, i - 1)
    # 연속 구간 집계(완성 음봉만)
    run_vals = np.full((len(i), E.KMAX), np.nan)
    for o in range(E.KMAX):
        j = rs + o
        run_vals[:, o] = np.where(j <= i, at(rv, j), np.nan)
    with np.errstate(invalid="ignore"):
        rv_mean = np.nanmean(np.where(np.isnan(run_vals).all(1)[:, None], 0, run_vals), 1)
        rv_max = np.nanmax(np.where(np.isnan(run_vals).all(1)[:, None], 0, run_vals), 1)
    any_nan = np.array([np.isnan(run_vals[q, :L[q]]).any() for q in range(len(i))])
    rv_mean = np.where(any_nan, np.nan, rv_mean)
    rv_max = np.where(any_nan, np.nan, rv_max)
    incr = np.ones(len(i), bool)
    for o in range(1, E.KMAX):
        inside = o < L
        incr &= ~inside | (run_vals[:, o] > run_vals[:, o - 1])
    incr &= (L >= 2) & ~any_nan
    rt_run = np.full((len(i), E.KMAX), np.nan)
    for o in range(E.KMAX):
        j = rs + o
        rt_run[:, o] = np.where(j <= i, at(rt, j), np.nan)
    rt_mean = np.array([np.mean(rt_run[q, :L[q]]) for q in range(len(i))])

    # 연속 구간 rv 합 vs 직전 같은 길이 구간 rv 합
    rvz = np.nan_to_num(rv, nan=np.nan)
    cs = np.r_[0.0, np.cumsum(np.nan_to_num(rvz, nan=0.0))]
    cn = np.r_[0, np.cumsum(np.isnan(rvz))]
    run_sum = cs[i + 1] - cs[rs]
    p0, p1 = rs - L, rs                                         # 직전 구간 [rs−L, rs)
    okp = (p0 >= 0) & (cn[np.clip(p1, 0, nb)] - cn[np.clip(p0, 0, nb)] == 0) & (cn[i + 1] - cn[rs] == 0)
    prior_sum = cs[np.clip(p1, 0, nb)] - cs[np.clip(p0, 0, nb)]
    with np.errstate(divide="ignore", invalid="ignore"):
        run_vs_prior = np.where(okp & (prior_sum > 0), run_sum / prior_sum, np.nan)
    # 연속 구간 직전 10봉 평균 rv
    q0 = rs - 10
    okq = (q0 >= 0) & (cn[np.clip(rs, 0, nb)] - cn[np.clip(q0, 0, nb)] == 0)
    pre10 = np.where(okq, (cs[np.clip(rs, 0, nb)] - cs[np.clip(q0, 0, nb)]) / 10, np.nan)
    # 직전 20봉(i_feat 포함) 중 음봉 rv 비중
    redrv = np.where(red, np.nan_to_num(rv, nan=0.0), 0.0)
    cr = np.r_[0.0, np.cumsum(redrv)]
    w0 = i - 19
    okw = (w0 >= 0) & (cn[i + 1] - cn[np.clip(w0, 0, nb)] == 0)
    tot20 = cs[i + 1] - cs[np.clip(w0, 0, nb)]
    with np.errstate(divide="ignore", invalid="ignore"):
        down_share = np.where(okw & (tot20 > 0), (cr[i + 1] - cr[np.clip(w0, 0, nb)]) / tot20, np.nan)

    srv = at(f["srv"], i)
    vwap = at(f["vwap"], i)
    drv = ctx.daily_series_asof(_daily_rel(ctx.src, E._TRUNC["ns"]))
    # 실행 종목(인버스)의 마지막 완성 봉 상대 거래량
    fx = feat(ctx.exe, ctx.size, "24h" if ctx.src in E.CRYPTO else ctx.mode)
    jx = E.asof_index(fx["end"], ctx.t)
    xrv = np.where(jx >= 0, fx["rv"][np.clip(jx, 0, len(fx["rv"]) - 1)], np.nan)

    rt_last = at(rt, i)
    rats_last = at(rats, i)
    rv_first = at(rv, rs)
    g = lambda a, th: np.nan_to_num(a, nan=-np.inf) >= th          # noqa: E731
    lt = lambda a, th: np.nan_to_num(a, nan=np.inf) < th            # noqa: E731
    P = "vol."
    out = {}
    for th in (1.0, 1.5, 2.0, 3.0):
        out[f"{P}rv_last>={th:g}"] = g(rv_last, th)
    out[f"{P}rv_last<0.7"] = lt(rv_last, 0.7)
    for th in (1.0, 1.5, 2.0):
        out[f"{P}rv_run_mean>={th:g}"] = g(rv_mean, th)
    out[f"{P}rv_run_mean<0.8"] = lt(rv_mean, 0.8)
    for th in (2.0, 3.0):
        out[f"{P}rv_run_max>={th:g}"] = g(rv_max, th)
    out[f"{P}rv_first>=1.5"] = g(rv_first, 1.5)
    out[f"{P}rv_incr"] = incr
    two = L >= 2
    out[f"{P}rv_last>prev"] = two & (np.nan_to_num(rv_last, nan=-1) > np.nan_to_num(rv_prev, nan=np.inf))
    out[f"{P}rv_last<prev"] = two & (np.nan_to_num(rv_last, nan=np.inf) < np.nan_to_num(rv_prev, nan=-1))
    for th in (1.0, 1.5, 2.0):
        out[f"{P}run_vs_prior>={th:g}"] = g(run_vs_prior, th)
    out[f"{P}run_vs_prior<0.7"] = lt(run_vs_prior, 0.7)
    out[f"{P}spike_exhaust"] = two & g(rv_max, 2.0) & (np.nan_to_num(rv_last, nan=np.inf) <= 0.6 * np.nan_to_num(rv_max, nan=0))
    out[f"{P}climax_last"] = g(rv_last, 2.0) & (np.nan_to_num(rv_last, nan=-1) >= np.nan_to_num(rv_max, nan=np.inf))
    out[f"{P}pre10<0.8"] = lt(pre10, 0.8)
    out[f"{P}pre10>=1.3"] = g(pre10, 1.3)
    for th in (1.5, 2.0):
        out[f"{P}rt_last>={th:g}"] = g(rt_last, th)
    out[f"{P}rt_last<0.7"] = lt(rt_last, 0.7)
    out[f"{P}rt_run_mean>=1.5"] = g(rt_mean, 1.5)
    out[f"{P}ats_last>=1.3"] = g(rats_last, 1.3)
    out[f"{P}ats_last<0.77"] = lt(rats_last, 0.77)
    for th in (0.6, 0.7):
        out[f"{P}down_share20>={th:g}"] = g(down_share, th)
    out[f"{P}down_share20<0.4"] = lt(down_share, 0.4)
    for th in (1.3, 2.0):
        out[f"{P}sess_rv>={th:g}"] = g(srv, th)
    out[f"{P}sess_rv<0.8"] = lt(srv, 0.8)
    for th in (1.2, 1.5):
        out[f"{P}daily_rv>={th:g}"] = g(drv, th)
    out[f"{P}daily_rv<0.8"] = lt(drv, 0.8)
    px = ctx.px
    out[f"{P}below_vwap"] = np.nan_to_num(px < vwap, nan=False) & ~np.isnan(vwap)
    out[f"{P}above_vwap"] = np.nan_to_num(px > vwap, nan=False) & ~np.isnan(vwap)
    out[f"{P}below_vwap_0.5pct"] = ~np.isnan(vwap) & (px < np.nan_to_num(vwap, nan=0) * 0.995)
    out[f"{P}exe_rv>=1.5"] = g(xrv, 1.5)
    out[f"{P}exe_rv<0.7"] = lt(xrv, 0.7)
    return {k: np.asarray(v, bool) for k, v in out.items()}


CHECKS = [("SOXL>SOXS", 40, "24h", "co", "close"), ("SOXL>SOXS", 40, "24h", "co", "break"),
          ("BTC>SBIT", 40, "24h", "co", "close"), ("QQQ>SQQQ", 60, "reg", "co", "close")]


def main(skip_check=False):
    t0 = time.time()
    res = E.RESULTS
    bad = {}
    if not skip_check:
        for c in CHECKS:
            b = E.causality_check(atoms, pair=c[0], size=c[1], mode=c[2], red=c[3], entry=c[4])
            bad["|".join(map(str, c))] = b
            print("causality", c, b, f"{time.time() - t0:.0f}s", flush=True)
        _feat.cache_clear()
        _daily_rel.cache_clear()
        (res / "causality_vol.json").write_text(json.dumps(bad, ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        bad = json.loads((res / "causality_vol.json").read_text(encoding="utf-8"))
    drop = sorted({x for v in bad.values() for x in v})

    def atoms_ok(ctx):
        a = atoms(ctx)
        return {k: v for k, v in a.items() if k not in drop}

    # 메모리를 아끼려고 base 하나씩 선별하고 캐시를 비운다(결과는 S.screen(atoms_ok, bases=S.CORE)와 같다)
    frames, freq = [], {}
    for base in S.CORE:
        part = S.screen(atoms_ok, bases=[base])
        ev = S.load(base)[0]
        names, M = S.masks_for(atoms_ok, base, ev)
        for nm, col in zip(names, M.T):
            a = freq.setdefault(nm, [0, 0])
            a[0] += int(col.sum())
            a[1] += len(col)
        S.load.cache_clear()
        if len(part):
            frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    for c in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
        df[c] = df[c].astype(str).astype("category")
    df.to_parquet(res / "screen_vol.parquet")
    print("screen rows", len(df), f"{time.time() - t0:.0f}s", flush=True)
    L = S.lift(df)
    L["freq"] = L["atom"].map({k: v[0] / max(v[1], 1) for k, v in freq.items()})
    L["promising"] = ((L["median_h1"] > 0) & (L["median_h2"] > 0) & (L["median_q4"] > 0)
                      & (L["pos_h2"] >= 0.55) & (L["n_h2"] >= 8))
    L.to_csv(res / "lift_vol.csv", index=False, encoding="utf-8-sig")
    print(L.to_string(), flush=True)
    sel = df[(df["atom"] != "ALL") & df["k"].isin([3, 4]) & (df["h1_n"] >= 20)].sort_values("h1_t", ascending=False)
    print(sel.head(5)[["pair", "size", "entry", "exec", "k", "atom", "exit", "h1_n", "h1_mean", "h1_t",
                        "h2_n", "h2_mean", "q4_mean"]].to_string(), flush=True)
    print("drop", drop, f"done {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(skip_check="--skip-check" in sys.argv)
