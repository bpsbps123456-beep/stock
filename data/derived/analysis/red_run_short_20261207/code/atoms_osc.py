"""연속 음봉 숏 — 오실레이터 계열('osc') 필터 원자 (2026-12-07).

모든 지표는 신호 종목 시간봉 종가 열 전체에서 재귀·후행 창으로만 계산하고(engine.ema/rma/sma/rsi, pandas rolling),
마지막 완성 봉 i_feat(및 그 이전) 값만 쓴다. 일봉 RSI 는 ctx.daily_series_asof 로 신호 시각에 알려진 마지막 완성 일봉.
break 진입의 형성 중인 봉(i_bar) OHLC 는 쓰지 않는다(px_sig 만 사용 가능).
실행: py atoms_osc.py  → 미래정보 점검 4경우, screen(CORE), lift 저장.
"""
import os
import sys
import time
from pathlib import Path

# 여러 에이전트가 동시에 돌 때 BLAS 다중 스레드가 서로 경합해 행렬곱이 ~190배 느려졌다(2026-12-07 실측) → 1스레드
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

import engine as E
import scan as S

FAM = "osc"


def _roll(x, n, fn):
    s = pd.Series(x).rolling(n, min_periods=n)
    return getattr(s, fn)().to_numpy()


def _stoch(h, lo, c, n=14, smooth=3):
    hh, ll = _roll(h, n, "max"), _roll(lo, n, "min")
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = 100 * (c - ll) / (hh - ll)
    raw = np.where(hh > ll, raw, 50.0)
    raw = np.where(np.isnan(hh), np.nan, raw)
    k = E.sma(raw, smooth)
    d = E.sma(k, smooth)
    return raw, k, d


def _cci(h, lo, c, n=20):
    tp = (h + lo + c) / 3
    ma = E.sma(tp, n)
    md = pd.Series(tp).rolling(n, min_periods=n).apply(lambda a: np.mean(np.abs(a - a.mean())), raw=True).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - ma) / (0.015 * md)


def _series_cache(ctx):
    """신호 시간봉 전체 지표(같은 ctx.b 에 대해 한 번)."""
    b = ctx.b
    key = id(b)
    cache = _series_cache.__dict__.setdefault("c", {})
    if key in cache and cache[key][0] is b:
        return cache[key][1]
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    out = {"c": c, "h": h, "lo": lo}
    for n in (7, 14, 21):
        out[f"rsi{n}"] = E.rsi(c, n)
    out["stoch_raw"], out["stoch_k"], out["stoch_d"] = _stoch(h, lo, c)
    macd = E.ema(c, 12) - E.ema(c, 26)
    sig = E.ema(macd, 9)
    out["macd"], out["hist"] = macd, macd - sig
    mid = E.sma(c, 20)
    sd = _roll(c, 20, "std")  # pandas 표본표준편차(ddof=1) — 트레이딩뷰 stdev(ddof=0)와 미세 차이
    out["bb_mid"], out["bb_lo"], out["bb_up"] = mid, mid - 2 * sd, mid + 2 * sd
    with np.errstate(divide="ignore", invalid="ignore"):
        out["bb_pb"] = (c - out["bb_lo"]) / (out["bb_up"] - out["bb_lo"])
        bw = (out["bb_up"] - out["bb_lo"]) / mid
    out["bb_bw"] = bw
    out["bb_bw_med100"] = _roll(bw, 100, "median")
    out["cci"] = _cci(h, lo, c)
    out["low_min20"] = _roll(lo, 20, "min")
    out["low_min40"] = _roll(lo, 40, "min")
    out["rsi14_min20"] = _roll(out["rsi14"], 20, "min")
    out["rsi14_min40"] = _roll(out["rsi14"], 40, "min")
    for m in (8, 16):
        out[f"rsi14_max{m}"] = _roll(out["rsi14"], m, "max")
    cache.clear()
    cache[key] = (b, out)
    return out


def _daily_rsi(ctx):
    d = E.daily(ctx.src)
    if len(d) == 0:
        return np.full(len(ctx.ev), np.nan)
    r = E.rsi(d["close"].to_numpy(float), 14)
    return ctx.daily_series_asof(r)


def atoms(ctx):
    n_ev = len(ctx.ev)
    if n_ev == 0:
        return {}
    X = _series_cache(ctx)
    at = ctx.at
    i = ctx.i
    rs = ctx.run_start()
    pre = np.clip(rs - 1, 0, None)   # 연속 음봉 직전 봉

    def pre_val(arr):
        a = np.asarray(arr)
        v = a[np.clip(pre, 0, len(a) - 1)]
        return np.where(rs - 1 >= 0, v, np.nan)

    def band(x, lo=-np.inf, hi=np.inf):
        x = np.asarray(x, float)
        return (~np.isnan(x)) & (x >= lo) & (x < hi)

    A = {}
    # 1) RSI 수준 구간
    for n in (7, 14, 21):
        r = at(X[f"rsi{n}"])
        A[f"{FAM}.rsi{n}_lt30"] = band(r, hi=30)
        A[f"{FAM}.rsi{n}_30_50"] = band(r, 30, 50)
        A[f"{FAM}.rsi{n}_ge50"] = band(r, 50)
    r14 = at(X["rsi14"])
    A[f"{FAM}.rsi14_lt40"] = band(r14, hi=40)
    A[f"{FAM}.rsi14_40_60"] = band(r14, 40, 60)
    # 2) 과열 뒤 꺾임: 최근 m봉 안 RSI14 최고 > 70 / > 65
    A[f"{FAM}.rsi14_hot70_m8"] = band(at(X["rsi14_max8"]), 70)
    A[f"{FAM}.rsi14_hot70_m16"] = band(at(X["rsi14_max16"]), 70)
    A[f"{FAM}.rsi14_hot65_m16"] = band(at(X["rsi14_max16"]), 65)
    # 3) 연속 음봉 중 RSI 50 하향 돌파, RSI 낙폭
    rpre = pre_val(X["rsi14"])
    A[f"{FAM}.rsi14_x50_inrun"] = band(rpre, 50) & band(r14, hi=50)
    drop = rpre - r14
    A[f"{FAM}.rsi14_drop10"] = band(drop, 10)
    A[f"{FAM}.rsi14_drop20"] = band(drop, 20)
    A[f"{FAM}.rsi14_droplt10"] = band(drop, -np.inf, 10)
    # 4) 스토캐스틱(14,3,3)
    k, d = at(X["stoch_k"]), at(X["stoch_d"])
    A[f"{FAM}.stk_lt20"] = band(k, hi=20)
    A[f"{FAM}.stk_20_50"] = band(k, 20, 50)
    A[f"{FAM}.stk_ge50"] = band(k, 50)
    A[f"{FAM}.stk_below_d"] = (~np.isnan(k)) & (~np.isnan(d)) & (k < d)
    k1, d1 = at(X["stoch_k"], 1), at(X["stoch_d"], 1)
    k3, d3 = at(X["stoch_k"], 3), at(X["stoch_d"], 3)
    A[f"{FAM}.stk_xdown3"] = (k < d) & (k3 >= d3) & ~np.isnan(k3 + d3)
    A[f"{FAM}.stk_xup1"] = (k > d) & (k1 <= d1) & ~np.isnan(k1 + d1)   # 과매도 반등 교차(숏 회피 후보)
    # 5) MACD(12,26,9)
    hst, mc = at(X["hist"]), at(X["macd"])
    hst1 = at(X["hist"], 1)
    hpre = pre_val(X["hist"])
    A[f"{FAM}.macdh_neg"] = band(hst, hi=0)
    A[f"{FAM}.macdh_pos"] = band(hst, 0)
    A[f"{FAM}.macdh_turnneg_inrun"] = band(hpre, 0) & band(hst, hi=0)
    A[f"{FAM}.macdh_falling"] = (~np.isnan(hst1)) & (hst < hst1)
    A[f"{FAM}.macdh_rising"] = (~np.isnan(hst1)) & (hst > hst1)
    A[f"{FAM}.macd_lt0"] = band(mc, hi=0)
    A[f"{FAM}.macd_gt0_h_neg"] = band(mc, 0) & band(hst, hi=0)
    # 6) 볼린저(20,2)
    c = ctx.col("close")
    blo, bmid = at(X["bb_lo"]), at(X["bb_mid"])
    A[f"{FAM}.bb_below_lo"] = (~np.isnan(blo)) & (c < blo)
    A[f"{FAM}.bb_lo_mid"] = (~np.isnan(blo)) & (c >= blo) & (c < bmid)
    A[f"{FAM}.bb_above_mid"] = (~np.isnan(bmid)) & (c >= bmid)
    bmid_pre = pre_val(X["bb_mid"])
    cpre = pre_val(X["c"])
    A[f"{FAM}.bb_xmid_inrun"] = (cpre >= bmid_pre) & (c < bmid) & ~np.isnan(bmid_pre)
    A[f"{FAM}.bb_pb_lt20"] = band(at(X["bb_pb"]), hi=0.2)
    A[f"{FAM}.bb_squeeze"] = band(at(X["bb_bw"]) - at(X["bb_bw_med100"]), hi=0)
    A[f"{FAM}.bb_wide"] = band(at(X["bb_bw"]) - at(X["bb_bw_med100"]), 0)
    A[f"{FAM}.px_below_bblo"] = (~np.isnan(blo)) & (ctx.px < blo)
    # 7) CCI(20)
    cci = at(X["cci"])
    A[f"{FAM}.cci_lt_m100"] = band(cci, hi=-100)
    A[f"{FAM}.cci_m100_0"] = band(cci, -100, 0)
    A[f"{FAM}.cci_ge0"] = band(cci, 0)
    # 8) Williams %R(14) = raw stochastic − 100
    wr = at(X["stoch_raw"]) - 100
    A[f"{FAM}.wr_lt_m80"] = band(wr, hi=-80)
    A[f"{FAM}.wr_ge_m50"] = band(wr, -50)
    # 9) 강세 다이버전스(숏 회피): 마지막 완성 봉 저가가 최근 L봉 최저인데 RSI14 는 최근 L봉 최저보다 높다
    lo = ctx.col("low")
    for L in (20, 40):
        lowest = (~np.isnan(at(X[f"low_min{L}"]))) & (lo <= at(X[f"low_min{L}"]))
        rmin_prev = at(X[f"rsi14_min{L}"], 1)
        valid = ~np.isnan(rmin_prev) & ~np.isnan(r14)
        div = lowest & valid & (r14 > rmin_prev + 2)
        A[f"{FAM}.bull_div{L}"] = div
        A[f"{FAM}.no_bull_div{L}"] = valid & ~div
        A[f"{FAM}.newlow{L}_rsi_conf"] = lowest & valid & (r14 <= rmin_prev)   # 신저가 + RSI 도 신저(확인)
    # 10) 일봉 RSI14(신호 시각에 알려진 마지막 완성 일봉)
    dr = _daily_rsi(ctx)
    A[f"{FAM}.d_rsi14_lt45"] = band(dr, hi=45)
    A[f"{FAM}.d_rsi14_45_60"] = band(dr, 45, 60)
    A[f"{FAM}.d_rsi14_ge60"] = band(dr, 60)
    return {kk: np.asarray(v, bool) for kk, v in A.items()}


CHECKS = [("SOXL>SOXS", 40, "24h", "co", "close"), ("SOXL>SOXS", 40, "24h", "co", "break"),
          ("BTC>SBIT", 40, "24h", "co", "close"), ("QQQ>SQQQ", 60, "reg", "co", "close")]


def main():
    t0 = time.time()
    bad_all = set()
    for p, s, m, r, e in ([] if "--skip-check" in sys.argv else CHECKS):
        bad = E.causality_check(atoms, pair=p, size=s, mode=m, red=r, entry=e)
        print("causality", p, s, m, r, e, bad, f"{time.time() - t0:.0f}s", flush=True)
        bad_all |= set(bad)
    if "--check-only" in sys.argv:
        return
    fn = atoms
    if bad_all:
        print("제외:", sorted(bad_all), flush=True)
        fn = lambda ctx: {k: v for k, v in atoms(ctx).items() if k not in bad_all}  # noqa: E731
    # base 별 중간 저장(재개 가능). 중간 폴더는 인자 --tmp <경로>(기본 results/_tmp_osc, 끝나면 지움)
    tmp = Path(sys.argv[sys.argv.index("--tmp") + 1]) if "--tmp" in sys.argv else E.RESULTS / f"_tmp_{FAM}"
    tmp.mkdir(parents=True, exist_ok=True)
    parts = []
    for bi, base in enumerate(S.CORE):
        f = tmp / (S.key(base).replace("|", "_").replace(">", "-") + ".parquet")
        if not f.exists():
            part = S.screen(fn, bases=[base])
            part.to_parquet(f)
            S.load.cache_clear()
            print(f"  {bi + 1}/{len(S.CORE)} {S.key(base)} {len(part):,}행 ({time.time() - t0:.0f}s)", flush=True)
        parts.append(pd.read_parquet(f))
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    for c in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
        df[c] = df[c].astype("category")
    df.to_parquet(E.RESULTS / f"screen_{FAM}.parquet")
    if "--tmp" not in sys.argv:
        for f in tmp.glob("*.parquet"):
            f.unlink()
        tmp.rmdir()
    print(f"screen 행 {len(df):,} ({time.time() - t0:.0f}s)", flush=True)
    L = S.lift(df)
    L.to_csv(E.RESULTS / f"lift_{FAM}.csv", index=False, encoding="utf-8-sig")
    print(L.to_string(), flush=True)


if __name__ == "__main__":
    main()
