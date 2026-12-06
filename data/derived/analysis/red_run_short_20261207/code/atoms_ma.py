"""연속 음봉 숏 — 이평선(ma) 계열 필터 원자 (2026-12-07).

모든 값은 신호 시각에 알 수 있는 것만 쓴다: 시간봉 지표는 i_feat(마지막 완성 봉) 이하, 현재 가격은 ctx.px(신호 시각 가격;
close 진입이면 i_feat 종가, break 진입이면 형성 중인 봉의 신호 5분봉 종가). 세션 VWAP 은 신호 시각까지 끝난 5분봉만 누적한다.
크기·모드가 달라도 같은 '봉 수' 정의를 쓴다.
실행: py atoms_ma.py  → 미래정보 점검 4경우 → results/screen_ma.parquet, results/lift_ma.csv
"""
import time

import numpy as np

import engine as E
import scan as S

EMA_NS = (10, 20, 60, 100, 200)


def _vwap(ctx):
    """세션(모드의 세션 / BTC는 UTC 날짜) 시작부터 신호 시각까지 끝난 5분봉의 거래량 가중 평균가."""
    b5 = E.base5(ctx.src)
    rows = ctx.b.attrs["sub_rows"]
    t = b5["t"][rows]
    grp = (b5["utc_day"] if ctx.src in E.CRYPTO else b5["sd"])[rows]
    tp = (b5["h"][rows] + b5["l"][rows] + b5["c"][rows]) / 3.0
    v = b5["v"][rows]
    pv, cv = np.cumsum(tp * v), np.cumsum(v)
    starts = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
    seg = np.cumsum(np.r_[True, grp[1:] != grp[:-1]]) - 1
    first = starts[seg]
    pv0 = np.where(first > 0, pv[np.maximum(first - 1, 0)], 0.0)
    cv0 = np.where(first > 0, cv[np.maximum(first - 1, 0)], 0.0)
    spv, scv = pv - pv0, cv - cv0
    j = np.searchsorted(t, ctx.t - 5 * E.NS_MIN, side="right") - 1
    ok = j >= 0
    jc = np.clip(j, 0, len(t) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vw = np.where(ok & (scv[jc] > 0), spv[jc] / scv[jc], np.nan)
    return vw


def atoms(ctx):
    out = {}
    px = ctx.px
    i = ctx.i
    nb = len(ctx.b)
    close = ctx.series("close")
    opn = ctx.series("open")
    rs = ctx.run_start()
    pre = rs - 1  # 연속 음봉 시작 직전 봉
    atr = ctx.ind("atr14")
    brk = ctx.entry == "break"

    ema = {n: E.ind(ctx.src, ctx.size, ctx.mode, f"ema{n}") for n in EMA_NS}
    sma = {n: E.ind(ctx.src, ctx.size, ctx.mode, f"sma{n}") for n in (20, 60, 200)}

    def at(a, idx):
        idx = np.asarray(idx)
        return np.where(idx >= 0, a[np.clip(idx, 0, nb - 1)], np.nan)

    # 1) 현재 가격이 이평 아래/위
    for n in EMA_NS:
        out[f"ma.below_ema{n}"] = px < at(ema[n], i)
    for n in (60, 200):
        out[f"ma.above_ema{n}"] = px > at(ema[n], i)
    for n in (20, 60, 200):
        out[f"ma.below_sma{n}"] = px < at(sma[n], i)

    # 2) 연속 음봉 구간 안에서 EMA n 첫 하향 돌파(구간 시작 직전 봉 종가는 위, 지금은 아래)
    for n in (20, 60, 100):
        out[f"ma.cross_in_run_ema{n}"] = (at(close, pre) >= at(ema[n], pre)) & (px < at(ema[n], i))
    # 구간이 이미 EMA 아래에서 시작(하락 추세 속 연속 음봉)
    for n in (20, 60):
        out[f"ma.run_from_below_ema{n}"] = at(close, pre) < at(ema[n], pre)

    # 3) 마지막 음봉이 EMA n 을 깸: close 진입 = 직전 완성 봉 종가 위 → 마지막 완성 봉 종가 아래,
    #    break 진입 = 마지막 완성 봉 종가 위 → 지금(형성 중 봉 신호가) 아래
    for n in (20, 60, 100):
        e_i = at(ema[n], i)
        if brk:
            out[f"ma.last_break_ema{n}"] = (at(close, i) >= e_i) & (px < e_i)
        else:
            out[f"ma.last_break_ema{n}"] = (at(close, i - 1) >= at(ema[n], i - 1)) & (px < e_i)
    # 마지막 완성 음봉의 몸통이 EMA60 을 관통(시가 위, 종가 아래)
    out["ma.body_thru_ema60"] = (at(opn, i) > at(ema[60], i)) & (at(close, i) < at(ema[60], i))

    # 4) EMA 기울기
    for n in (20, 60):
        for m in (3, 5, 10):
            out[f"ma.slope_neg_ema{n}_m{m}"] = at(ema[n], i) < at(ema[n], i - m)
    out["ma.slope_pos_ema60_m5"] = at(ema[60], i) > at(ema[60], i - 5)
    out["ma.slope_pos_ema200_m10"] = at(ema[200], i) > at(ema[200], i - 10)
    # 최근 j봉 안에 기울기(3봉 차)가 양 → 음으로 바뀜
    for n in (20, 60):
        s3 = ema[n] - np.r_[np.full(3, np.nan), ema[n][:-3]]
        for j in (3, 6):
            now_neg = at(s3, i) < 0
            prev_pos = np.zeros(len(i), bool)
            for q in range(1, j + 1):
                prev_pos |= at(s3, i - q) > 0
            out[f"ma.slope_flip_ema{n}_j{j}"] = now_neg & prev_pos

    # 5) 배열·크로스
    e10, e20, e60, e200 = (at(ema[n], i) for n in (10, 20, 60, 200))
    out["ma.bear_20lt60"] = e20 < e60
    out["ma.bear_stack_20_60_200"] = (e20 < e60) & (e60 < e200)
    out["ma.bull_20gt60"] = e20 > e60
    d2060 = ema[20] - ema[60]
    d1020 = ema[10] - ema[20]
    for j in (5, 10, 20):
        hit = np.zeros(len(i), bool)
        for q in range(0, j):
            hit |= (at(d2060, i - q) < 0) & (at(d2060, i - q - 1) >= 0)
        out[f"ma.dead_20_60_j{j}"] = hit
    hit = np.zeros(len(i), bool)
    for q in range(0, 5):
        hit |= (at(d1020, i - q) < 0) & (at(d1020, i - q - 1) >= 0)
    out["ma.dead_10_20_j5"] = hit

    # 6) EMA 대비 거리(ATR 배수): z = (px − EMA) / ATR
    for n in (20, 60):
        z = (px - at(ema[n], i)) / atr
        out[f"ma.dist{n}_below_gt1atr"] = z < -1
        out[f"ma.dist{n}_below_0to1atr"] = (z < 0) & (z >= -1)
        out[f"ma.dist{n}_above_gt1atr"] = z > 1
    z60 = (px - e60) / atr
    out["ma.dist60_below_gt2atr"] = z60 < -2
    out["ma.dist60_near_0p5atr"] = np.abs(z60) <= 0.5

    # 7) 세션 VWAP
    vw = _vwap(ctx)
    out["ma.below_vwap"] = px < vw
    out["ma.above_vwap"] = px > vw
    out["ma.below_vwap_gt0p5atr"] = px < vw - 0.5 * atr

    return {k: np.where(np.isnan(np.asarray(v, float)), False, np.asarray(v, bool)) for k, v in out.items()}


CHECKS = [("SOXL>SOXS", 40, "24h", "co", "close"), ("SOXL>SOXS", 40, "24h", "co", "break"),
          ("BTC>SBIT", 40, "24h", "co", "close"), ("QQQ>SQQQ", 60, "reg", "co", "close")]


if __name__ == "__main__":
    import sys
    t0 = time.time()
    bad = {}
    for c in CHECKS:
        p, s, m, r, e = c
        bad[c] = E.causality_check(atoms, pair=p, size=s, mode=m, red=r, entry=e)
        print("causality", c, bad[c], f"{time.time() - t0:.0f}s", flush=True)
    if any(bad.values()) and "--force" not in sys.argv:
        raise SystemExit("미래정보 점검 실패")
    df = S.screen(atoms, bases=S.CORE)
    df.to_parquet(E.RESULTS / "screen_ma.parquet")
    print(f"screen rows {len(df):,} ({time.time() - t0:.0f}s)", flush=True)
    L = S.lift(df)
    L.to_csv(E.RESULTS / "lift_ma.csv", index=False, encoding="utf-8-sig")
    print(L.to_string(), flush=True)
