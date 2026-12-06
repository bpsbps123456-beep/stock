"""필터 원자 계열 'shape'(2026-12-07): 연속 음봉의 모양과 시각.

모든 값은 신호 시각에 알 수 있는 것만 쓴다 — 시간봉은 i_feat 이하(break 진입의 형성 중인 봉 OHLC 금지),
사건 시각 t_sig·세션 번호 sd·시간대 ph 는 신호 시각에 정해진다. NaN 비교는 False.
연속 구간의 완성 음봉 수 nred = k(close 진입) 또는 k−1(break 진입). 구간 첫 봉 rs = ctx.run_start().
실행: py atoms_shape.py  → 미래정보 점검 4경우 + 선별(S.CORE) + 개선폭 → ../results/screen_shape.parquet, lift_shape.csv
"""
import numpy as np
import pandas as pd

import engine as E

KMAXR = E.KMAX  # 완성 음봉은 최대 6개


def _roll_max(x, n):
    return pd.Series(x).rolling(n, min_periods=n).max().to_numpy()


def _roll_mean(x, n):
    return pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()


def atoms(ctx):
    b = ctx.b
    o, h, lo, c = (b[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    n5 = b["n5"].to_numpy(float)
    bsd = b["sd"].to_numpy()
    rng = h - lo
    body = o - c                     # 음봉이면 양수
    atr = E.ind(ctx.src, ctx.size, ctx.mode, "atr14")
    N = len(c)
    i = ctx.i
    nred = ctx.k - (1 if ctx.entry == "break" else 0)
    rs = ctx.run_start()
    cl = lambda j: np.clip(j, 0, N - 1)  # noqa: E731
    out = {}

    # ---- 구간 집계(완성 음봉만): d = 0(마지막 완성 봉) .. nred−1(구간 첫 봉)
    inc_body = np.ones(len(i), bool)      # 몸통이 점점 커짐
    dec_body = np.ones(len(i), bool)      # 몸통이 점점 작아짐
    lower_low = np.ones(len(i), bool)     # 저가가 계속 낮아짐
    lower_high = np.ones(len(i), bool)    # 고가가 계속 낮아짐
    gap_dn = np.zeros(len(i), bool)       # 구간 안 갭 하락(시가 < 직전 종가 − 0.2·ATR)
    cross_sess = np.zeros(len(i), bool)   # 구간이 세션 경계를 넘음
    long_lw_any = np.zeros(len(i), bool)  # 구간 안 긴 아랫꼬리(범위의 40% 이상)
    min_n5 = np.full(len(i), np.inf)
    cpos_sum = np.zeros(len(i))
    rng_sum = np.zeros(len(i))
    for d in range(KMAXR):
        j = cl(i - d)
        inrun = d < nred
        pair = d < nred - 1                # j 와 j−1 이 모두 구간 안
        jp = cl(i - d - 1)
        inc_body &= ~pair | (body[j] > body[jp])
        dec_body &= ~pair | (body[j] < body[jp])
        lower_low &= ~pair | (lo[j] < lo[jp])
        lower_high &= ~pair | (h[j] < h[jp])
        gap_dn |= inrun & (o[j] < c[jp] - 0.2 * atr[jp])
        cross_sess |= pair & (bsd[j] != bsd[jp])
        with np.errstate(divide="ignore", invalid="ignore"):
            lw = (np.minimum(o[j], c[j]) - lo[j]) / rng[j]
            cp = (c[j] - lo[j]) / rng[j]
        long_lw_any |= inrun & (lw >= 0.4)
        min_n5 = np.where(inrun, np.minimum(min_n5, n5[j]), min_n5)
        cpos_sum += np.where(inrun, np.nan_to_num(cp, nan=0.5), 0)
        rng_sum += np.where(inrun, rng[j], 0)
    has2 = nred >= 2
    out["shape.body_inc"] = inc_body & has2
    out["shape.body_dec"] = dec_body & has2
    out["shape.lower_lows"] = lower_low & has2
    out["shape.lower_highs"] = lower_high & has2
    out["shape.ll_and_lh"] = lower_low & lower_high & has2
    out["shape.not_lower_lows"] = ~lower_low & has2
    out["shape.no_gap_dn"] = ~gap_dn          # 갭 하락 포함 구간은 사건의 1~12%(대부분 5% 미만)라 반대쪽만 둔다
    out["shape.within_session"] = ~cross_sess  # 세션 경계를 넘는 구간은 2~4%(24h)라 반대쪽만 둔다
    out["shape.any_long_lowwick"] = long_lw_any
    out["shape.no_long_lowwick"] = ~long_lw_any

    # ---- 구간 총 하락폭(완성 봉: 구간 첫 봉 시가 → 마지막 완성 봉 종가), ATR(i_feat) 배수와 %
    drop = o[cl(rs)] - c[i]
    a_i = atr[i]
    with np.errstate(divide="ignore", invalid="ignore"):
        drop_atr = drop / a_i
        drop_pct = drop / o[cl(rs)]
        drop_px_atr = (o[cl(rs)] - ctx.px) / a_i       # 신호 시각 가격까지(break 는 형성 봉 포함)
    for x in (1.0, 2.0, 3.0):
        out[f"shape.drop_atr_ge{x:g}"] = drop_atr >= x
    out["shape.drop_atr_lt1"] = drop_atr < 1.0
    out["shape.drop_atr_lt1.5"] = drop_atr < 1.5
    out["shape.droppx_atr_ge2"] = drop_px_atr >= 2.0
    # %는 종목마다 변동성이 달라 같은 종목의 직전 60봉 '봉당 평균 범위%' 배수로도 본다
    rng_pct = rng / np.where(c > 0, c, np.nan)
    avg_rng_pct60 = _roll_mean(rng_pct, 60)
    with np.errstate(divide="ignore", invalid="ignore"):
        drop_rel = drop_pct / avg_rng_pct60[i]
    out["shape.drop_rel_ge2"] = drop_rel >= 2.0
    out["shape.drop_rel_ge3"] = drop_rel >= 3.0

    # ---- 마지막 완성 음봉의 몸통·종가 위치·꼬리
    with np.errstate(divide="ignore", invalid="ignore"):
        body_atr = body[i] / a_i
        cpos = (c[i] - lo[i]) / rng[i]
        lwick = (np.minimum(o[i], c[i]) - lo[i]) / rng[i]
        uwick = (h[i] - np.maximum(o[i], c[i])) / rng[i]
    for x in (0.5, 1.0):
        out[f"shape.lastbody_atr_ge{x:g}"] = body_atr >= x
    out["shape.lastbody_atr_lt0.3"] = body_atr < 0.3
    out["shape.lastclose_near_low"] = cpos <= 0.15
    out["shape.lastclose_pos_le0.3"] = cpos <= 0.3
    out["shape.lastclose_pos_ge0.3"] = cpos >= 0.3
    out["shape.last_lowwick_ge0.3"] = lwick >= 0.3
    out["shape.last_upwick_ge0.3"] = uwick >= 0.3
    with np.errstate(divide="ignore", invalid="ignore"):
        avg_cpos = cpos_sum / np.maximum(nred, 1)
    out["shape.run_cpos_le0.25"] = avg_cpos <= 0.25
    big = np.ones(len(i), bool)
    for d in range(1, KMAXR):
        big &= ~(d < nred) | (body[i] >= body[cl(i - d)])
    out["shape.last_biggest_body"] = big & has2

    # ---- 범위 확대: 마지막 봉 범위 ≥ x·직전 20봉 평균 범위(구간 시작 전), 구간 평균 범위 ≥ 1.3·직전 20봉
    avg_rng20 = _roll_mean(rng, 20)
    pre20 = avg_rng20[cl(rs - 1)]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["shape.lastrange_ge1.5x"] = rng[i] >= 1.5 * pre20
        out["shape.lastrange_ge2x"] = rng[i] >= 2.0 * pre20
        out["shape.runrange_ge1.3x"] = rng_sum / np.maximum(nred, 1) >= 1.3 * pre20
        out["shape.runrange_lt0.8x"] = rng_sum / np.maximum(nred, 1) < 0.8 * pre20

    # ---- 꼭지에서 꺾임: 구간 첫 봉 또는 그 직전 봉 고가가 최근 n봉 최고가
    for n in (20, 60):
        rmax = _roll_max(h, n)
        top = np.maximum(h[cl(rs)], h[cl(rs - 1)]) >= rmax[cl(rs)]
        out[f"shape.start_at_top{n}"] = top
        out[f"shape.not_start_top{n}"] = ~top & ~np.isnan(rmax[cl(rs)])
    # 신저가: 마지막 완성 봉 종가가 구간 전 20봉 저가 아래
    rmin20 = -_roll_max(-lo, 20)
    out["shape.close_below_low20"] = c[i] < rmin20[cl(rs - 1)]

    # ---- 그날 첫 연속 음봉 / 직전 연속 음봉 이후 경과 봉
    run = E.run_length(E.red_mask(b, ctx.red))
    r2 = run == 2
    idx2 = np.where(r2, np.arange(N), -1)
    last2 = np.maximum.accumulate(idx2)               # j 이하에서 run==2 가 처음 된 마지막 위치
    prev2 = last2[cl(rs - 1)]                          # 구간 시작 전
    first_today = (prev2 < 0) | (bsd[cl(np.maximum(prev2, 0))] != bsd[cl(rs)])
    out["shape.first_run_today"] = first_today
    out["shape.not_first_run_today"] = ~first_today
    since = rs - prev2
    out["shape.since_prev_le6"] = (prev2 >= 0) & (since <= 6)
    out["shape.since_prev_ge15"] = (prev2 < 0) | (since >= 15)

    # ---- 시간대(신호 시각 기준)
    ph = ctx.ev["ph"].to_numpy()
    for p, name in enumerate(E.PHASES):
        out[f"shape.ph_{name}"] = ph == p
    out["shape.ph_not_overnight"] = ph != E.OVERNIGHT
    # 한국 시각 4시간 묶음(KST = UTC+9)
    kst_h = ((ctx.t // E.NS_HOUR) + 9) % 24
    for a in (0, 4, 8, 12, 16, 20):
        out[f"shape.kst{a:02d}_{a + 4:02d}"] = (kst_h >= a) & (kst_h < a + 4)
    # 요일(세션일 기준)
    days = E.calendar()[0]
    wd = pd.DatetimeIndex(days[np.clip(ctx.ev["sd"].to_numpy(), 0, len(days) - 1)]).weekday.to_numpy()
    for d_, nm in enumerate(("mon", "tue", "wed", "thu", "fri")):
        out[f"shape.wd_{nm}"] = wd == d_

    # ---- 얇은 봉 제외: 구간 완성 봉이 모두 5분봉으로 꽉 참 / 80% 이상
    full = ctx.size // 5
    out["shape.n5_full"] = min_n5 >= full
    return out


CASES = [("SOXL>SOXS", 40, "24h", "co", "close"), ("SOXL>SOXS", 40, "24h", "co", "break"),
         ("BTC>SBIT", 40, "24h", "co", "close"), ("QQQ>SQQQ", 60, "reg", "co", "close")]

if __name__ == "__main__":
    import sys
    import time

    import scan as S

    t0 = time.time()
    if "--skip-check" not in sys.argv:
        for case in CASES:
            bad = E.causality_check(atoms, pair=case[0], size=case[1], mode=case[2], red=case[3], entry=case[4])
            print("causality", case, bad, f"{time.time() - t0:.0f}s", flush=True)
    # base 하나씩(결과는 S.screen(atoms, bases=S.CORE)와 같다) — 진행 표시·메모리 절약
    frames = []
    for n, base in enumerate(S.CORE, 1):
        d = S.screen(atoms, bases=[base])
        if len(d):
            frames.append(d)
        print(f"{n}/{len(S.CORE)} {S.key(base)} rows {len(d):,} {time.time() - t0:.0f}s", flush=True)
        S.load.cache_clear()
    df = pd.concat(frames, ignore_index=True)
    for col in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
        df[col] = df[col].astype(str).astype("category")
    df.to_parquet(E.RESULTS / "screen_shape.parquet")
    print("screen rows", len(df), f"{time.time() - t0:.0f}s", flush=True)
    L = S.lift(df)
    L.to_csv(E.RESULTS / "lift_shape.csv", index=False, encoding="utf-8-sig")
    print(L.to_string())
