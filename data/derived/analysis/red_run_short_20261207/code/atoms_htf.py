"""필터 계열 'htf'(2026-12-07): 신호 종목 자신의 상위 시간대·추세.

일봉(정규장, BTC는 UTC 날짜)·주봉은 ctx.daily_series_asof / weekly_series_asof 로 신호 시각에 완성된 봉만 쓴다.
더 큰 봉(2배·4배·24시간 세션)은 E.bars(src, 큰 크기, mode) 의 끝 시각 ≤ 신호 시각인 마지막 봉(other_asof).
지금 세션 시가는 i_feat(완성 봉) 이하의 같은 세션 첫 봉 시가. NaN 은 False.
실행: py atoms_htf.py → 미래정보 점검 4경우, screen(CORE), lift, 결과 저장.
"""
import sys
import time

import numpy as np
import pandas as pd

import engine as E
import scan as S

FAM = "htf"


def _nan_lt(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.where(np.isnan(a) | np.isnan(b), False, a < b)


def _between(x, lo, hi):
    x = np.asarray(x, float)
    return np.where(np.isnan(x), False, (x >= lo) & (x < hi))


def _daily_feats(sym):
    d = E.daily(sym)
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    f = {"o": o, "c": c, "h": h, "l": l}
    for n in (10, 20, 50):
        f[f"ema{n}"] = E.ema(c, n)
    f["sma100"] = E.sma(c, 100)
    f["rsi14"] = E.rsi(c, 14)
    f["atr14"] = E.atr(h, l, c, 14)
    f["hi20"] = pd.Series(h).rolling(20, min_periods=20).max().to_numpy()
    f["ret5"] = c / np.r_[np.full(5, np.nan), c[:-5]] - 1
    f["ema20_l1"] = np.r_[np.nan, f["ema20"][:-1]]
    f["ema20_l5"] = np.r_[np.full(5, np.nan), f["ema20"][:-5]]
    f["ema50_l5"] = np.r_[np.full(5, np.nan), f["ema50"][:-5]]
    return f


def _weekly_feats(sym):
    w = E.weekly(sym)
    o, c = w["open"].to_numpy(float), w["close"].to_numpy(float)
    return {"o": o, "c": c, "ema10": E.ema(c, 10), "ema20": E.ema(c, 20)}


def _session_open(ctx):
    """i_feat 봉이 속한 세션(주식 = 세션일, BTC = UTC 날짜)의 첫 봉 시가."""
    b = ctx.b
    grp = (b["start"].to_numpy() // E.NS_DAY) if ctx.src in E.CRYPTO else b["sd"].to_numpy()
    first = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
    gid = np.cumsum(np.r_[True, grp[1:] != grp[:-1]]) - 1
    return b["open"].to_numpy()[first[gid[ctx.i]]]


def _big_red(ctx, size, mode):
    c, jc = ctx.other_asof(ctx.src, size=size, mode=mode, name="close")
    o, _ = ctx.other_asof(ctx.src, size=size, mode=mode, name="open")
    return _nan_lt(c, o)


def atoms(ctx):
    src = ctx.src
    D = _daily_feats(src)
    W = _weekly_feats(src)
    da = lambda key, lag=0: ctx.daily_series_asof(D[key], lag=lag)  # noqa: E731
    wa = lambda key, lag=0: ctx.weekly_series_asof(W[key], lag=lag)  # noqa: E731
    px = ctx.px
    a = {}

    # --- 일봉 추세(직전 완성 일봉)
    dc = da("c")
    for n in (10, 20, 50):
        a[f"{FAM}.d_below_ema{n}"] = _nan_lt(dc, da(f"ema{n}"))
    a[f"{FAM}.d_above_ema20"] = _nan_lt(da("ema20"), dc)
    a[f"{FAM}.d_above_ema50"] = _nan_lt(da("ema50"), dc)
    a[f"{FAM}.d_below_sma100"] = _nan_lt(dc, da("sma100"))
    a[f"{FAM}.d_above_sma100"] = _nan_lt(da("sma100"), dc)
    # EMA20 1일 기울기 음수는 종가<EMA20 과 수학적으로 같아(e_t<e_{t-1} ⇔ c_t<e_t) 넣지 않는다.
    a[f"{FAM}.d_ema20_slope5_neg"] = _nan_lt(da("ema20"), da("ema20_l5"))
    a[f"{FAM}.d_ema20_slope5_pos"] = _nan_lt(da("ema20_l5"), da("ema20"))
    a[f"{FAM}.d_ema50_slope5_neg"] = _nan_lt(da("ema50"), da("ema50_l5"))
    a[f"{FAM}.d_last_red"] = _nan_lt(dc, da("o"))
    a[f"{FAM}.d_last_green"] = _nan_lt(da("o"), dc)
    a[f"{FAM}.d_2red"] = a[f"{FAM}.d_last_red"] & _nan_lt(da("c", 1), da("o", 1))
    a[f"{FAM}.d_ret5_neg"] = _nan_lt(da("ret5"), 0.0)
    a[f"{FAM}.d_ret5_pos"] = _nan_lt(0.0, da("ret5"))
    rsi_d = da("rsi14")
    a[f"{FAM}.d_rsi_lt40"] = _nan_lt(rsi_d, 40.0)
    a[f"{FAM}.d_rsi_40_60"] = _between(rsi_d, 40.0, 60.0)
    a[f"{FAM}.d_rsi_ge60"] = _between(rsi_d, 60.0, np.inf)
    a[f"{FAM}.d_rsi_ge70"] = _between(rsi_d, 70.0, np.inf)

    # --- 지금 가격 vs 일봉·주봉 기준
    a[f"{FAM}.px_below_dclose"] = _nan_lt(px, dc)
    a[f"{FAM}.px_above_dclose"] = _nan_lt(dc, px)
    a[f"{FAM}.px_below_dclose_atr05"] = _nan_lt(px, dc - 0.5 * da("atr14"))
    a[f"{FAM}.px_below_d_ema20"] = _nan_lt(px, da("ema20"))
    a[f"{FAM}.px_above_d_ema20"] = _nan_lt(da("ema20"), px)
    wc = wa("c")
    a[f"{FAM}.px_below_wclose"] = _nan_lt(px, wc)
    a[f"{FAM}.px_above_wclose"] = _nan_lt(wc, px)
    # 20일 고가 대비 하락(일봉 ATR 단위): 얕은 <1, 중간 1~3, 깊은 ≥3
    dd_atr = (da("hi20") - px) / da("atr14")
    a[f"{FAM}.dd20_atr_lt1"] = _between(dd_atr, -np.inf, 1.0)
    a[f"{FAM}.dd20_atr_1_3"] = _between(dd_atr, 1.0, 3.0)
    a[f"{FAM}.dd20_atr_ge3"] = _between(dd_atr, 3.0, np.inf)

    # --- 주봉(직전 완성 주봉)
    a[f"{FAM}.w_last_red"] = _nan_lt(wc, wa("o"))
    a[f"{FAM}.w_last_green"] = _nan_lt(wa("o"), wc)
    a[f"{FAM}.w_2red"] = a[f"{FAM}.w_last_red"] & _nan_lt(wa("c", 1), wa("o", 1))
    a[f"{FAM}.w_below_ema10"] = _nan_lt(wc, wa("ema10"))
    a[f"{FAM}.w_above_ema10"] = _nan_lt(wa("ema10"), wc)
    a[f"{FAM}.w_below_ema20"] = _nan_lt(wc, wa("ema20"))

    # --- 같은 순간 더 큰 봉(마지막 완성 봉)과 지금 세션
    x2 = _big_red(ctx, ctx.size * 2, ctx.mode)
    x4 = _big_red(ctx, ctx.size * 4, ctx.mode)
    a[f"{FAM}.x2_red"] = x2
    a[f"{FAM}.x4_red"] = x4
    a[f"{FAM}.x2x4_red"] = x2 & x4
    a[f"{FAM}.s24_prev_red"] = _big_red(ctx, 1440, "24h")
    a[f"{FAM}.sess_red_sofar"] = _nan_lt(px, _session_open(ctx))
    a[f"{FAM}.sess_green_sofar"] = _nan_lt(_session_open(ctx), px)

    # --- 조합(사용자 예: 주봉이랑 같이)
    a[f"{FAM}.w_red&d_below_ema20"] = a[f"{FAM}.w_last_red"] & a[f"{FAM}.d_below_ema20"]
    a[f"{FAM}.w_red&px_below_dclose"] = a[f"{FAM}.w_last_red"] & a[f"{FAM}.px_below_dclose"]
    a[f"{FAM}.w_red&x2_red"] = a[f"{FAM}.w_last_red"] & x2
    a[f"{FAM}.w_below_ema10&d_below_ema10"] = a[f"{FAM}.w_below_ema10"] & a[f"{FAM}.d_below_ema10"]
    a[f"{FAM}.w_above_ema10&px_below_dclose"] = a[f"{FAM}.w_above_ema10"] & a[f"{FAM}.px_below_dclose"]
    a[f"{FAM}.w_green&d_red"] = a[f"{FAM}.w_last_green"] & a[f"{FAM}.d_last_red"]
    a[f"{FAM}.d_above_ema50&px_below_dclose"] = a[f"{FAM}.d_above_ema50"] & a[f"{FAM}.px_below_dclose"]
    a[f"{FAM}.d_below_ema20&x2_red"] = a[f"{FAM}.d_below_ema20"] & x2
    a[f"{FAM}.px_below_wclose&sess_red"] = a[f"{FAM}.px_below_wclose"] & a[f"{FAM}.sess_red_sofar"]
    return a


CHECKS = [("SOXL>SOXS", 40, "24h", "co", "close"), ("SOXL>SOXS", 40, "24h", "co", "break"),
          ("BTC>SBIT", 40, "24h", "co", "close"), ("QQQ>SQQQ", 60, "reg", "co", "close")]


def _screen_lowmem(bases):
    """메모리 압박(다른 에이전트 동시 실행) 대비: base 하나씩 선별하고 사건 캐시를 비운다. 결과는 S.screen 과 같다."""
    import gc
    parts = E.CACHE / f"screen_parts_{FAM}"   # 중단 뒤 이어 하기용 base별 조각(캐시, Git 제외)
    parts.mkdir(parents=True, exist_ok=True)
    frames = []
    for n, base in enumerate(bases):
        fp = parts / (S.key(base).replace(">", "-").replace("|", "_") + ".parquet")
        if fp.exists():
            frames.append(pd.read_parquet(fp))
            continue
        for attempt in range(5):
            try:
                f = S.screen(atoms, bases=[base])
                f.to_parquet(fp)
                frames.append(f)
                break
            except MemoryError:
                S.load.cache_clear()
                gc.collect()
                time.sleep(30)
        else:
            raise MemoryError(f"screen 실패: {base}")
        S.load.cache_clear()
        gc.collect()
        print("screen base", n + 1, len(bases), base, flush=True)
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    for c in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
        df[c] = df[c].astype(str).astype("category")
    return df


def main():
    import json
    t0 = time.time()
    cpath = E.RESULTS / f"causality_{FAM}.json"
    if "--no-check" not in sys.argv:
        bad_all = {}
        for c in CHECKS:
            bad = E.causality_check(atoms, pair=c[0], size=c[1], mode=c[2], red=c[3], entry=c[4])
            bad_all["/".join(map(str, c))] = bad
            print("causality", c, bad, f"{time.time() - t0:.0f}s", flush=True)
        cpath.write_text(json.dumps(bad_all, ensure_ascii=False, indent=1), encoding="utf-8")
    if "--check-only" in sys.argv:
        return
    df = _screen_lowmem(S.CORE)
    df.to_parquet(E.RESULTS / f"screen_{FAM}.parquet")
    print("screen rows", len(df), f"{time.time() - t0:.0f}s", flush=True)
    L = S.lift(df)
    L.to_csv(E.RESULTS / f"lift_{FAM}.csv", index=False, encoding="utf-8-sig")
    print(L.to_string(), flush=True)


if __name__ == "__main__":
    main()
