"""필터 원자 계열 'mkt' — 시장 맥락·다른 자산(2026-12-07, 연속 음봉 숏 연구).

모든 값은 신호 시각 t_sig 에 알 수 있는 것만 쓴다.
- VIX 일봉: 그날 종가는 그날 16:15 ET 에 알려진다고 보고 asof(known ≤ t_sig).
- 주식 일봉(SOXX·QQQ·SPY·IBIT): E.daily 의 known(정규장 종가 시각) asof.
- 다른 종목 시간봉: 같은 크기·모드(BTC 는 24h)의 end ≤ t_sig 인 마지막 완성 봉. '같은 순간' 원자는 그 봉이
  한 봉 길이 안에 끝났을 때만 참(신선도).
- 5분봉 가격: 시작+5분 ≤ t_sig 인 마지막 5분봉 종가.
캐시는 E._TRUNC(미래정보 점검의 잘라낸 세계)마다 따로 둔다.
"""
import numpy as np
import pandas as pd

import engine as E

_MEMO = {}


def _memo(key, fn):
    k = (E._TRUNC["ns"],) + key
    for old in [o for o in _MEMO if o[0] != k[0]]:   # 다른 세계(잘라낸 시각)의 캐시는 버린다(메모리)
        del _MEMO[old]
    if k not in _MEMO:
        _MEMO[k] = fn()
    return _MEMO[k]


# ---------------------------------------------------------------- VIX
def _vix():
    def mk():
        v = pd.read_parquet(E.CACHE / "vix_daily.parquet")
        v.columns = [str(c).lower() for c in v.columns]
        dates = pd.to_datetime(pd.Index(v.index).astype(str))
        known = np.array([pd.Timestamp(f"{d.date()} 16:15", tz=E.ET).value for d in dates], dtype=np.int64)
        c = v["close"].to_numpy(float)
        prev = np.r_[np.nan, c[:-1]]
        pct20 = pd.Series(c).rolling(20, min_periods=20).apply(lambda x: (x <= x[-1]).mean(), raw=True).to_numpy()
        return {"known": known, "close": c, "chg": c / prev - 1, "pct20": pct20, "sma10": E.sma(c, 10)}
    return _memo(("vix",), mk)


def _vix_asof(ctx, name):
    v = _vix()
    j = E.asof_index(v["known"], ctx.t)
    a = v[name]
    return np.where(j >= 0, a[np.clip(j, 0, len(a) - 1)], np.nan)


# ---------------------------------------------------------------- 주식 일봉
def _dclose(sym):
    return E.daily(sym)["close"].to_numpy(float)


def _d_asof(ctx, sym, values, lag=0):
    return ctx.daily_series_asof(values, sym=sym, lag=lag)


def _rs_soxx_spy():
    def mk():
        a, b = E.daily("SOXX"), E.daily("SPY")
        spy = pd.Series(b["close"].to_numpy(float), index=b["sd"].to_numpy())
        r = a["close"].to_numpy(float) / spy.reindex(a["sd"].to_numpy()).to_numpy()
        return r
    return _memo(("rs",), mk)


# ---------------------------------------------------------------- 다른 종목 시간봉
def _omode(ctx, sym):
    return "24h" if sym in E.CRYPTO else ctx.mode


def _other_j(ctx, sym, fresh=True):
    ob = E.bars(sym, ctx.size, _omode(ctx, sym))
    end = ob["end"].to_numpy()
    j = E.asof_index(end, ctx.t)
    ok = j >= 0
    if fresh:
        ok &= end[np.clip(j, 0, len(end) - 1)] >= ctx.t - ctx.size * E.NS_MIN
    return j, ok


def _other_run(sym, size, mode):
    def mk():
        return E.run_length(E.red_mask(E.bars(sym, size, mode), "co"))
    return _memo(("run", sym, size, mode), mk)


def _o_val(ctx, sym, arr, lag=0, fresh=True):
    j, ok = _other_j(ctx, sym, fresh)
    jj = j - lag
    ok &= jj >= 0
    return np.where(ok, np.asarray(arr, float)[np.clip(jj, 0, len(arr) - 1)], np.nan)


def _o_close(ctx, sym, lag=0, fresh=True):
    return _o_val(ctx, sym, E.bars(sym, ctx.size, _omode(ctx, sym))["close"].to_numpy(), lag, fresh)


def _o_ind(ctx, sym, name, lag=0, fresh=True):
    return _o_val(ctx, sym, E.ind(sym, ctx.size, _omode(ctx, sym), name), lag, fresh)


def _o_runlen(ctx, sym):
    return _o_val(ctx, sym, _other_run(sym, ctx.size, _omode(ctx, sym)).astype(float))


# ---------------------------------------------------------------- 5분봉 가격
def _px5(ctx, sym, t=None, max_age=None):
    b = E.base5(sym)
    end5 = b["t"] + 5 * E.NS_MIN
    tt = ctx.t if t is None else t
    j = E.asof_index(end5, tt)
    ok = j >= 0
    jc = np.clip(j, 0, len(end5) - 1)
    if max_age is not None:
        ok &= end5[jc] >= tt - max_age
    return np.where(ok, b["c"][jc], np.nan)


def _btc_daily_ratio_ibit():
    """IBIT 일봉 종가 / 그 종가 시각 BTC 가격(행마다, IBIT daily 순서)."""
    def mk():
        d = E.daily("IBIT")
        b = E.base5("BTC/USD")
        end5 = b["t"] + 5 * E.NS_MIN
        j = E.asof_index(end5, d["known"].to_numpy())
        btc = np.where(j >= 0, b["c"][np.clip(j, 0, len(end5) - 1)], np.nan)
        return d["close"].to_numpy(float) / btc
    return _memo(("ibitratio",), mk)


# ---------------------------------------------------------------- 원자
def atoms(ctx):
    out = {}
    t = ctx.t
    nan_lt = lambda a, b: np.where(np.isnan(a) | np.isnan(b), False, a < b)  # noqa: E731
    nan_gt = lambda a, b: np.where(np.isnan(a) | np.isnan(b), False, a > b)  # noqa: E731

    # VIX 수준·변화·백분위
    vc = _vix_asof(ctx, "close")
    vchg = _vix_asof(ctx, "chg")
    vp = _vix_asof(ctx, "pct20")
    vs = _vix_asof(ctx, "sma10")
    out["mkt.vix_lt15"] = nan_lt(vc, 15)
    out["mkt.vix_15_20"] = ~np.isnan(vc) & (vc >= 15) & (vc <= 20)
    out["mkt.vix_gt20"] = nan_gt(vc, 20)
    out["mkt.vix_lt18"] = nan_lt(vc, 18)
    out["mkt.vix_ge18"] = ~np.isnan(vc) & (vc >= 18)
    out["mkt.vix_up1d"] = nan_gt(vchg, 0)
    out["mkt.vix_dn1d"] = nan_lt(vchg, 0)
    out["mkt.vix_up5pct"] = nan_gt(vchg, 0.05)
    out["mkt.vix_pct20_hi"] = ~np.isnan(vp) & (vp >= 0.8)
    out["mkt.vix_pct20_lo"] = ~np.isnan(vp) & (vp <= 0.2)
    out["mkt.vix_gt_sma10"] = nan_gt(vc, vs)
    out["mkt.vix_lt_sma10"] = nan_lt(vc, vs)

    # 주식 일봉 국면
    sx = _dclose("SOXX")
    sxc = _d_asof(ctx, "SOXX", sx)
    out["mkt.soxx_lt_sma100"] = nan_lt(sxc, _d_asof(ctx, "SOXX", E.sma(sx, 100)))
    out["mkt.soxx_gt_sma100"] = nan_gt(sxc, _d_asof(ctx, "SOXX", E.sma(sx, 100)))
    out["mkt.soxx_lt_sma20d"] = nan_lt(sxc, _d_asof(ctx, "SOXX", E.sma(sx, 20)))
    out["mkt.soxx_gt_sma20d"] = nan_gt(sxc, _d_asof(ctx, "SOXX", E.sma(sx, 20)))
    sx_prev = _d_asof(ctx, "SOXX", sx, lag=1)
    out["mkt.soxx_d1_dn"] = nan_lt(sxc, sx_prev)
    out["mkt.soxx_d1_up"] = nan_gt(sxc, sx_prev)
    sx_max20 = pd.Series(sx).rolling(20, min_periods=20).max().to_numpy()
    out["mkt.soxx_dd20_gt5"] = nan_lt(sxc, 0.95 * _d_asof(ctx, "SOXX", sx_max20))
    qq = _dclose("QQQ")
    qqc = _d_asof(ctx, "QQQ", qq)
    out["mkt.qqq_lt_sma50d"] = nan_lt(qqc, _d_asof(ctx, "QQQ", E.sma(qq, 50)))
    out["mkt.qqq_gt_sma50d"] = nan_gt(qqc, _d_asof(ctx, "QQQ", E.sma(qq, 50)))
    sp = _dclose("SPY")
    out["mkt.spy_lt_sma50d"] = nan_lt(_d_asof(ctx, "SPY", sp), _d_asof(ctx, "SPY", E.sma(sp, 50)))
    rs = _rs_soxx_spy()
    rs_now = _d_asof(ctx, "SOXX", rs)
    rs_5 = _d_asof(ctx, "SOXX", rs, lag=5)
    out["mkt.soxx_spy_rs_dn5"] = nan_lt(rs_now, rs_5)
    out["mkt.soxx_spy_rs_up5"] = nan_gt(rs_now, rs_5)
    out["mkt.soxx_spy_rs_lt_sma20"] = nan_lt(rs_now, _d_asof(ctx, "SOXX", E.sma(rs, 20)))

    # 같은 순간의 다른 종목 시간봉(같은 크기·모드, 신선한 봉만)
    q_run = _o_runlen(ctx, "QQQ")
    s_run = _o_runlen(ctx, "SPY")
    x_run = _o_runlen(ctx, "SOXX")
    b_run = _o_runlen(ctx, "BTC/USD")
    out["mkt.qqq_red_run1"] = ~np.isnan(q_run) & (q_run >= 1)
    out["mkt.qqq_red_run2"] = ~np.isnan(q_run) & (q_run >= 2)
    out["mkt.qqq_not_red"] = ~np.isnan(q_run) & (q_run == 0)
    out["mkt.spy_red_run2"] = ~np.isnan(s_run) & (s_run >= 2)
    out["mkt.soxx_red_run2"] = ~np.isnan(x_run) & (x_run >= 2)
    out["mkt.qqq_spy_red_run2"] = out["mkt.qqq_red_run2"] & out["mkt.spy_red_run2"]
    out["mkt.btc_red_run2"] = ~np.isnan(b_run) & (b_run >= 2)
    xs_c, xs_e = _o_close(ctx, "SOXX"), _o_ind(ctx, "SOXX", "ema60")
    qq_c, qq_e = _o_close(ctx, "QQQ"), _o_ind(ctx, "QQQ", "ema60")
    out["mkt.soxx_qqq_below_ema60"] = nan_lt(xs_c, xs_e) & nan_lt(qq_c, qq_e)
    out["mkt.soxx_qqq_above_ema60"] = nan_gt(xs_c, xs_e) & nan_gt(qq_c, qq_e)
    out["mkt.qqq_ema60_slope_dn"] = nan_lt(qq_e, _o_ind(ctx, "QQQ", "ema60", lag=6))
    xr6 = xs_c / _o_close(ctx, "SOXX", lag=6) - 1
    qr6 = qq_c / _o_close(ctx, "QQQ", lag=6) - 1
    out["mkt.soxx_lag_qqq_6b"] = nan_lt(xr6, qr6)
    out["mkt.soxx_lead_qqq_6b"] = nan_gt(xr6, qr6)
    out["mkt.btc_below_ema60"] = nan_lt(_o_close(ctx, "BTC/USD"), _o_ind(ctx, "BTC/USD", "ema60"))

    # BTC 등락(5분봉 가격)
    btc_now = _px5(ctx, "BTC/USD", max_age=30 * E.NS_MIN)
    btc_24 = _px5(ctx, "BTC/USD", t=t - E.NS_DAY, max_age=30 * E.NS_MIN)
    r24 = btc_now / btc_24 - 1
    out["mkt.btc_24h_dn2"] = nan_lt(r24, -0.02)
    out["mkt.btc_24h_up2"] = nan_gt(r24, 0.02)
    days, opens, closes, ends = E.calendar()
    jc = E.asof_index(closes, t)                     # 마지막으로 끝난 정규장
    t_close = np.where(jc >= 0, closes[np.clip(jc, 0, len(closes) - 1)], -1)
    btc_at_close = _px5(ctx, "BTC/USD", t=t_close, max_age=30 * E.NS_MIN)
    rsc = np.where(jc >= 0, btc_now / btc_at_close - 1, np.nan)
    out["mkt.btc_since_close_dn1"] = nan_lt(rsc, -0.01)
    out["mkt.btc_since_close_up1"] = nan_gt(rsc, 0.01)
    # 주말 등락: 주말 뒤 첫 세션(전 세션과 2일 넘게 떨어짐)에서, 금요일 정규장 종가 → 일요일 20:00 ET BTC
    sd = np.clip(ctx.ev["sd"].to_numpy(), 1, len(days) - 1)
    gap = (days[sd] - days[sd - 1]).astype("timedelta64[D]").astype(int)
    sess_start = np.array([pd.Timestamp(str(d - np.timedelta64(1, "D")) + " 20:00", tz=E.ET).value
                           for d in days[sd]], dtype=np.int64)
    wk_ok = (gap >= 3) & (t >= sess_start)
    b_ss = _px5(ctx, "BTC/USD", t=sess_start, max_age=30 * E.NS_MIN)
    b_fc = _px5(ctx, "BTC/USD", t=closes[sd - 1], max_age=30 * E.NS_MIN)
    wk = np.where(wk_ok, b_ss / b_fc - 1, np.nan)
    out["mkt.btc_wkend_dn"] = nan_lt(wk, 0)
    out["mkt.btc_wkend_up"] = nan_gt(wk, 0)

    # IBIT 와 BTC 괴리: 지금 IBIT/BTC 비율 ÷ 직전 5 정규장 종가 비율 평균 − 1
    ib_now = _px5(ctx, "IBIT", max_age=30 * E.NS_MIN)
    ratio_d = _btc_daily_ratio_ibit()
    ref = _d_asof(ctx, "IBIT", pd.Series(ratio_d).rolling(5, min_periods=5).mean().to_numpy())
    dev = (ib_now / btc_now) / ref - 1
    out["mkt.ibit_prem05"] = nan_gt(dev, 0.0005)   # 2026 IBIT 사건 기준 대략 상위 25%
    out["mkt.ibit_disc05"] = nan_lt(dev, -0.0005)  # 대략 하위 30%

    # 시장 전체 하락일: QQQ 지금 가격 vs 직전 정규장 종가
    q_now = _px5(ctx, "QQQ", max_age=30 * E.NS_MIN)
    q_sess = q_now / qqc - 1
    out["mkt.qqq_sess_dn1"] = nan_lt(q_sess, -0.01)
    out["mkt.qqq_sess_up"] = nan_gt(q_sess, 0)
    return {k: np.asarray(v, bool) for k, v in out.items()}
