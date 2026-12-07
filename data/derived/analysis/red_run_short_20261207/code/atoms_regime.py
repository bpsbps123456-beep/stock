"""대전제(국면) 원자 60개 — SOXX 일봉 이평선 아래일 때만 숏 (2026-12-07, regime/protocol.md §1).

이름: reg.<sma|ema><n>.<close|close2|live>
  close  : 마지막 완성 일봉 종가 < 그날 이평선
  close2 : 마지막 두 완성 일봉이 모두 각자의 이평선 아래
  live   : 신호 시각 SOXX 마지막 체결가(끝난 5분봉 종가) < 마지막 완성 일봉의 이평선
일봉 = yfinance 공식 종가(분할 반영·배당 미반영, 2023-06~, 이평선 예열용), 알 수 있는 시각 = 그날 정규장 종가(조기 폐장 반영).
"""
from functools import lru_cache

import numpy as np
import pandas as pd

import engine as E

KINDS = ("sma", "ema")
NS = (5, 10, 20, 30, 50, 60, 100, 120, 150, 200)
TRIGS = ("close", "close2", "live")
NAMES = [f"reg.{k}{n}.{t}" for k in KINDS for n in NS for t in TRIGS]


@lru_cache(None)
def soxx_daily():
    """SOXX 일봉: dates, close, known(ns UTC), 이평선 dict."""
    c = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
    dates = pd.to_datetime(pd.Index(c.index).astype(str))
    days, _, closes, _ = E.calendar()
    close_of = dict(zip(days.astype("datetime64[D]").astype(str), closes))
    known = np.array([close_of.get(str(d.date()), pd.Timestamp(f"{d.date()} 16:00", tz=E.ET).value) for d in dates],
                     dtype=np.int64)
    v = c.to_numpy(float)
    ma = {}
    for n in NS:
        ma[("sma", n)] = pd.Series(v).rolling(n, min_periods=n).mean().to_numpy()
        ma[("ema", n)] = E.ema(v, n)
    return {"dates": dates, "close": v, "known": known, "ma": ma}


def soxx_last_price(t):
    """신호 시각 t(ns) 이전에 끝난 마지막 SOXX 5분봉 종가."""
    b = E.base5("SOXX")
    j = np.searchsorted(b["t"] + 5 * E.NS_MIN, t, side="right") - 1
    return np.where(j >= 0, b["c"][np.clip(j, 0, len(b["c"]) - 1)], np.nan)


def regime_masks(t):
    """신호 시각 배열 t → {이름: bool 배열}."""
    d = soxx_daily()
    j = E.asof_index(d["known"], np.asarray(t))
    ok = j >= 1
    jj = np.clip(j, 1, len(d["close"]) - 1)
    c0, c1 = d["close"][jj], d["close"][jj - 1]
    live = soxx_last_price(t)
    out = {}
    for kind in KINDS:
        for n in NS:
            m = d["ma"][(kind, n)]
            m0, m1 = m[jj], m[jj - 1]
            valid = ok & ~np.isnan(m0) & ~np.isnan(m1)
            out[f"reg.{kind}{n}.close"] = valid & (c0 < m0)
            out[f"reg.{kind}{n}.close2"] = valid & (c0 < m0) & (c1 < m1)
            out[f"reg.{kind}{n}.live"] = valid & ~np.isnan(live) & (live < m0)
    return out


def atoms(ctx):
    return regime_masks(ctx.t)


def hold_daily(kind, n, trig="close", cost_mult=1.0):
    """'전제만 보유' 대조: 국면이 켜진 날 종가(LOC)에 SOXS 를 사서 꺼지는 날 종가에 판다. 일별 수익 Series(날짜 → SOXS 수익, 보유 안 하면 0).
    전환마다 SOXS 정규장 실측 반 호가(그 달)를 낸다."""
    d = soxx_daily()
    px = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXS"].dropna()
    px.index = pd.to_datetime(pd.Index(px.index).astype(str))
    m = d["ma"][(kind, n)]
    on = pd.Series(d["close"] < m, index=d["dates"]) & pd.Series(~np.isnan(m), index=d["dates"])
    if trig == "close2":
        on = on & on.shift(1, fill_value=False)
    on = on.reindex(px.index).fillna(False).astype(bool)
    held = on.shift(1, fill_value=False)                     # 어제 종가에 켜져 있었으면 오늘 수익을 받는다
    r = px.pct_change().fillna(0.0).where(held, 0.0)
    monthly = E.load_monthly_costs().get("SOXS", {}).get("regular", {})
    base = E.load_costs()["SOXS"]["regular"]
    sw = on.astype(int).diff().abs().fillna(0) > 0
    hs = pd.Series([monthly.get(x.strftime("%Y-%m"), base) for x in px.index], index=px.index) * cost_mult
    r = (1 + r) * (1 - hs.where(sw, 0.0)) - 1
    return r, on
