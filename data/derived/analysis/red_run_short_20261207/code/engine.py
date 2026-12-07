"""연속 음봉 숏 연구 공용 엔진 (2026-12-07). 이 연구의 모든 탐색·검증 코드는 이 모듈 하나를 쓴다.

사용자(2026-12-07): "40분봉 기준으로 빨간 음봉이 최소 2~3개 연속으로 이어졌을 때 숏(SOXS·SBIT 같은 인버스 매수).
세 번째나 네 번째 음봉에 진입, 매도는 그날 종가·다음 날 종가 등. 거래량·이평선(EMA60 깨기)·RSI·주봉·EMA 기울기
등을 수십만 가지 조합으로. 24시간(확장거래) 자료로, 2026년만."

정의(사전 등록 protocol.md 와 같다)
- 원자료: 5분봉. 주식은 야간 20:00~04:00 ET = Alpaca BOATS(Blue Ocean), 04:00~20:00 ET = SIP. BTC는 24/7 현물.
- 세션일: ET 시각 t 에 4시간을 더한 날짜 이상인 첫 XNYS 거래일(일요일 20:00 → 월요일 세션).
- 봉 모드: '24h' 20:00 ET 기준(트레이딩뷰 24시간), 'ext' 04:00~20:00 ET(확장), 'reg' 정규장. BTC는 UTC 00:00 기준 24/7.
  봉은 세션 기준점에서 size 분 간격으로 자르고 세션 경계를 넘지 않는다. 봉은 끝 시각(end)에 알려진다.
- 음봉: red='co' 종가<시가(트레이딩뷰 빨간 봉, 같으면 음봉 아님), 'cc' 종가<시가 그리고 종가<직전 종가.
- 진입: entry='close' k번째 연속 음봉이 닫힌 뒤, entry='break' 음봉 k−1개 뒤 형성 중인 봉에서 5분봉 종가가
  직전 봉 저가 아래로 처음 내려간 뒤. 실행 종목(인버스) 5분봉 중 신호 시각 이후 첫 봉 시가 + 반 호가(15분 안에 없으면 미체결).
- 청산: EXITS 표(118개). 'at_close' = 정규장 종가(LOC 가정, 마지막 정규 5분봉 종가 근사), 'market' = 시각 T 이후 첫 5분봉 시가.
  손절·목표·추적 손절은 체결 다음 5분봉부터 봉 안에서 확인, 한 봉에 둘 다면 손절 먼저. 목표는 지정가라 호가 비용 없음.
- 실행 모드: 'free' 언제나 진입·청산, 'kst' 사용자 주문 가능 시간(한국 08:00~24:00 = UTC 23:00~15:00)에만 진입,
  잠든 시간에 생긴 시장가 청산은 다음 한국 08:00(UTC 23:00, 미국 애프터장)으로 미룬다. 걸어 둔 손절·목표·LOC는 그대로.
- 비용: 수수료 0(desk_system §1). 반 호가는 results/costs.json(실행 종목 × 시간대), 없으면 DEFAULT_COSTS.
"""
from functools import lru_cache
from pathlib import Path
import json

import exchange_calendars as xcals
import numpy as np
import pandas as pd
from numba import njit, prange

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
ET = "America/New_York"
NS_MIN = 60_000_000_000
NS_HOUR = 60 * NS_MIN
NS_DAY = 24 * NS_HOUR

PHASES = ("overnight", "pre", "regular", "after")
OVERNIGHT, PRE, REGULAR, AFTER = range(4)
MODES = ("24h", "ext", "reg")
SIZES = (20, 30, 40, 60, 80, 120)
REDS = ("co", "cc")
ENTRIES = ("close", "break")
EXECS = ("free", "kst")
KMAX = 6
MAX_ENTRY_DELAY = 15 * NS_MIN

PAIRS = {  # 신호 원천 → 실행(인버스 매수)
    "SOXL>SOXS": ("SOXL", "SOXS"),
    "SOXX>SOXS": ("SOXX", "SOXS"),
    "QQQ>SQQQ": ("QQQ", "SQQQ"),
    "IBIT>SBIT": ("IBIT", "SBIT"),
    "BTC>SBIT": ("BTC/USD", "SBIT"),
}
CRYPTO = ("BTC/USD",)

# 판정 창(세션일 기준, 끝 포함). 2026만 판정, 2025 가을은 보조.
WINDOWS = {
    "aux2025": ("2025-09-02", "2025-12-31"),
    "y2026": ("2026-01-02", "2026-12-04"),
    "h1": ("2026-01-02", "2026-06-30"),
    "h2": ("2026-07-01", "2026-12-04"),
    "q4": ("2026-09-01", "2026-12-04"),
    "s1": ("2026-07-01", "2026-09-30"),   # 7월 이후 연구(h/protocol.md): 고르기
    "s2": ("2026-10-01", "2026-12-04"),   # 7월 이후 연구: 확인
    "bear25": ("2025-01-23", "2025-04-08"),  # 2025 하락장(SOXX 1/22 고점 → 4/8 저점, 사후 구간), set_era("2025a") 필요
    "below25": ("2025-01-02", "2025-06-02"), # 2025 SOXX < 200일선 구간(규칙 기반, 반등 포함)
}
EVENT_START = pd.Timestamp("2025-09-02")
_ERA = {"name": None}   # None = 기본(2025-06~). "2025a" = 2024-11~2025-05 자료를 더하고 사건을 2025-01-02부터(2025 하락장 확인)
CUTOFF_NS = pd.Timestamp("2026-12-04 20:00", tz=ET).value

DEFAULT_COSTS = {  # 반 호가(가격 비율). 정규장 값은 sox_open_switch 실측(SOXS 5~6bp), 나머지는 보수 가정 → costs.json 이 덮는다.
    "SOXS": {"overnight": 0.0030, "pre": 0.0007, "regular": 0.0005, "after": 0.0010},
    "SQQQ": {"overnight": 0.0015, "pre": 0.0004, "regular": 0.0002, "after": 0.0005},
    "SBIT": {"overnight": 0.0040, "pre": 0.0015, "regular": 0.0008, "after": 0.0020},
}

_TRUNC = {"ns": None}   # 미래정보 점검용 자료 잘라내기(set_truncation)
_OFFSET = {"min": 0}    # 봉 경계 이동(분). 0 = 세션 기준점(24h 20:00, ext 04:00, reg 09:30, BTC 00:00 UTC)


def set_truncation(ns=None):
    """ns 이후 5분봉을 모두 버린 세계로 바꾼다(None = 원래대로). 캐시를 비운다."""
    _TRUNC["ns"] = ns
    for f in (base5, bars, _daily, events, exec_arrays, _ind):
        f.cache_clear()


def set_bar_offset(minutes=0):
    """봉 경계를 세션 기준점 + minutes 로 옮긴다(첫 minutes 분은 짧은 봉 하나). 차트마다 봉 경계가 다를 때의 강건성 점검용
    (대전제 연구 관문 ⑤, 2026-12-07). 시간봉에 의존하는 캐시를 비운다."""
    _OFFSET["min"] = int(minutes)
    for f in (bars, events, _ind):
        f.cache_clear()


# ---------------------------------------------------------------- 달력
@lru_cache(None)
def calendar():
    cal = xcals.get_calendar("XNYS", start="2024-06-01", end="2027-03-31")
    sch = cal.schedule.loc["2024-06-01":"2027-03-30"]
    days = sch.index.values.astype("datetime64[D]")
    opens = pd.DatetimeIndex(sch["open"]).as_unit("ns").asi8
    closes = pd.DatetimeIndex(sch["close"]).as_unit("ns").asi8
    ends = np.array([pd.Timestamp(f"{d} 20:00", tz=ET).value for d in days.astype(str)], dtype=np.int64)
    return days, opens, closes, ends


def session_index(day):
    days = calendar()[0]
    return int(np.searchsorted(days, np.datetime64(pd.Timestamp(day).date(), "D")))


def window_mask(sd, window):
    """세션 번호 배열 sd 가 판정 창 window 안인지."""
    a, b = WINDOWS[window]
    return (sd >= session_index(a)) & (sd <= session_index(b))


def month_of(sd):
    days = calendar()[0]
    return days[np.clip(sd, 0, len(days) - 1)].astype("datetime64[M]").astype(str)


# ---------------------------------------------------------------- 5분봉
@lru_cache(None)
def _raw():
    names = ["sip_5Min", "boats_5Min", "crypto_5Min"]
    if _ERA["name"]:
        names += [f"{n}_{_ERA['name']}" for n in names]
    d = pd.concat([pd.read_parquet(CACHE / f"{n}.parquet") for n in names if (CACHE / f"{n}.parquet").exists()],
                  ignore_index=True)
    return d.drop_duplicates(["symbol", "start"], keep="last")


def set_cutoff(ts=None):
    """자료 끝 시각을 바꾼다(None = 연구 고정값 2026-12-04 20:00 ET). '오늘도 먹혔나' 확인(live_check.py)용. 캐시를 비운다."""
    global CUTOFF_NS
    CUTOFF_NS = pd.Timestamp("2026-12-04 20:00", tz=ET).value if ts is None else pd.Timestamp(ts).value
    for f in (_raw, base5, bars, _daily, events, exec_arrays, _ind):
        f.cache_clear()


def event_start():
    return pd.Timestamp("2025-01-02") if _ERA["name"] == "2025a" else EVENT_START


def set_era(name=None):
    """자료 시대를 바꾼다(None = 기본, '2025a' = 2025 하락장 확인). 모든 캐시를 비운다."""
    _ERA["name"] = name
    for f in (_raw, base5, bars, _daily, events, exec_arrays, _ind):
        f.cache_clear()


@lru_cache(None)
def base5(sym):
    """sym 의 5분봉 배열 dict: t(시작 ns UTC), o h l c v n, wall(ET 벽시계 분), sd(세션 번호; BTC는 UTC 날짜 번호), ph(시간대)."""
    raw = _raw()
    d = raw[raw.symbol == sym].sort_values("start")
    t = pd.DatetimeIndex(d["start"]).as_unit("ns")
    tn = t.asi8
    keep = tn < CUTOFF_NS
    if _TRUNC["ns"] is not None:
        keep &= tn < _TRUNC["ns"]
    d, t, tn = d[keep], t[keep], tn[keep]
    loc = t.tz_convert(ET)
    wall = (loc.hour * 60 + loc.minute).to_numpy(np.int64)
    days, opens, closes, _ = calendar()
    key = (loc + pd.Timedelta(hours=4)).normalize().tz_localize(None).values.astype("datetime64[D]")
    sd = np.searchsorted(days, key).astype(np.int64)
    if sym not in CRYPTO:
        # 휴장일·주말 체결(예: 휴장일 전야 야간, 휴장일 낮의 장외 체결)은 어느 세션에도 속하지 않으므로 버린다
        own = days[np.clip(sd, 0, len(days) - 1)] == key
        d, t, tn, loc, wall, key, sd = d[own], t[own], tn[own], loc[own], wall[own], key[own], sd[own]
    ph = np.full(len(tn), OVERNIGHT, np.int8)
    sdc = np.clip(sd, 0, len(days) - 1)
    reg = (tn >= opens[sdc]) & (tn < closes[sdc])
    pre = (wall >= 240) & (wall < 1200) & (tn < opens[sdc])
    aft = (tn >= closes[sdc]) & (wall < 1200) & (wall >= 240)
    ph[pre], ph[reg], ph[aft] = PRE, REGULAR, AFTER
    o_, h_, l_, c_ = (d[k].to_numpy(float).copy() for k in ("open", "high", "low", "close"))
    if sym not in CRYPTO:
        # 04:00 ET SIP 첫 5분봉은 야간 체결이 한꺼번에 늦게 보고되어 고저 폭이 다른 프리 봉의 6~13배다(감사 에이전트,
        # 2026-12-07). 거래할 수 없는 가격이므로 시가 = 직전 봉(03:55 BOATS) 종가, 고가·저가 = 시가·종가의 최댓값·최솟값.
        f = np.flatnonzero(wall == 240)
        f = f[f > 0]
        o_[f] = c_[f - 1]
        h_[f] = np.maximum(o_[f], c_[f])
        l_[f] = np.minimum(o_[f], c_[f])
    out = {"t": tn, "o": o_, "h": h_, "l": l_,
           "c": c_, "v": d["volume"].to_numpy(float), "n": d["trades"].to_numpy(float),
           "wall": wall, "sd": sd, "ph": ph}
    if sym in CRYPTO:
        utc_day = (tn // NS_DAY).astype(np.int64)
        out["utc_day"] = utc_day
        out["utc_min"] = ((tn % NS_DAY) // NS_MIN).astype(np.int64)
    return out


# ---------------------------------------------------------------- 신호 시간봉
@lru_cache(None)
def bars(sym, size, mode):
    """시간봉 DataFrame(정수 인덱스): start end(ns), open high low close volume trades, sd, ph(시작 시간대), n5(5분봉 수).
    속성 attrs['sub_bar'] = 사용한 5분봉 각각의 봉 번호, attrs['sub_rows'] = base5 행 번호."""
    b = base5(sym)
    _, _, closes, ends = calendar()
    if sym in CRYPTO:
        if mode != "24h":
            raise ValueError("BTC 는 24h 모드만")
        rows = np.arange(len(b["t"]))
        m, grp = b["utc_min"], b["utc_day"]
        sess_end = (grp + 1) * NS_DAY
    else:
        if mode == "24h":
            rows = np.arange(len(b["t"]))
            m = (b["wall"] - 1200) % 1440
        elif mode == "ext":
            rows = np.flatnonzero(b["ph"] != OVERNIGHT)
            m = b["wall"][rows] - 240
        elif mode == "reg":
            rows = np.flatnonzero(b["ph"] == REGULAR)
            m = b["wall"][rows] - 570
        else:
            raise ValueError(mode)
        if mode == "24h":
            m = m[rows]
        grp = b["sd"][rows]
        sdc = np.clip(grp, 0, len(ends) - 1)
        sess_end = closes[sdc] if mode == "reg" else ends[sdc]
    if _OFFSET["min"]:
        m = m - _OFFSET["min"]          # 음수 구간은 봉 번호 −1(세션 첫 짧은 봉)
    t = b["t"][rows]
    binno = m // size
    key = grp * 100000 + binno
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    if np.any(np.diff(key[starts]) <= 0):
        raise ValueError("봉 열쇠가 시간순이 아니다")
    o = b["o"][rows][starts]
    h = np.maximum.reduceat(b["h"][rows], starts)
    lo = np.minimum.reduceat(b["l"][rows], starts)
    last = np.r_[starts[1:] - 1, len(rows) - 1]
    c = b["c"][rows][last]
    v = np.add.reduceat(b["v"][rows], starts)
    n = np.add.reduceat(b["n"][rows], starts)
    st = t[starts] - (m[starts] - binno[starts] * size) * NS_MIN
    end = np.minimum(st + size * NS_MIN, sess_end[starts])
    df = pd.DataFrame({"start": st, "end": end, "open": o, "high": h, "low": lo, "close": c, "volume": v,
                       "trades": n, "sd": b["sd"][rows][starts], "ph": b["ph"][rows][starts],
                       "n5": np.diff(np.r_[starts, len(rows)])})
    sub_bar = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(rows)]))
    df.attrs["sub_bar"] = sub_bar
    df.attrs["sub_rows"] = rows
    return df


# ---------------------------------------------------------------- 지표(트레이딩뷰와 같은 재귀식)
def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def rma(x, n):
    return pd.Series(x).ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()


def sma(x, n):
    return pd.Series(x).rolling(n, min_periods=n).mean().to_numpy()


def rsi(close, n=14):
    d = np.diff(close, prepend=close[0])
    up, dn = rma(np.maximum(d, 0), n), rma(np.maximum(-d, 0), n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = up / dn
    return np.where(dn == 0, 100.0, 100 - 100 / (1 + rs))


def atr(high, low, close, n=14):
    pc = np.r_[close[0], close[:-1]]
    tr = np.maximum(high - low, np.maximum(np.abs(high - pc), np.abs(low - pc)))
    return rma(tr, n)


@lru_cache(None)
def _ind(sym, size, mode, name):
    """자주 쓰는 지표 캐시. name 예: 'ema60', 'sma20', 'rsi14', 'atr14'."""
    b = bars(sym, size, mode)
    c = b["close"].to_numpy()
    kind, n = name.rstrip("0123456789"), int(name[len(name.rstrip("0123456789")):])
    if kind == "ema":
        return ema(c, n)
    if kind == "sma":
        return sma(c, n)
    if kind == "rsi":
        return rsi(c, n)
    if kind == "atr":
        return atr(b["high"].to_numpy(), b["low"].to_numpy(), c, n)
    raise ValueError(name)


def ind(sym, size, mode, name):
    return _ind(sym, size, mode, name)


# ---------------------------------------------------------------- 일봉·주봉(정규장)
@lru_cache(None)
def _daily(sym):
    """정규장 일봉(주식) 또는 UTC 일봉(BTC). 열: sd, open high low close volume, known(이 봉을 알 수 있게 되는 ns)."""
    b = base5(sym)
    if sym in CRYPTO:
        g, rows = b["utc_day"], np.arange(len(b["t"]))
        known_of = lambda k: (k + 1) * NS_DAY  # noqa: E731
    else:
        rows = np.flatnonzero(b["ph"] == REGULAR)
        g = b["sd"][rows]
        closes = calendar()[2]
        known_of = lambda k: closes[k]  # noqa: E731
    if len(rows) == 0:
        return pd.DataFrame(columns=["sd", "open", "high", "low", "close", "volume", "known"])
    gg = g if sym in CRYPTO else g
    starts = np.flatnonzero(np.r_[True, gg[1:] != gg[:-1]])
    last = np.r_[starts[1:] - 1, len(rows) - 1]
    r = rows
    df = pd.DataFrame({"sd": gg[starts],
                       "open": b["o"][r][starts], "high": np.maximum.reduceat(b["h"][r], starts),
                       "low": np.minimum.reduceat(b["l"][r], starts), "close": b["c"][r][last],
                       "volume": np.add.reduceat(b["v"][r], starts)})
    df["known"] = known_of(df["sd"].to_numpy())
    if not (sym in CRYPTO):
        # 정규장이 덜 끝난 마지막 날(잘라낸 세계)은 known 이 잘린 시각보다 늦어 asof 에서 자연히 빠진다.
        pass
    return df


def daily(sym):
    return _daily(sym)


def weekly(sym):
    """일봉에서 만든 주봉(ISO 주). known = 그 주 마지막 일봉의 known. 진행 중인 주는 마지막 일봉이 알려진 뒤에도
    주가 끝나지 않았으므로, asof 로 쓸 때는 known_week(주의 마지막 거래일 종가)가 지난 주만 쓴다."""
    d = daily(sym)
    if sym in CRYPTO:
        dates = pd.to_datetime(d["sd"].to_numpy() * NS_DAY)
    else:
        dates = pd.to_datetime(calendar()[0][d["sd"].to_numpy()])
    wk = dates.to_period("W-SUN").astype(str).to_numpy()
    starts = np.flatnonzero(np.r_[True, wk[1:] != wk[:-1]])
    last = np.r_[starts[1:] - 1, len(d) - 1]
    w = pd.DataFrame({"week": wk[starts], "open": d["open"].to_numpy()[starts],
                      "high": np.maximum.reduceat(d["high"].to_numpy(), starts),
                      "low": np.minimum.reduceat(d["low"].to_numpy(), starts),
                      "close": d["close"].to_numpy()[last],
                      "volume": np.add.reduceat(d["volume"].to_numpy(), starts),
                      "last_sd": d["sd"].to_numpy()[last], "known_last_day": d["known"].to_numpy()[last]})
    # 주가 끝났다고 알 수 있는 시각: 그 주의 마지막 거래일 종가(주식) / 일요일 끝(BTC). 다음 주 첫 봉이 와야 확정되므로
    # 보수적으로 '다음 주 첫 일봉의 known − 그 일봉 길이'가 아니라 '그 주 일요일 24:00 ET'를 쓴다.
    week_end = (pd.PeriodIndex(w["week"], freq="W-SUN").end_time.tz_localize(ET) if sym not in CRYPTO
                else pd.PeriodIndex(w["week"], freq="W-SUN").end_time.tz_localize("UTC"))
    w["known"] = np.maximum(w["known_last_day"].to_numpy(), pd.DatetimeIndex(week_end).as_unit("ns").asi8 - 4 * NS_HOUR)
    return w


def asof_index(known, t):
    """known(오름차순) 중 t 이하인 마지막 위치(없으면 −1)."""
    return np.searchsorted(known, t, side="right") - 1


# ---------------------------------------------------------------- 사건(연속 음봉)
def run_length(red):
    out = np.zeros(len(red), np.int64)
    r = 0
    for i, x in enumerate(red):
        r = r + 1 if x else 0
        out[i] = r
    return out


def red_mask(b, red):
    o, c = b["open"].to_numpy(), b["close"].to_numpy()
    m = c < o
    if red == "cc":
        m &= c < np.r_[np.inf, c[:-1]]
    return m


@lru_cache(None)
def events(src, size, mode, red, entry):
    """연속 음봉 사건. 열: k, i_bar(신호 봉/형성 봉), i_feat(마지막 완성 봉), t_sig(ns), px_sig, sd, ph.
    EVENT_START 이후 세션만(앞은 지표 예열)."""
    b = bars(src, size, mode)
    run = run_length(red_mask(b, red))
    if entry == "close":
        i = np.flatnonzero((run >= 2) & (run <= KMAX))
        ev = pd.DataFrame({"k": run[i], "i_bar": i, "i_feat": i, "t_sig": b["end"].to_numpy()[i],
                           "px_sig": b["close"].to_numpy()[i]})
    elif entry == "all":
        # 대조군: 모든 봉 종가(음봉 여부와 무관, k = 그 봉까지의 연속 음봉 수 0~)
        i = np.arange(len(b))
        ev = pd.DataFrame({"k": run, "i_bar": i, "i_feat": i, "t_sig": b["end"].to_numpy(),
                           "px_sig": b["close"].to_numpy()})
    elif entry == "break":
        prev_run = np.r_[0, run[:-1]]
        cand = (prev_run >= 1) & (prev_run <= KMAX - 1)
        bs = base5(src)
        rows, sub_bar = b.attrs["sub_rows"], b.attrs["sub_bar"]
        prev_low = np.r_[np.nan, b["low"].to_numpy()[:-1]]
        sc = bs["c"][rows]
        hit = cand[sub_bar] & (sc < prev_low[sub_bar])
        hit_rows = np.flatnonzero(hit)
        first = hit_rows[np.r_[True, sub_bar[hit_rows][1:] != sub_bar[hit_rows][:-1]]] if len(hit_rows) else hit_rows
        i = sub_bar[first]
        ev = pd.DataFrame({"k": prev_run[i] + 1, "i_bar": i, "i_feat": i - 1,
                           "t_sig": bs["t"][rows][first] + 5 * NS_MIN, "px_sig": sc[first]})
    else:
        raise ValueError(entry)
    t = ev["t_sig"].to_numpy()
    if src in CRYPTO:
        sd = _sd_of_time(t)
    else:
        sd = b["sd"].to_numpy()[ev["i_bar"].to_numpy()]
    ev["sd"] = sd
    ev["ph"] = phase_of_time(t)
    ev = ev[(ev["sd"] >= session_index(event_start())) & (t < CUTOFF_NS)].reset_index(drop=True)
    return ev


def _sd_of_time(t):
    days = calendar()[0]
    loc = pd.DatetimeIndex(t, tz="UTC").tz_convert(ET)
    key = (loc + pd.Timedelta(hours=4)).normalize().tz_localize(None).values.astype("datetime64[D]")
    return np.searchsorted(days, key).astype(np.int64)


def phase_of_time(t):
    """시각 t(ns) 직전 순간(t−1ns)이 속한 시간대 — 봉 끝 시각의 시간대."""
    days, opens, closes, _ = calendar()
    tt = np.asarray(t) - 1
    loc = pd.DatetimeIndex(tt, tz="UTC").tz_convert(ET)
    wall = (loc.hour * 60 + loc.minute).to_numpy()
    sd = np.clip(_sd_of_time(tt), 0, len(days) - 1)
    ph = np.full(len(tt), OVERNIGHT, np.int8)
    ph[(wall >= 240) & (wall < 1200) & (tt < opens[sd])] = PRE
    ph[(tt >= opens[sd]) & (tt < closes[sd])] = REGULAR
    ph[(tt >= closes[sd]) & (wall < 1200) & (wall >= 240)] = AFTER
    return ph


def kst_open(t):
    """한국 08:00~24:00(UTC 23:00~15:00) 안인지."""
    hr = (np.asarray(t) % NS_DAY) // NS_HOUR
    return (hr >= 23) | (hr < 15)


def next_kst_open(t):
    """t 가 한국 잠든 시간(UTC 15:00~23:00)이면 그날 UTC 23:00, 아니면 t 그대로."""
    t = np.asarray(t, dtype=np.int64)
    day0 = (t // NS_DAY) * NS_DAY
    hr = (t - day0) // NS_HOUR
    return np.where((hr >= 15) & (hr < 23), day0 + 23 * NS_HOUR, t)


# ---------------------------------------------------------------- 실행 종목
def load_costs():
    """종목 × 시간대 반 호가(전체 중앙값). costs.json(실측)이 없으면 DEFAULT_COSTS."""
    p = RESULTS / "costs.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["half_spread"]
    return DEFAULT_COSTS


def load_monthly_costs():
    """종목 × 시간대 × 월 반 호가(실측 월 중앙값). 없는 달은 전체 중앙값."""
    p = RESULTS / "costs.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("monthly", {})
    return {}


@lru_cache(None)
def exec_arrays(sym):
    b = base5(sym)
    cost = load_costs()[sym]
    monthly = load_monthly_costs().get(sym, {})
    hs = np.array([cost[p] for p in PHASES])[b["ph"]]
    if monthly:
        mon = month_of(b["sd"])
        for pi, p in enumerate(PHASES):
            for mm, v in monthly.get(p, {}).items():
                hs[(b["ph"] == pi) & (mon == mm)] = v
    return {**b, "hs": hs, "hs_close": cost["regular"]}


# ---------------------------------------------------------------- 청산 규칙
def _exit_table():
    ex = []
    for n in (0, 1, 2, 4):
        ex.append(dict(name=f"C{n}", dl=f"C{n}"))
    for n in (1, 2, 3, 4, 6, 8, 12):
        ex.append(dict(name=f"H{n}", dl=f"H{n}"))
    ex.append(dict(name="K_END", dl="K_END"))
    ex.append(dict(name="K_NEXT", dl="K_NEXT"))
    for s in ("G", "GH", "E10", "E20", "RS30"):
        for cap in ("C1", "C2"):
            ex.append(dict(name=f"{s}|{cap}", dl=f"{s}|{cap}"))
    for cap in ("C0", "C1", "C2"):
        for sl in (0, 2, 3, 5, 8):
            for tp in (0, 2, 3, 5, 8, 12):
                if sl == 0 and tp == 0:
                    continue
                ex.append(dict(name=f"SL{sl}TP{tp}|{cap}", dl=cap, sl=sl / 100, tp=tp / 100))
    for cap in ("C1", "C2"):
        for tr in (2, 3, 5):
            ex.append(dict(name=f"TR{tr}|{cap}", dl=cap, tr=tr / 100))
    for sl in (3, 5):
        ex.append(dict(name=f"G+SL{sl}|C2", dl="G|C2", sl=sl / 100))
    for e in ex:
        e.setdefault("sl", 0.0)
        e.setdefault("tp", 0.0)
        e.setdefault("tr", 0.0)
    return ex


EXITS = _exit_table()
EXIT_NAMES = [e["name"] for e in EXITS]
DEADLINES = sorted({e["dl"] for e in EXITS})


def _signal_exit_cond(src, size, mode, kind):
    b = bars(src, size, mode)
    o, h, c = b["open"].to_numpy(), b["high"].to_numpy(), b["close"].to_numpy()
    if kind == "G":
        return c > o
    if kind == "GH":
        return c > np.r_[np.inf, h[:-1]]
    if kind == "E10":
        return c > ind(src, size, mode, "ema10")
    if kind == "E20":
        return c > ind(src, size, mode, "ema20")
    if kind == "RS30":
        return ind(src, size, mode, "rsi14") <= 30
    raise ValueError(kind)


def _next_true(cond):
    """nxt[i] = i 이상에서 cond 가 참인 첫 위치(없으면 len)."""
    n = len(cond)
    nxt = np.full(n + 1, n, np.int64)
    for i in range(n - 1, -1, -1):
        nxt[i] = i if cond[i] else nxt[i + 1]
    return nxt


def deadlines(src, size, mode, entry, ev, ex, execmode):
    """사건마다 청산 기한: 이름 → (scan_end, fin_j, fin_px, fin_hs, t_exit). scan_end 까지 손절·목표를 보고, 아니면 fin 에서 판다.
    ex = exec_arrays(실행 종목), ev 에는 'ej'(진입 5분봉 번호) 열이 있어야 한다."""
    t_ex, o, c, sd_ex, hs = ex["t"], ex["o"], ex["c"], ex["sd"], ex["hs"]
    _, _, closes, _ = calendar()
    ej = ev["ej"].to_numpy()
    n_ex = len(t_ex)
    t_entry = t_ex[ej]
    b = bars(src, size, mode)
    bend = b["end"].to_numpy()
    s0 = ev["i_bar"].to_numpy() + (0 if entry == "break" else 1)
    out = {}

    def at_close(T):
        # 종가(LOC) 청산: 시각 T 에 시작하는 봉의 시가(종가 단일가가 이 봉에 들어가 공식 종가와 중앙 오차 ≈0, 감사 에이전트).
        # 그 봉이 없으면 T 직전 봉 종가. 손절·목표는 T 직전 봉까지 본다. 비용은 T 직전 봉(정규장)의 반 호가.
        jc = np.searchsorted(t_ex, T, side="left") - 1
        ok = (jc >= ej) & (T <= CUTOFF_NS) & (t_ex[np.clip(jc, 0, n_ex - 1)] >= T - 30 * NS_MIN)
        jc = np.clip(jc, 0, n_ex - 1)
        jn = np.clip(jc + 1, 0, n_ex - 1)
        at_t = (jc + 1 < n_ex) & (t_ex[jn] == T)
        px = np.where(at_t, o[jn], c[jc])
        fj = np.where(at_t, jn, jc)
        return (np.where(ok, jc, -1), np.where(ok, fj, -1), np.where(ok, px, np.nan),
                np.where(ok, hs[jc], np.nan), np.where(ok, T, -1))

    def market(T):
        T = np.asarray(T, dtype=np.int64)
        if execmode == "kst":
            T = next_kst_open(T)
        jm = np.searchsorted(t_ex, T, side="left")
        ok = (jm < n_ex) & (jm > ej) & (T <= CUTOFF_NS)
        jm_c = np.clip(jm, 0, n_ex - 1)
        if execmode == "kst":
            # 미룬 뒤에도 잠든 시간에 첫 봉이 오면(주말 등) 다음 한국 08:00 이후 첫 봉으로
            late = ~kst_open(t_ex[jm_c])
            T2 = next_kst_open(t_ex[jm_c])
            jm2 = np.searchsorted(t_ex, T2, side="left")
            jm = np.where(late, jm2, jm)
            ok &= jm < n_ex
            jm_c = np.clip(jm, 0, n_ex - 1)
        # 04:00 ET 첫 봉 시가는 늦은 보고가 섞여 체결가로 쓰지 않고 다음 봉(04:05) 시가에 판다
        bump = (ex["wall"][jm_c] == 240) & (jm_c + 1 < n_ex)
        jm_c = np.where(bump, jm_c + 1, jm_c)
        return (np.where(ok, jm_c - 1, -1), np.where(ok, jm_c, -1), np.where(ok, o[jm_c], np.nan),
                np.where(ok, hs[jm_c], np.nan), np.where(ok, t_ex[jm_c], -1))

    base_sd = sd_ex[ej] + (t_entry >= closes[np.clip(sd_ex[ej], 0, len(closes) - 1)] - 5 * NS_MIN)
    for dl in DEADLINES:
        if dl.startswith("C") and dl[1:].isdigit():
            sdx = np.clip(base_sd + int(dl[1:]), 0, len(closes) - 1)
            out[dl] = at_close(closes[sdx])
        elif dl.startswith("H") and dl[1:].isdigit():
            idx = s0 + int(dl[1:]) - 1
            T = np.where(idx < len(bend), bend[np.clip(idx, 0, len(bend) - 1)], CUTOFF_NS + 1)
            out[dl] = market(np.maximum(T, t_entry + 1))
        elif dl == "K_END":
            # 한국 24:00(UTC 15:00) 직전 마지막 5분봉 종가. 진입 뒤 1시간 안이면 다음 날, 그날 봉이 없으면(주말) 다음 평일.
            day0 = (t_entry // NS_DAY) * NS_DAY
            T = day0 + 15 * NS_HOUR
            T = np.where(T < t_entry + NS_HOUR, T + NS_DAY, T)
            res = at_close(T)
            for _ in range(4):
                miss = (res[1] < 0) & (T + NS_DAY <= CUTOFF_NS)
                if not miss.any():
                    break
                T = np.where(miss, T + NS_DAY, T)
                res = at_close(T)
            out[dl] = (res[0], res[1], res[2], np.where(res[1] >= 0, hs[np.clip(res[1], 0, n_ex - 1)], np.nan), res[4])
        elif dl == "K_NEXT":
            day0 = (t_entry // NS_DAY) * NS_DAY
            T = day0 + 23 * NS_HOUR
            T = np.where(T < t_entry + 4 * NS_HOUR, T + NS_DAY, T)
            out[dl] = market(T)
        elif "|" in dl:
            kind, cap = dl.split("|")
            nxt = _next_true(_signal_exit_cond(src, size, mode, kind))
            m = nxt[np.clip(s0, 0, len(bend))]
            Tsig = np.where(m < len(bend), bend[np.clip(m, 0, len(bend) - 1)], np.iinfo(np.int64).max // 2)
            capd = out.get(cap) or at_close(closes[np.clip(base_sd + int(cap[1:]), 0, len(closes) - 1)])
            mk = market(np.minimum(np.maximum(Tsig, t_entry + 1), CUTOFF_NS + 1))
            # 실제 청산 시각(kst 미룸 반영)이 상한(LOC 종가)보다 빠를 때만 신호 청산
            use_sig = (mk[4] < capd[4]) & (mk[1] >= 0) & (capd[4] >= 0) & (Tsig <= CUTOFF_NS)
            use_sig |= (capd[4] < 0) & (mk[1] >= 0) & (Tsig <= CUTOFF_NS)
            out[dl] = tuple(np.where(use_sig, a, bb) for a, bb in zip(mk, capd))
        else:
            raise ValueError(dl)
    return out


@njit(parallel=True, cache=True)
def _simulate(ej, epx, scan_end, fin_px, fin_hs, sl, tp, tr, h, lo, o, hs, ret, xj):
    n_ev, n_s = ret.shape
    for e in prange(n_ev):
        for s in range(n_s):
            se = scan_end[e, s]
            if se < 0 or np.isnan(fin_px[e, s]) or np.isnan(epx[e]):
                ret[e, s] = np.nan
                xj[e, s] = -1
                continue
            paid = epx[e]
            stop = paid * (1 - sl[s]) if sl[s] > 0 else -1.0
            tgt = paid * (1 + tp[s]) if tp[s] > 0 else np.inf
            peak = paid
            done = False
            for j in range(ej[e] + 1, se + 1):
                lvl = stop
                if tr[s] > 0:
                    tl = peak * (1 - tr[s])
                    if tl > lvl:
                        lvl = tl
                if lvl > 0 and lo[j] <= lvl:
                    px = min(o[j], lvl) * (1 - hs[j])
                    ret[e, s] = px / paid - 1
                    xj[e, s] = j
                    done = True
                    break
                if tgt < np.inf and h[j] >= tgt * (1 + max(0.0002, hs[j])):  # 목표가 위로 반 호가 이상 체결돼야 지정가 체결로 본다
                    px = max(o[j], tgt)
                    ret[e, s] = px / paid - 1
                    xj[e, s] = j
                    done = True
                    break
                if h[j] > peak:
                    peak = h[j]
            if not done:
                ret[e, s] = fin_px[e, s] * (1 - fin_hs[e, s]) / paid - 1
                xj[e, s] = -2  # 기한 청산(시각은 별도 배열)


def attach_entry(ev, exec_sym, execmode):
    """ev 에 ej(진입 5분봉 번호)·epx(호가 포함 매수가)·t_entry 를 붙이고 체결 못 하는 사건은 버린다."""
    ex = exec_arrays(exec_sym)
    t_ex = ex["t"]
    t = ev["t_sig"].to_numpy()
    j = np.searchsorted(t_ex, t, side="left")
    jc = np.clip(j, 0, len(t_ex) - 1)
    bump = (ex["wall"][jc] == 240) & (jc + 1 < len(t_ex))     # 04:00 첫 봉 시가 대신 04:05 시가
    jc = np.where(bump, jc + 1, jc)
    ok = (j < len(t_ex)) & (t_ex[jc] - t <= MAX_ENTRY_DELAY)
    if execmode == "kst":
        ok &= kst_open(t) & kst_open(t_ex[jc])
    ev = ev[ok].copy()
    jj = jc[ok]
    ev["ej"] = jj
    ev["t_entry"] = t_ex[jj]
    ev["epx"] = ex["o"][jj] * (1 + ex["hs"][jj])
    ev["ph_entry"] = ex["ph"][jj]
    ev["sd_entry"] = ex["sd"][jj]
    return ev.reset_index(drop=True)


def exit_matrix(pair, size, mode, red, entry, execmode, k=None):
    """기본 사건표와 청산 행렬. 반환: (ev DataFrame, R[n×S] 순수익률, XT[n×S] 청산 시각 ns)."""
    src, exe = PAIRS[pair]
    ev = events(src, size, mode, red, entry)
    if k is not None:
        ev = ev[ev["k"] == k]
    ev = attach_entry(ev, exe, execmode)
    ex = exec_arrays(exe)
    S = len(EXITS)
    n = len(ev)
    R = np.full((n, S), np.nan)
    XT = np.full((n, S), -1, np.int64)
    if n == 0:
        return ev, R, XT
    dls = deadlines(src, size, mode, entry, ev, ex, execmode)
    scan_end = np.empty((n, S), np.int64)
    fin_px = np.empty((n, S))
    fin_hs = np.empty((n, S))
    fin_t = np.empty((n, S), np.int64)
    for s, e in enumerate(EXITS):
        se, fj, fp, fh, ft = dls[e["dl"]]
        scan_end[:, s], fin_px[:, s], fin_hs[:, s], fin_t[:, s] = se, fp, fh, ft
    sl = np.array([e["sl"] for e in EXITS])
    tp = np.array([e["tp"] for e in EXITS])
    tr = np.array([e["tr"] for e in EXITS])
    xj = np.empty((n, S), np.int64)
    _simulate(ev["ej"].to_numpy(), ev["epx"].to_numpy(), scan_end, fin_px, fin_hs, sl, tp, tr,
              ex["h"], ex["l"], ex["o"], ex["hs"], R, xj)
    XT = np.where(xj >= 0, ex["t"][np.clip(xj, 0, len(ex["t"]) - 1)] + 5 * NS_MIN, fin_t)
    XT = np.where(np.isnan(R), -1, XT)
    return ev, R, XT


# ---------------------------------------------------------------- 필터 원자(atom) 맥락
class Ctx:
    """필터 원자 계산용 맥락. 원자 함수는 ctx 만 받아 {이름: bool 배열(len(ev))} 를 돌려준다.
    규칙: 사건 시각 t_sig 에 알 수 있는 값만 쓴다 — 시간봉은 i_feat 이하, 일봉·주봉은 asof(known ≤ t_sig).
    break 진입의 형성 중인 봉(i_bar)은 OHLC 를 쓰면 안 된다(아직 안 끝남). px_sig(신호 시각 가격)는 쓸 수 있다."""

    def __init__(self, pair, size, mode, red, entry, ev):
        self.pair, self.size, self.mode, self.red, self.entry = pair, size, mode, red, entry
        self.src, self.exe = PAIRS[pair]
        self.ev = ev
        self.b = bars(self.src, size, mode)
        self.i = ev["i_feat"].to_numpy()
        self.t = ev["t_sig"].to_numpy()
        self.px = ev["px_sig"].to_numpy()
        self.k = ev["k"].to_numpy()

    def col(self, name):
        """시간봉 열(open high low close volume trades start end)의 i_feat 값."""
        return self.b[name].to_numpy()[self.i]

    def series(self, name):
        return self.b[name].to_numpy()

    def ind(self, name, lag=0):
        """지표 name 의 i_feat−lag 값."""
        a = ind(self.src, self.size, self.mode, name)
        return a[np.clip(self.i - lag, 0, len(a) - 1)]

    def at(self, arr, lag=0):
        return np.asarray(arr)[np.clip(self.i - lag, 0, len(arr) - 1)]

    def run_start(self):
        """연속 음봉 첫 봉 번호(close 진입: i−k+1, break: i_feat−(k−1)+1)."""
        return self.i - (self.k - 1) + (1 if self.entry == "break" else 0)

    def daily_asof(self, sym=None, lag=0):
        """t_sig 에 알 수 있는 마지막 완성 일봉(lag 개 앞) 행들의 DataFrame(사건 순서, 없으면 NaN)."""
        d = daily(sym or self.src)
        j = asof_index(d["known"].to_numpy(), self.t) - lag
        ok = j >= 0
        out = d.iloc[np.clip(j, 0, len(d) - 1)].reset_index(drop=True)
        out.loc[~ok, :] = np.nan
        return out

    def daily_series_asof(self, values, sym=None, lag=0):
        d = daily(sym or self.src)
        j = asof_index(d["known"].to_numpy(), self.t) - lag
        v = np.asarray(values, dtype=float)
        return np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)

    def weekly_series_asof(self, values, sym=None, lag=0):
        w = weekly(sym or self.src)
        j = asof_index(w["known"].to_numpy(), self.t) - lag
        v = np.asarray(values, dtype=float)
        return np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan)

    def other_asof(self, sym, size=None, mode=None, name="close"):
        """다른 종목 시간봉(같은 크기·모드 기본)의 t_sig 이전 마지막 완성 봉 값."""
        ob = bars(sym, size or self.size, mode or self.mode)
        j = asof_index(ob["end"].to_numpy(), self.t)
        v = ob[name].to_numpy() if name in ob else ind(sym, size or self.size, mode or self.mode, name)
        return np.where(j >= 0, v[np.clip(j, 0, len(v) - 1)], np.nan), j


def causality_check(atom_fn, pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", n_cuts=40):
    """미래정보 점검: 2026 사건 n_cuts 개를 고르게 골라, 각 사건의 신호 시각 t_sig 에서 자료를 잘라(그 뒤 5분봉 전부 삭제)
    다시 계산한다. 그 사건(잘린 세계의 마지막 사건)과 앞 사흘 사건의 원자 값이 원래와 같아야 한다.
    한 봉이라도 미래를 보면 마지막 사건 값이 달라진다. 반환: 다른 원자 이름 목록(빈 목록 = 통과)."""
    set_truncation(None)
    src = PAIRS[pair][0]
    ev = events(src, size, mode, red, entry)
    full = {k: np.asarray(v) for k, v in atom_fn(Ctx(pair, size, mode, red, entry, ev)).items()}
    t_full = ev["t_sig"].to_numpy()
    key_full = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(t_full, ev["k"].to_numpy()))}
    in26 = np.flatnonzero(window_mask(ev["sd"].to_numpy(), "y2026"))
    picks = in26[np.linspace(0, len(in26) - 1, min(n_cuts, len(in26))).astype(int)]
    bad = set()
    try:
        for p in picks:
            cut = int(t_full[p])
            set_truncation(cut)
            evt = events(src, size, mode, red, entry)
            tt = evt["t_sig"].to_numpy()
            near = np.flatnonzero((tt <= cut) & (tt > cut - 3 * NS_DAY))
            if len(near) == 0:
                continue
            part = atom_fn(Ctx(pair, size, mode, red, entry, evt))
            fi = [key_full.get((int(tt[j]), int(evt["k"].iat[j])), -1) for j in near]
            for name, v in full.items():
                vp = np.asarray(part[name])[near]
                vf = np.array([float(v[i]) if i >= 0 else np.nan for i in fi], dtype=float)
                if any(i < 0 for i in fi) or not np.array_equal(vf, vp.astype(float), equal_nan=True):
                    bad.add(name)
    finally:
        set_truncation(None)
    return sorted(bad)


# ---------------------------------------------------------------- 성과
@njit(cache=True)
def _sequential(order, t_in, t_out, ret):
    """시간순(order)으로 겹치지 않게 하나씩 잡는다. 반환: 잡은 사건 표시."""
    take = np.zeros(len(t_in), np.bool_)
    free_at = -1
    for q in range(len(order)):
        e = order[q]
        if np.isnan(ret[e]) or t_out[e] < 0:
            continue
        if t_in[e] >= free_at:
            take[e] = True
            free_at = t_out[e]
    return take


def sequential(t_entry, t_exit, ret):
    order = np.argsort(t_entry, kind="stable")
    return _sequential(order, np.asarray(t_entry, np.int64), np.asarray(t_exit, np.int64), np.asarray(ret, float))


def stats(r):
    r = np.asarray(r, float)
    r = r[~np.isnan(r)]
    n = len(r)
    if n == 0:
        return {"n": 0, "mean": np.nan, "median": np.nan, "win": np.nan, "t": np.nan, "compound": np.nan}
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "mean": float(r.mean()), "median": float(np.median(r)), "win": float((r > 0).mean()),
            "t": float(r.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else np.nan,
            "compound": float(np.prod(1 + r) - 1)}


def strategy_report(ev, ret, t_exit, windows=("y2026", "h1", "h2", "q4", "aux2025")):
    """겹치지 않는 순차 거래로 창별 성과와 2026 월별 수익률."""
    take = sequential(ev["t_entry"].to_numpy(), t_exit, ret)
    sd = ev["sd_entry"].to_numpy()
    rep = {}
    for w in windows:
        m = take & window_mask(sd, w)
        rep[w] = stats(ret[m])
        rep[w]["all_events"] = stats(ret[window_mask(sd, w)])["n"]
    m26 = take & window_mask(sd, "y2026")
    months = month_of(sd[m26])
    monthly = pd.Series(ret[m26]).groupby(months).apply(lambda x: float(np.prod(1 + x) - 1))
    rep["monthly"] = monthly.to_dict()
    rep["monthly_n"] = pd.Series(ret[m26]).groupby(months).size().to_dict()
    return rep, take
