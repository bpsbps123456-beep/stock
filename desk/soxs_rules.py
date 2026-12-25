"""SOXS 지표 여섯 개와 그 SOXL판(거울)의 종이 거래를 1분봉에서 만든다. '실험' 탭의 계산 부분이다.

왜: 최근 승률에 따라 SOXS판↔SOXL판을 바꾸는 규칙을 매일 기록하려면 두 판의 거래가 날마다 같은 방법으로 나와야 한다.
연구 data/derived/analysis/soxs_flow_20261225/의 거래(results/trades.csv)와 같은 규칙이고, 그 폴더의 코드는 부르지 않는다.
순수 계산이다. 파일·네트워크·시계를 쓰지 않고 주문 수량을 내지 않는다.

체결: 알림 1분 뒤부터 5분 안의 첫 봉 시가, 한국 08:00~24:00에만 새로 산다. 지표마다 한 번에 한 거래. 비용 0%.
  화면(차트) 거래가 그 전에 끝났으면 사지 않는다.

규칙(S판. L판은 SOXS와 SOXL을 맞바꾸고 SOXX 조건을 뒤집는다. 숫자는 같다):
- r1    SOXL 40분봉 두 번째 음봉 + SOXX 종가 < EMA20. ±5%(진입 5분 뒤부터), 다음 정규장 종가까지.
- v3    2분봉 5개 +0.5% 이상·3분봉 양봉 5개 이상일 때 1분 음봉 둘 + SOXX 60분 하락. +2%, 손절 8→6→4%(0·3·8시간,
        같은 시간대 변동이 20일 중 절반 이상이면 2배), 다음 정규장 종가까지.
- low   정규장 앞 120분 저점에서 +7%. +2%/-10%(정규장만), 다음 정규장 종가까지. 조기 폐장일은 쉰다.
- gap   개장 30분 전 SOXL이 전일 종가보다 +3% 이상. 09:45 ET에 판다.
- day   전일 SOXS 종가 > 5일 평균이면 시가에 사서 종가에 판다. 조기 폐장일은 쉬고 평균에서도 뺀다.
- astra SOXS 15분봉 점수가 70을 넘을 때. 목표 4.5 ATR, 손절 1.5 ATR(변동이 클 때 3), 반대 신호 1분 뒤 매도.
  화면에는 롱·숏 한 자리만 떠서 LONG이 안 보이는 거래가 있다. case='lag1'은 전부, 'shown'은 화면에 뜬 것만 순서대로 산 것이다.

쓸 때:
- 봉은 분할이 반영되고 04:00 ET 봉 보정이 끝난 것이어야 한다. ok=False인 봉은 새로 사는 데 쓰지 않는다.
- start에서 모두 빈손으로 시작한다. 기록을 이어 갈 때는 같은 start를 계속 쓴다(바꾸면 초반 거래가 달라질 수 있다).
- end까지 끝난 봉만 본다. 종가 매도는 마감 시각 봉(16:00)의 시가라서 그 봉이 끝난 뒤(마감 + 1분)에 확정된다.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config

RULES = ("r1", "v3", "low", "gap", "day", "astra")
NAMES = {"r1": "R1", "v3": "쉬었다 간다", "low": "안죽었다", "gap": "속지마", "day": "오늘도 간다", "astra": "아스트라"}
WORLDS = (("S", "SOXS", "SOXL"), ("L", "SOXL", "SOXS"))     # 판, 사는 종목, 신호를 보는 반대 종목
MIN = 60_000_000_000
NEVER = 2 ** 62
ET = str(config.NY)
WARMUP = 30 * 1440 * MIN            # 아스트라·v3의 같은 시간대 변동 순위에 20거래일이 든다
TICK = 1.0002                       # 목표가를 0.02% 넘어야 체결로 본다(low는 닿으면 체결)
V3_STOPS = (.08, .06, .04)          # 진입 직후, 3시간 뒤, 8시간 뒤
BRACKET = {"r1": (.05, .05, TICK, False, 5), "low": (.02, .10, 1.0, True, 1)}   # 목표, 손절, 여유, 정규장만, 감시 시작(분)


# ───────── 달력 ─────────
@lru_cache(maxsize=1)
def _sessions():
    s = config.market_calendar().schedule
    return tuple(pd.DatetimeIndex(s[k]).as_unit("ns").asi8.tolist() for k in ("open", "close"))


def _close_after(t, n):
    """t 뒤 n번째(0부터) 정규장 마감."""
    closes = _sessions()[1]
    return closes[bisect_right(closes, t) + n]


def session_of(t) -> str:
    """거래일. 전날 20:00 ET부터 그날 20:00 ET까지가 하루이고, 주말·휴장은 다음 거래일이다."""
    day = (pd.Timestamp(int(t), tz="UTC").tz_convert(ET) + pd.Timedelta(hours=4)).date()
    return config.market_calendar().date_to_session(day.isoformat(), direction="next").date().isoformat()


def session_start(day) -> int:
    return (pd.Timestamp(day, tz=ET) - pd.Timedelta(hours=4)).value


def _korea(t):
    return (t // MIN + 540) % 1440 >= 480       # 한국 08:00~23:59


# ───────── 봉 ─────────
def mark(df, t):
    """t까지 끝난 마지막 봉의 종가. t는 배열도 된다."""
    i = (df["t"].to_numpy() + MIN).searchsorted(t, "right") - 1
    if np.any(i < 0):
        raise ValueError("그 시각까지 끝난 봉이 없습니다")
    return df["c"].to_numpy()[i]


class _Tape:
    """end까지 끝난 1분봉."""

    def __init__(self, df, symbol, end):
        d = df[df["t"].to_numpy() + MIN <= end]
        if d.empty:
            raise ValueError(f"{symbol} 1분봉이 없습니다")
        if (np.diff(d["t"].to_numpy()) <= 0).any():
            raise ValueError(f"{symbol} 1분봉의 시각이 순서대로가 아니거나 겹칩니다")
        w = pd.DatetimeIndex(d["t"], tz="UTC").tz_convert(ET)
        self.end = end
        self.d = pd.DataFrame({k: d[k].to_numpy() for k in "tohlcv"}).assign(
            wall=np.asarray(w.hour * 60 + w.minute, np.int64))
        self.t = d["t"].tolist()
        self.o, self.h, self.l, self.c, self.v = (d[k].astype(float).tolist() for k in "ohlcv")
        self.ok = d["ok"].tolist() if "ok" in d else [True] * len(d)

    def at(self, t):
        i = bisect_left(self.t, t)
        return i if i < len(self.t) and self.t[i] == t else None

    def last(self, t):
        return self.c[bisect_right(self.t, t - MIN) - 1]

    def closing(self, t):
        """정규장 종가: 마감 시각 봉의 시가, 없으면 직전 종가."""
        i = self.at(t)
        return self.last(t) if i is None else self.o[i]

    def fill(self, t):
        """t부터 5분 안의 첫 봉."""
        i = bisect_left(self.t, t)
        while i < len(self.t) and not self.ok[i]:
            i += 1
        return i if i < len(self.t) and self.t[i] < t + 5 * MIN else None

    def settle(self, due):
        """종가 매도. 마감 봉이 끝나기 전이면 아직 열린 거래다."""
        return (due, self.closing(due), "close") if due + MIN <= self.end else (0, None, "open")


def _bars(m, minutes):
    """ET 시각에 맞춘 minutes분봉. 색인은 끝 시각이고 덜 끝난 마지막 봉은 뺀다."""
    d = m.d
    g = d.groupby((d.t + (minutes - d.wall % minutes) * MIN).to_numpy()).agg(
        o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"), v=("v", "sum"))
    return g[g.index <= m.end]


# ───────── 화면 거래: (알림, 청산) 목록. 열려 있으면 청산 0 ─────────
def _five(m):
    """R1의 5분봉. 휴장일 야간 봉을 빼고, 원천이 바뀌는 04:00 봉은 앞 종가에서 시작한 것으로 고친다."""
    d = m.d
    g = d.groupby((d.t // (5 * MIN) * 5 * MIN).to_numpy()).agg(o=("o", "first"), h=("h", "max"), l=("l", "min"), c=("c", "last"))
    w = pd.DatetimeIndex(g.index, tz="UTC").tz_convert(ET)
    open_day = (w + pd.Timedelta(hours=4)).normalize().tz_localize(None).isin(config.market_calendar().schedule.index)
    t, wall = g.index[open_day].tolist(), np.asarray(w.hour * 60 + w.minute)[open_day].tolist()
    o, h, l, c = (g[k][open_day].astype(float).tolist() for k in "ohlc")
    for i in range(1, len(t)):
        if wall[i] == 240:
            o[i] = c[i - 1] if t[i] - t[i - 1] <= 480 * MIN else c[i]
            h[i], l[i] = max(o[i], c[i]), min(o[i], c[i])
    return t, o, h, l, c, wall


def _below_ema(soxx, closes):
    """(알 수 있는 시각, SOXX 종가가 EMA20 아래인가). closes는 봉이 시작되기 전 날만 채운다."""
    cal = config.market_calendar()
    known = [z for z in _sessions()[1] if soxx.t[0] < z <= soxx.end]
    px = [soxx.last(z) for z in known]
    first = known[0] if known else soxx.end + 1
    old = sorted((cal.session_close(d).value, float(p)) for d, p in (closes or {}).items() if cal.is_session(d))
    old = [(z, p) for z, p in old if z < first]
    known, px = [z for z, _ in old] + known, [p for _, p in old] + px
    return known, [p < e for p, e in zip(px, _ema(px, 20))]


def _r1_chart(src, own, premise, below, start, end):
    t, o, _, _, c, w = src
    known, under = premise
    signals, run, i = [], 0, 0
    while i < len(t):
        a, j = t[i] - w[i] % 40 * MIN, i
        while j < len(t) and t[j] - w[j] % 40 * MIN == a:
            j += 1
        run = run + 1 if c[j - 1] < o[i] else 0
        s = a + 40 * MIN
        if run == 2 and start <= s < end:
            q = bisect_right(known, s) - 1
            if q >= 0 and under[q] == below:
                signals.append(s)
        i = j
    t, o, h, l, _, w = own
    out, free = [], 0
    for s in signals:
        j = bisect_left(t, s)
        if j < len(t) and w[j] == 240:
            j += 1
        if j >= len(t) or t[j] - s > 15 * MIN or not (_korea(s) and _korea(t[j])) or s < free:
            continue
        p, due = o[j], _close_after(t[j] + 5 * MIN - 1, 1)
        x = due if due < end else 0
        for i in range(j + 1, len(t)):
            if t[i] >= due:
                break
            if l[i] <= p * .95 or h[i] >= p * 1.05 * TICK:
                x = t[i] + 5 * MIN
                break
        out.append((t[j], x))
        free = x or NEVER
    return out


def _low_chart(m, start):
    out, free = [], start
    for a, z in zip(*_sessions()):
        if z <= start or z <= m.t[0] or a >= m.end or z - a != 390 * MIN:
            continue
        low, low_at = np.inf, 0
        for i in range(bisect_left(m.t, a), len(m.t) - 1):
            if m.t[i] >= z:
                break
            if m.l[i] < low:
                low, low_at = m.l[i], m.t[i]
            if low_at >= a + 120 * MIN:
                break                           # 120분 뒤에 저점이 새로 나면 그날은 끝
            if m.c[i] >= 1.07 * low and m.t[i] + MIN < z:
                t = m.t[i + 1]
                if free <= t < z:
                    x = _ride(m, "low", i + 1, t)[0]        # 화면은 진입 봉부터 본다
                    out.append((t, x))
                    free = x or NEVER
                break
    return out


def _gap_chart(src, start):
    opens, closes = _sessions()
    out = []
    for k in range(max(1, bisect_left(opens, start)), bisect_left(opens, src.end + 30 * MIN)):
        a = opens[k]
        p, j, e = (src.at(t) for t in (closes[k - 1] - MIN, a - 31 * MIN, a - 30 * MIN))
        if a - 29 * MIN >= start and None not in (p, j, e) and min(src.v[p], src.v[j], src.v[e]) > 0 \
                and src.c[j] / src.c[p] - 1 >= .03 - 1e-12:
            out.append((a - 29 * MIN, a + 15 * MIN))
    return out


def _day_chart(m, start):
    out, past = [], []
    for a, z in zip(*_sessions()):
        if z <= m.t[0] or z - a != 390 * MIN:
            continue
        if a >= m.end:
            break
        if a >= start and len(past) >= 5 and past[-1] > sum(past[-5:]) / 5:
            out.append((a, z))
        past.append(m.closing(z))
    return out


# ───────── 1분 뒤 체결 (r1·low·gap·day) ─────────
def _ride(m, rule, i, watch):
    """i봉 시가에 사서 손절·목표·다음 거래일 종가까지. (청산, 가격, 사유)"""
    opens, closes = _sessions()
    up, down, slip, regular, _ = BRACKET[rule]
    p, due = m.o[i], _close_after(m.t[i], 1)
    for j in range(bisect_left(m.t, watch), len(m.t)):
        t, o, h, l = m.t[j], m.o[j], m.h[j], m.l[j]
        if t >= due:
            break
        done = t + MIN
        if regular:
            k = bisect_right(opens, t) - 1
            if t == closes[k]:                  # 종가 경매 봉은 시가 한 점만 본다
                h = l = o
                done = t
            elif t > closes[k]:
                continue
        if l <= p * (1 - down):
            return done, min(o, p * (1 - down)), "stop"
        if h >= p * (1 + up) * slip:
            return done, max(o, p * (1 + up)), "target"
    return m.settle(due)


def _row(plan, entry, exit_, paid, sold, why, shown=True):
    return dict(plan=plan, entry=entry, exit=exit_, paid=paid, sold=sold, why=why, shown=shown)


def _late(m, rule, chart, start):
    out, free = [], start
    opens = _sessions()[0]
    for plan, gone in chart:
        i = m.fill(plan + MIN)
        if plan < free or i is None or not (_korea(plan) and _korea(m.t[i])) or (gone and m.t[i] >= gone):
            continue
        t = m.t[i]
        if rule in BRACKET:
            x, px, why = _ride(m, rule, i, t + BRACKET[rule][4] * MIN)
        elif rule == "gap":
            x = opens[bisect_left(opens, t)] + 15 * MIN
            x, px, why = (x, m.last(x), "time") if x <= m.end else (0, None, "open")
        else:
            x, px, why = m.settle(_close_after(t, 0))
        out.append(_row(plan, t, x, m.o[i], px, why))
        free = x or NEVER
    return out


# ───────── 쉬었다 간다 v3 ─────────
class _Bucket:
    """2분·3분봉을 1분봉이 들어오는 대로 만든다. 30분 넘게 끊기면 처음부터 센다."""

    def __init__(self, minutes):
        self.w = minutes * MIN
        self.start = self.last = self.end = self.rise = None
        self.greens, self.past = 0, []

    def _finish(self):
        if self.last is None or self.start - self.last > 30 * MIN:
            self.greens, self.past = 0, []
        self.greens = self.greens + 1 if self.close > self.open else 0
        self.rise = self.close / self.past.pop(0) - 1 if len(self.past) == 5 else None
        self.past.append(self.close)
        self.last, self.end, self.start = self.start, self.start + self.w, None

    def feed(self, t, o, c):
        k = t // self.w * self.w
        if self.start is not None and self.start != k:
            self._finish()
        if self.start is None:
            self.start, self.open = k, o
        self.close = c
        if t + MIN >= k + self.w:
            self._finish()

    def fresh(self, t):
        return self.end is not None and 0 <= t - self.end <= 30 * MIN


def _hour_move(x, t):
    """t까지 60분의 SOXX 변화율. 앞뒤 가격이 5분 넘게 묵었으면 None."""
    a, b = (bisect_right(x.t, s - MIN) - 1 for s in (t - 60 * MIN, t))
    if a < 0 or t - 61 * MIN - x.t[a] > 5 * MIN or t - MIN - x.t[b] > 5 * MIN:
        return None
    return x.c[b] / x.c[a] - 1


def _v3_ride(m, i, watch, wide):
    paid, goal, stage, due = m.o[i], m.o[i] * 1.02, 0, _close_after(m.t[i], 1)
    for j in range(watch, len(m.t)):
        t = m.t[j]
        if t >= due:
            break
        if _korea(t) and m.ok[j]:               # 손절 폭은 한국 08~24시에만 좁힌다
            age = (t - m.t[i]) // MIN
            stage = max(stage, (age >= 180) + (age >= 480))
        line = paid * (1 - V3_STOPS[stage] * wide)
        if m.l[j] <= line and m.o[j] < goal * TICK:
            return t + MIN, min(m.o[j], line), "stop"
        if m.h[j] >= goal * TICK:
            return t + MIN, goal, "target"
    return m.settle(due)


def _v3(m, soxx, ind, sign, start):
    two, three = _Bucket(2), _Bucket(3)
    red = seen = 0
    free = late_free = start
    ends, rank = ind["end"], ind["rank"]
    out = []

    def wide(t):
        return 2 if rank[bisect_right(ends, t) - 1] >= 10 else 1

    def after(x, why):
        return x + (why == "close") if x else NEVER

    for i in range(bisect_left(m.t, start - 1440 * MIN), len(m.t)):
        t, o, c = m.t[i], m.o[i], m.c[i]
        two.feed(t, o, c)
        three.feed(t, o, c)
        was = 0 if t - seen > 30 * MIN else red
        red = was + 1 if c < o else 0
        seen, plan = t, t + MIN
        if not (was < 2 <= red and plan >= free and two.fresh(plan) and three.fresh(plan)
                and two.rise is not None and two.rise >= .005 and three.greens >= 5):
            continue
        j = m.fill(plan)
        if j is None or not _korea(m.t[j]):
            continue
        move = _hour_move(soxx, m.t[j])
        if move is None or not sign * move < 0:
            continue
        gone, _, why = _v3_ride(m, j, j, wide(m.t[j]))      # 화면은 진입 봉부터 본다
        free = after(gone, why)
        q = m.fill(plan + MIN)
        if not _korea(plan) or q is None or not _korea(m.t[q]) or (gone and m.t[q] >= gone) or plan < late_free:
            continue
        x, px, why = _v3_ride(m, q, q + 1, wide(m.t[q]))
        out.append(_row(plan, m.t[q], x, m.o[q], px, why))
        late_free = after(x, why)
    return out


# ───────── 아스트라 (Pine 함수와 같은 식) ─────────
def _ema(x, n):
    out, p = [], None
    for v in x:
        p = v if p is None else p + 2 / (n + 1) * (v - p)
        out.append(p)
    return np.array(out, float)


def _rma(x, n):
    """첫 값은 앞 n개 평균. 맨 앞의 빈 값은 건너뛴다."""
    out = np.full(len(x), np.nan)
    first = int(np.isnan(x).argmin()) + n - 1
    if first < len(x):
        p = out[first] = sum(x[first - n + 1:first + 1].tolist()) / n
        for i in range(first + 1, len(x)):
            p = out[i] = (x[i] + (n - 1) * p) / n
    return out


def _prev(x, first=np.nan, n=1):
    return np.r_[np.full(n, first), x[:-n]]


def _indicators(m):
    b = _bars(m, 15)
    end = b.index.to_numpy()
    if len(end) < 250:
        raise ValueError("아스트라를 계산할 15분봉이 모자랍니다")
    o, h, l, c, v = (b[k].to_numpy(float) for k in "ohlcv")
    n, pc = len(c), _prev(c)
    tr = np.fmax(h - l, np.fmax(abs(h - pc), abs(l - pc)))
    atr, trd = _rma(tr, 14), _rma(np.where(np.isnan(pc), np.nan, tr), 14)
    fast, mid, slow = _ema(c, 20), _ema(c, 50), _ema(c, 200)
    macd = _ema(c, 12) - _ema(c, 26)
    hist = macd - _ema(macd, 9)
    step, U, D = c - pc, h - _prev(h), _prev(l) - l
    up, dn = _rma(np.maximum(step, 0), 14), _rma(np.maximum(-step, 0), 14)
    with np.errstate(all="ignore"):
        rsi = np.where(dn == 0, 100, np.where(up == 0, 0, 100 - 100 / (1 + up / dn)))
        plus = 100 * _rma(np.where(np.isnan(U), np.nan, np.where((U > D) & (U > 0), U, 0)), 14) / trd
        minus = 100 * _rma(np.where(np.isnan(D), np.nan, np.where((D > U) & (D > 0), D, 0)), 14) / trd
        total = plus + minus
        adx = 100 * _rma(abs(plus - minus) / np.where(total == 0, 1, total), 14)
        volume = v / pd.Series(v).rolling(20).mean().to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view
    crowd = np.full(n, np.nan)                  # 앞 100봉 중 ATR이 지금 이하인 봉 수
    w = windows(atr, 101)[13:]
    crowd[113:] = (w[:, :100] <= w[:, 100:]).sum(1)
    rank, ratio = np.full(n, -1), atr / c       # 같은 시간대 앞 20번 중 ATR 비율이 지금 이하인 수
    e = pd.DatetimeIndex(end, tz="UTC").tz_convert(ET)
    slot = np.asarray(e.hour * 60 + e.minute)
    for s in np.unique(slot):
        ix = np.flatnonzero((slot == s) & ~np.isnan(ratio))
        if len(ix) > 20:
            w = windows(ratio[ix], 21)
            rank[ix[20:]] = (w[:, :20] <= w[:, 20:]).sum(1)
    big = _bars(m, 240)
    k = big.index.to_numpy().searchsorted(end - 15 * MIN, "right") - 1
    side = np.sign(big.c.to_numpy(float) - _ema(big.c.tolist(), 50))
    bias = np.where(k < 0, 0, side[k])

    def score(g):
        trend = 7 * (g * (fast - mid) > 0) + 7 * (g * (mid - slow) > 0) + 6 * (g * (c - fast) > 0)
        spent = rsi >= 75 if g > 0 else rsi <= 25
        push = np.where(g * (rsi - 50) > 0, np.where(spent, 4, 10), 0) + 5 * (g * hist > 0) + 5 * (g * (hist - _prev(hist)) > 0)
        power = np.where(g * (plus - minus) > 0, np.where(adx >= 20, 20, 10), 0)
        flow = np.where(g * (c - o) > 0, np.where(volume >= 1.5, 20, np.where(volume >= 1, 12, 6)), 0)
        return trend + push + power + flow + np.where(g * bias == 1, 20, np.where(bias == 0, 10, 0))

    L, S, calm = score(1), score(-1), ~(crowd >= 90)
    slow5 = _prev(slow, n=5)
    rising, falling = (c > slow) & (slow > slow5) & (adx >= 20), (c < slow) & (slow < slow5) & (adx >= 20)
    buy = (L >= 70) & (_prev(L, 100) < 70) & ~falling & calm
    sell = (S >= 70) & (_prev(S, 100) < 70) & ~rising & calm
    return dict(end=end.tolist(), h=h.tolist(), l=l.tolist(), c=c.tolist(), atr=atr.tolist(), rank=rank.tolist(),
                buy=(buy & ~sell).tolist(), sell=(sell & ~buy).tolist())


def _on_screen(a):
    """화면에 LONG이 실제로 뜨는 봉의 끝 시각. 화면은 롱·숏을 합쳐 한 자리만 든다."""
    side, stop, goal, seen = 0, 0., 0., set()
    for t, h, l, c, r, rank, buy, sell in zip(*(a[k] for k in ("end", "h", "l", "c", "atr", "rank", "buy", "sell"))):
        if side and (l <= stop or h >= goal if side > 0 else h >= stop or l <= goal):
            side = 0
        if buy and side != 1:
            side, stop, goal = 1, c - (3 if rank >= 10 else 1.5) * r, c + 4.5 * r
            seen.add(t)
        elif sell and side != -1:
            side, stop, goal = -1, c + 1.5 * r, c - 4.5 * r
    return seen


def _astra(m, a, seen, start, only_seen):
    sells = [t for t, s in zip(a["end"], a["sell"]) if s]
    out, free = [], start
    for t, c, r, rank, buy in zip(*(a[k] for k in ("end", "c", "atr", "rank", "buy"))):
        if not buy or t < free or not _korea(t) or (only_seen and t not in seen):
            continue
        j = m.fill(t + MIN)
        s = bisect_right(sells, t)
        turn = sells[s] if s < len(sells) else NEVER
        if j is None or not _korea(m.t[j]) or m.t[j] >= turn:
            continue
        stop, goal, paid = c - (3 if rank >= 10 else 1.5) * r, c + 4.5 * r, m.o[j]
        if not stop < paid < goal:
            continue
        x, px, why = 0, None, "open"
        for q in range(j + 1, len(m.t)):
            u, o = m.t[q], m.o[q]
            if u >= turn + MIN and _korea(u) and m.ok[q]:
                x, px, why = u, o, "opposite"
            elif o <= stop or (m.l[q] <= stop and o < goal * TICK):
                x, px, why = u + MIN, min(o, stop), "stop"
            elif m.h[q] >= goal * TICK:
                x, px, why = u + MIN, o if o >= goal * TICK else goal, "target"
            else:
                continue
            break
        out.append(_row(t, m.t[j], x, paid, px, why, t in seen))
        free = x or NEVER
    return out


# ───────── 두 판 재생 ─────────
def play(bars, start, end, closes=None) -> list[dict]:
    """두 판의 거래를 판·지표·case·진입 순으로 낸다. 열린 거래는 exit=0, why='open', sold는 end까지의 마지막 가격."""
    start, end = int(start), int(end)
    tape = {s: _Tape(bars[s], s, end) for s in ("SOXS", "SOXL", "SOXX")}
    for s, m in tape.items():
        if m.t[0] > start - WARMUP:
            raise ValueError(f"{s} 1분봉은 시작일보다 30일 넘게 앞서야 합니다")
    five = {s: _five(tape[s]) for s in ("SOXS", "SOXL")}
    premise = _below_ema(tape["SOXX"], closes)
    rows = []
    for world, own, other in WORLDS:
        m, src, below = tape[own], tape[other], world == "S"
        ind = _indicators(m)
        seen = _on_screen(ind)
        chart = {"r1": _r1_chart(five[other], five[own], premise, below, start, end), "low": _low_chart(m, start),
                 "gap": _gap_chart(src, start), "day": _day_chart(m, start)}
        books = [(r, "lag1", _late(m, r, x, start)) for r, x in chart.items()]
        books += [("v3", "lag1", _v3(m, tape["SOXX"], ind, 1 if below else -1, start)),
                  ("astra", "lag1", _astra(m, ind, seen, start, False)), ("astra", "shown", _astra(m, ind, seen, start, True))]
        for rule, case, trades in sorted(books, key=lambda b: (RULES.index(b[0]), b[1])):
            for q in trades:
                sold = q["sold"] if q["exit"] else m.c[-1]
                rows.append({"world": world, "rule": rule, "case": case, **q, "sold": sold, "ret": sold / q["paid"] - 1})
    return rows
