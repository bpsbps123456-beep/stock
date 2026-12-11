"""SOXS 신호는 원본 엔진으로 만들고 한 자리 체결 시점을 기록한다."""
from functools import cache
from pathlib import Path
import sys

import numba as nb
import numpy as np
import pandas as pd

from rules import CANDIDATES, MINUTE, OPEN, atoms, grid

CANDS = Path(__file__).resolve().parents[1]
ANALYSIS = CANDS.parents[1]
REPO = ANALYSIS.parents[2]
SOURCE = ANALYSIS / MINUTE
SOXS = SOURCE / "cache/m1_SOXS.parquet"
SOXX = SOURCE / "cache/m1_SOXX.parquet"
DELTA = ANALYSIS / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet"

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SOURCE / "code"))
sys.path.insert(0, str(ANALYSIS / OPEN / "code"))
import engine as E
import breakout as B

ET, KST = E.ET, E.KST
MIN = E.NS_MIN
ORIG_END = E.END_NS
END = pd.Timestamp("2026-12-10 20:00", tz=ET).value
PENDING = np.iinfo(np.int64).max


def stamp(date):
    return pd.Timestamp(date, tz=ET).value


def entries(t, ent, ex, ready, r, px, out):
    return pd.DataFrame(dict(signal=t, entry=ent, exit=ex, ready=ready, ret=r, entry_px=px, kind=out))


@nb.njit(cache=True)
def _sequence(entry, signal, ready, earliest):
    idx = np.empty(len(entry), np.int64)
    n = 0
    for i in range(len(entry)):
        if signal[i] < earliest or entry[i] < earliest:
            continue
        idx[n] = i
        n += 1
        earliest = ready[i]
    return idx[:n]


def choose(raw, start, end, flat_at=None, earliest=-1):
    """구간 첫 신호부터 순차 진입. 학습에서는 종료 시각까지 완료한 거래만 사용한다."""
    scoped = raw.loc[(raw.signal >= start) & (raw.entry >= start) & (raw.entry < end)]
    idx = _sequence(scoped.entry.to_numpy(), scoped.signal.to_numpy(), scoped.ready.to_numpy(), earliest)
    selected = scoped.iloc[idx]
    if flat_at is not None:
        selected = selected.loc[selected.ready <= flat_at]
    return selected


@nb.njit(cache=True)
def _scan(j, scan_end, px, o, h, lo, tp, sl, touch):
    for k in range(len(j)):
        entry = o[j[k]]
        up = entry * (1.0 + tp)
        down = entry * (1.0 - sl)
        for i in range(j[k], scan_end[k]):
            if sl > 0 and lo[i] <= down:
                px[k] = min(o[i], down)
                yield k, i, 2
                break
            if h[i] >= up * touch:
                px[k] = up
                yield k, i, 1
                break


def minute_outcomes(m, t, j, params, cutoff, legacy=False):
    ns, o, h, lo, c = (m[k] for k in ("ns", "o", "h", "l", "c"))
    started = ns[j]
    deadline = params["deadline"]
    if deadline == "KEND":
        end = m["kend"][j]
        auction = False
    else:
        close = E.session_closes()
        end = close[np.searchsorted(close, started, "right") + int(deadline == "C1")]
        auction = True
    stop = np.minimum(np.searchsorted(ns, end), np.searchsorted(ns, cutoff))
    settled = (end < cutoff) if auction else (end <= cutoff)
    if auction:
        px, bar = E.auction_price(m, np.minimum(end, cutoff))  # legacy 원본의 자료끝 대체가도 복원
    else:
        bar = np.maximum(stop - 1, j)
        px = c[bar].copy()
    result_ts = np.where(auction, end, ns[bar] + MIN)
    if legacy:
        result_ts = ns[bar].copy()
        px = px.copy()
    elif not settled.all():
        px[~settled] = np.nan
        result_ts[~settled] = PENDING
    ready = np.where(result_ts != PENDING, result_ts, PENDING)
    if auction and not legacy:
        ready[settled] += 1  # 경매 청산과 같은 시각의 신호를 건너뛴다.
    kind = np.where(settled | legacy, 0, -1)
    for k, i, flag in _scan(j, stop, px, o, h, lo, params["tp"], params.get("sl", 0.), E.TOUCH):
        kind[k] = flag
        result_ts[k] = ns[i] if legacy else ns[i] + MIN
        ready[k] = result_ts[k]
    if legacy:
        ready = result_ts + MIN   # 원래는 청산 봉과 같은 진입 봉만 금지
        t = started               # 원본 순차 회계는 방아쇠 대신 진입 봉을 비교
    ret = px / o[j] - 1.
    if legacy:
        ret[kind == 1] = params["tp"]
        ret = ret.astype(np.float32).astype(float)
    return entries(t, started, result_ts, ready, ret, o[j], kind)


def extend_minute(original, delta):
    ns = delta["start"].dt.as_unit("ns").astype("int64").to_numpy()
    assert np.all(np.diff(ns) > 0) and ns[0] >= ORIG_END and ns[-1] + MIN == END
    kst = delta["start"].dt.tz_convert(KST)
    local = delta["start"].dt.tz_convert(ET)
    hours = kst.dt.hour.to_numpy()
    new = dict(ns=ns, o=delta["open"], h=delta["high"], l=delta["low"], c=delta["close"],
               enter=np.ones(len(ns), bool), window=hours >= 8, khour=hours,
               kend=(kst.dt.normalize() + pd.Timedelta(days=1)).dt.as_unit("ns").astype("int64"),
               month=(local.dt.year - 2025) * 12 + local.dt.month - 1)
    combined = {key: np.concatenate([original[key], values]) for key, values in new.items()}
    combined["n"] = len(combined["ns"])
    return combined


def regular_sessions(frame, last_day):
    """원본과 같이 반일장을 빼고 16:00 SIP 봉 시가를 종가 경매가로 쓴다."""
    import exchange_calendars as xc

    sip = frame[frame.feed == "sip"]
    ns = sip["start"].dt.as_unit("ns").astype("int64").to_numpy()
    columns = [sip[k].to_numpy(float) for k in ("open", "high", "low", "close")]
    sch = xc.get_calendar("XNYS").schedule.loc["2026-01-02":last_day]
    sch = sch.loc[(sch["close"] - sch["open"]) == pd.Timedelta(minutes=B.NB)]
    dates = pd.to_datetime(np.array(sch.index.date))
    opens = sch["open"].dt.as_unit("ns").astype("int64").to_numpy()
    result = dict(dates=dates, open_ns=opens)
    result.update({k: np.full((len(opens), B.NB + 1), np.nan) for k in "OHLC"})
    keep = np.zeros(len(opens), bool)
    nxt = np.full((len(opens), B.NB + 1), -1, int)
    for day, ts in enumerate(opens):
        a, b = np.searchsorted(ns, (ts, ts + B.NB * MIN))
        positions = (ns[a:b] - ts) // MIN
        if len(positions) < 300 or positions[0] != 0:
            continue
        keep[day] = True
        settle = columns[0][b] if b < len(ns) and ns[b] == ts + B.NB * MIN else columns[3][b - 1]
        for key, col in zip("OHLC", columns):
            result[key][day, positions] = col[a:b]
            result[key][day, B.NB] = settle
        avail = np.searchsorted(positions, np.arange(B.NB))
        nxt[day, :B.NB] = np.r_[positions, -1][avail]
    result["nxt"] = nxt
    result = {key: val[keep] for key, val in result.items()}
    result["HM"] = np.maximum.accumulate(np.nan_to_num(result["H"][:, :B.NB], nan=-np.inf), axis=1)
    return result


def regular_outcomes(data, label, p):
    if label == "시가 회복":
        ev = B.detect(data, ("OPEN", p["drop"]), days=np.arange(len(data["dates"])), shift=p["shift"])
    else:
        a = B.A
        start = a.START
        a.START = "2026-01-02"
        try:
            ev = a.detect(data, p["drop"], p["rebound"])
        finally:
            a.START = start
    day, j = ev["day"], ev["j"]
    start = data["open_ns"][day]
    ex = start + B.NB * MIN
    px = data["O"][day, B.NB].copy()
    kind = np.zeros(len(j), int)
    for q, (d, i) in enumerate(zip(day, j)):
        if "tp" not in p:
            break
        price = ev["p0"][q]
        up, down = price * (1. + p["tp"]), price * (1. - p["sl"])
        highs, lows = data["H"][d, i:], data["L"][d, i:]
        roof = np.flatnonzero(highs >= up)
        floor = np.flatnonzero(lows <= down)
        u = int(roof[0]) if len(roof) else len(highs)
        f = int(floor[0]) if len(floor) else len(lows)
        if f <= u and f < len(lows):
            px[q] = min(data["O"][d, i + f], down)
            k, flag = i + f, 2
        elif u < len(highs):
            px[q] = max(data["O"][d, i + u], up)
            k, flag = i + u, 1
        else:
            continue
        ex[q] = start[q] + min(k + 1, B.NB) * MIN
        kind[q] = flag
    return entries(start + (ev["sig"] + 1) * MIN, start + j * MIN, ex, ex + 1,
                   px / ev["p0"] - 1., ev["p0"], kind)


class Research:
    def __init__(self):
        self.original = E.load_1m("SOXS")
        self.regime = E.soxx_regime()  # SOXX 자료가 있는 12/9 종가까지
        delta = pd.read_parquet(DELTA).sort_values("start")
        self.minute = extend_minute(self.original, delta)
        self.regular = regular_sessions(pd.concat([pd.read_parquet(SOXS), delta]), "2026-12-10")
        close = E.session_closes()
        self.closes = close[(close >= stamp("2026-01-02")) & (close < END)]
        self.marks = E.auction_price(self.minute, self.closes)[0]
        specs = list(E.ATOMS)
        for spec in CANDIDATES.values():
            if spec["source"] == MINUTE:
                for p in grid(spec):
                    trigger, filters, _ = atoms(spec["label"], p)
                    for _, atom in [trigger, *filters]:
                        if atom not in specs:
                            specs.append(atom)
        E.ATOMS, E.NA = specs, len(specs)
        self.atom_id = {atom: idx for idx, atom in enumerate(specs)}
        self.features = {}
        for legacy, m in ((True, self.original), (False, self.minute)):
            E._M1["SOXS"] = m
            for tf in E.TFS:
                bars = E.tf_bars(tf)
                self.features[legacy, tf] = (bars, *E.atom_states(bars))
        E._M1["SOXS"] = self.original

    @cache
    def signals(self, trigger, filters, context, legacy):
        tf, atom = trigger
        bars, _, event = self.features[legacy, tf]
        cutoff = ORIG_END if legacy else END
        t = bars["end"][event[:, self.atom_id[atom]]]
        t = t[(t >= stamp("2026-01-02")) & (t < cutoff)]
        ok = np.ones(len(t), bool)
        for tf, atom in filters:
            other, states, _ = self.features[legacy, tf]
            ok &= E.asof_states(other, states[:, self.atom_id[atom]], t)
        if context:
            close, below = self.regime
            index = np.searchsorted(close, t, "right") - 1
            allowed = below[np.maximum(index, 0)] == (context == 1)
            next_close = E.session_closes()[np.searchsorted(E.session_closes(), close[-1], "right")]
            ok &= (index >= 0) & allowed & (t < next_close)
        t = t[ok]
        m = self.original if legacy else self.minute
        E.END_NS = cutoff
        try:
            j = E.entry_index(m, t)
        finally:
            E.END_NS = ORIG_END
        return t[j >= 0], j[j >= 0]

    def run(self, spec, params, legacy=False):
        label = spec["label"]
        if spec["source"] != MINUTE:
            raw = regular_outcomes(self.regular, label, params)
            return raw.loc[raw.entry < ORIG_END] if legacy else raw
        trig, cond, context = atoms(label, params)
        t, j = self.signals(trig, tuple(cond), context, legacy)
        m, end = (self.original, ORIG_END) if legacy else (self.minute, END)
        return minute_outcomes(m, t, j, params, end, legacy)

