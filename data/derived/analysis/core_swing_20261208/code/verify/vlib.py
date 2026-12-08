"""Stream V1 'verify' — independent re-implementation (does NOT import ema40/engine.py, combo, core_topn,
and does NOT use common.bars). Only common's constants (paths, windows, costs) and universe helper
(time_members) are reused.

Independent pieces
- minute loading straight from the four Alpaca parquet parts (later part wins on overlap);
- ET / KST clock from UTC epoch with an explicit DST table (no zoneinfo for the clock arithmetic);
- 40-minute bars by integer bucketing (reg anchored 09:30, ext anchored 04:00);
- EMA by explicit recursion (y0 = x0, y = a x + (1-a) y_prev, a = 2/(n+1));
- trade simulation as a bar-by-bar state machine with explicit pending orders
  (FLAT / PEND_IN / LONG / PEND_OUT), different structure from the A3 nested-loop engine.
"""
from __future__ import annotations

import functools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
import common as C  # noqa: E402  (constants + time_members only)

OUT = os.path.join(C.RESULTS, "verify")
CACHE = os.path.join(C.CACHE, "verify")
NS_MIN = 60_000_000_000
NS_HOUR = 60 * NS_MIN
NS_DAY = 24 * NS_HOUR

# US DST windows in UTC (2nd Sunday March 02:00 EST = 07:00Z, 1st Sunday Nov 02:00 EDT = 06:00Z)
DST = [(pd.Timestamp("2025-03-09 07:00", tz="UTC").value, pd.Timestamp("2025-11-02 06:00", tz="UTC").value),
       (pd.Timestamp("2026-03-08 07:00", tz="UTC").value, pd.Timestamp("2026-11-01 06:00", tz="UTC").value)]
# Exchange early closes inside the study window (NYSE 2026 calendar: day after Thanksgiving 13:00 ET).
HALF_DAYS = {"2025-12-24": 13 * 60, "2026-11-27": 13 * 60}


def et_offset_ns(utc_ns: np.ndarray) -> np.ndarray:
    off = np.full(utc_ns.shape, -5 * NS_HOUR, np.int64)
    for a, b in DST:
        off[(utc_ns >= a) & (utc_ns < b)] = -4 * NS_HOUR
    return off


def kst_hour(utc_ns: np.ndarray) -> np.ndarray:
    return ((utc_ns // NS_HOUR) + 9) % 24


def et_naive_to_utc(day: str, minute_of_day: int) -> int:
    """ET wall clock -> UTC ns via the DST table (iterate once: offset taken at the guessed instant)."""
    base = pd.Timestamp(day).value + minute_of_day * NS_MIN
    guess = base + 5 * NS_HOUR
    off = int(et_offset_ns(np.array([guess], np.int64))[0])
    return base - off


# ───────────────────────── minutes ─────────────────────────
# Known stitch artifact: SNDK minute parts before 2026-10-29 are NOT adjusted for the 8:1 split (ratio to the
# split-adjusted Yahoo close = 8.00 on every day through 10-28, 1.00 from 10-29). Used only by the sensitivity run.
SPLIT_FIX = {"SNDK": ("2026-10-29", 8.0)}


@functools.lru_cache(maxsize=256)
def load_minutes(sym: str, split_fix: bool = False) -> dict | None:
    frames = []
    for part in C.PARTS:
        p = os.path.join(C.ALP, part, f"{sym}.parquet")
        if os.path.exists(p):
            frames.append(pd.read_parquet(p, columns=["Open", "High", "Low", "Close", "Volume"]))
    if not frames:
        return None
    d = pd.concat(frames)
    utc = pd.DatetimeIndex(d.index).tz_convert("UTC").as_unit("ns").asi8
    order = np.argsort(utc, kind="stable")
    utc = utc[order]
    d = d.iloc[order]
    # later part wins on duplicates: positions are stable-sorted, so keep the LAST of each equal run
    last = np.r_[utc[1:] != utc[:-1], True]
    n_dup = int((~last).sum())
    utc = utc[last]
    d = d.iloc[np.flatnonzero(last)]
    lo = et_naive_to_utc(C.WARM, 0)
    hi = et_naive_to_utc(str((pd.Timestamp(C.END) + pd.Timedelta(days=1)).date()), 0)
    keep = (utc >= lo) & (utc < hi)
    utc = utc[keep]
    d = d.iloc[np.flatnonzero(keep)]
    et = utc + et_offset_ns(utc)
    px_scale = np.ones(len(utc))
    vol_scale = np.ones(len(utc))
    if split_fix and sym in SPLIT_FIX:
        day0, ratio = SPLIT_FIX[sym]
        before = (et // NS_DAY) < pd.Timestamp(day0).value // NS_DAY
        px_scale[before] = 1.0 / ratio
        vol_scale[before] = ratio
    M = {
        "ts": utc,
        "o": d["Open"].to_numpy(float) * px_scale, "h": d["High"].to_numpy(float) * px_scale,
        "l": d["Low"].to_numpy(float) * px_scale, "c": d["Close"].to_numpy(float) * px_scale,
        "v": d["Volume"].to_numpy(float) * vol_scale,
        "day": et // NS_DAY, "mod": ((et % NS_DAY) // NS_MIN).astype(np.int64),
        "kst_h": kst_hour(utc), "n_dup": n_dup,
    }
    return M


def truncate(M: dict, last_day: str) -> dict:
    dd = pd.Timestamp(last_day).value // NS_DAY
    k = M["day"] <= dd
    return {key: (val[k] if isinstance(val, np.ndarray) else val) for key, val in M.items()}


def day_str(d: int) -> str:
    return str(pd.Timestamp(int(d) * NS_DAY).date())


def reg_close_mod(M: dict, halfday: bool) -> np.ndarray:
    """per-minute regular-session close (minute of day)."""
    out = np.full(M["day"].shape, 960, np.int64)
    if halfday:
        for d, m in HALF_DAYS.items():
            out[M["day"] == pd.Timestamp(d).value // NS_DAY] = m
    return out


def masks(M: dict, halfday: bool = False) -> dict:
    mod = M["mod"]
    reg = (mod >= 570) & (mod < reg_close_mod(M, halfday))
    ext = (mod >= 240) & (mod < 1200)
    x1 = ext & (M["kst_h"] >= 8)
    return {"reg": reg, "ext": ext, "x1": x1}


# ───────────────────────── 40-minute bars ─────────────────────────
def build_bars(M: dict, sess: str, tf: int = 40, halfday: bool = False) -> dict:
    mk = masks(M, halfday)
    sel = mk["reg"] if sess == "reg" else mk["ext"]
    idx = np.flatnonzero(sel)
    start = 570 if sess == "reg" else 240
    day = M["day"][idx]
    mod = M["mod"][idx]
    slot = (mod - start) // tf
    key = day * 10_000 + slot
    brk = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    o = M["o"][idx][brk]
    h = np.maximum.reduceat(M["h"][idx], brk)
    lo = np.minimum.reduceat(M["l"][idx], brk)
    ends = np.r_[brk[1:], len(idx)] - 1
    c = M["c"][idx][ends]
    v = np.add.reduceat(M["v"][idx], brk)
    bday = day[brk]
    bstart = start + slot[brk] * tf
    if sess == "reg":
        cl = reg_close_mod(M, halfday)[idx][brk]
    else:
        cl = np.full(len(brk), 1200, np.int64)
    bend_mod = np.minimum(bstart + tf, cl)
    # bar end as UTC ns: ET wall clock -> UTC using the offset of the bar's first minute
    off = et_offset_ns(M["ts"][idx][brk])
    end_utc = bday * NS_DAY + bend_mod * NS_MIN - off
    start_utc = bday * NS_DAY + bstart * NS_MIN - off
    return {"o": o, "h": h, "l": lo, "c": c, "v": v, "day": bday, "start": start_utc, "end": end_utc}


def ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1.0)
    y = np.empty_like(x)
    prev = x[0]
    for i in range(len(x)):
        prev = x[i] if i == 0 else a * x[i] + (1.0 - a) * prev
        y[i] = prev
    return y


# ───────────────────────── state-machine trade simulator ─────────────────────────
FIRST_DAY = pd.Timestamp(C.FIRST).value // NS_DAY


class Fills:
    def __init__(self, M: dict, allowed: np.ndarray, ext_mask: np.ndarray):
        self.ts = M["ts"]
        self.pos = np.flatnonzero(allowed)
        self.pos_ext = np.flatnonzero(ext_mask)

    def next_at(self, t_ns: int) -> int:
        """first allowed minute index with ts >= t_ns (or -1)."""
        i = np.searchsorted(self.ts, t_ns, side="left")
        j = np.searchsorted(self.pos, i)
        return int(self.pos[j]) if j < len(self.pos) else -1

    def next_ext(self, t_ns: int) -> int:
        i = np.searchsorted(self.ts, t_ns, side="left")
        j = np.searchsorted(self.pos_ext, i)
        return int(self.pos_ext[j]) if j < len(self.pos_ext) else -1


def run_rule(sym: str, M: dict, B: dict, *, L=60, F=10, S=25, d=0.005, exe="X0", sess="reg", cond="B",
             member=None, halfday=False, cost_reg=C.COST_REG, cost_ext=C.COST_EXT, cache=None) -> list[dict]:
    close = B["c"]
    cache = {} if cache is None else cache

    def E(n):
        if ("ema", n) not in cache:
            cache[("ema", n)] = ema(close, n)
        return cache[("ema", n)]
    ef, es, el = E(F), E(S), E(L)
    cross = np.zeros(len(close), bool)
    cross[1:] = (ef[1:] > es[1:]) & (ef[:-1] <= es[:-1])
    if cond in ("B", "BB"):                          # BB == B on a cross bar (ef<close... see A3 note); tested as B
        opp = cross & (close < el) if cond == "B" else cross & (close < el) & (ef < el) & (es < el)
    elif cond == "N":
        opp = cross
    elif cond == "A":
        opp = cross & (close > el)
    else:
        raise ValueError(cond)                       # opp = entry signal regardless of universe/start date
    ent = opp & (B["day"] >= FIRST_DAY)
    if member is not None:
        if "member" not in cache:
            mem = {int(x): bool(member(sym, day_str(x))) for x in np.unique(B["day"])}
            cache["member"] = np.array([mem[int(x)] for x in B["day"]], bool)
        ent = ent & cache["member"]
    exs = ef < es * (1.0 - d)
    if ("masks", halfday) not in cache:
        cache[("masks", halfday)] = masks(M, halfday)
    mk = cache[("masks", halfday)]
    if exe == "X1":
        allowed = mk["x1"]
    else:
        allowed = mk["reg"] if sess == "reg" else mk["ext"]
    fills = Fills(M, allowed, mk["ext"])
    reg_flag = mk["reg"]
    be = B["end"]
    trades = []
    state, pend_fill, pend_sig = "FLAT", -1, -1
    cur = None

    def finish_entry(t_sig, mf):
        return {"symbol": sym, "entry_sig": int(t_sig), "entry_m": mf, "entry_fill": int(M["ts"][mf]),
                "entry_px": float(M["o"][mf]), "delayed": bool(exe == "X1" and mf != fills.next_ext(t_sig))}

    def close_trade(tr, mx, t_sig, reason):
        tr.update({"exit_sig": t_sig, "exit_m": mx, "exit_fill": int(M["ts"][mx]),
                   "exit_px": float(M["c"][mx] if reason == "mtm" else M["o"][mx]), "reason": reason})
        ce = cost_reg if reg_flag[tr["entry_m"]] else cost_ext
        cx = cost_reg if reg_flag[mx] else cost_ext
        tr["ce"], tr["cx"] = ce, cx
        tr["gross"] = tr["exit_px"] / tr["entry_px"] - 1
        tr["net"] = tr["exit_px"] * (1 - cx) / (tr["entry_px"] * (1 + ce)) - 1
        tr["entry_ext"], tr["exit_ext"] = (not reg_flag[tr["entry_m"]]), (not reg_flag[mx])
        tr["bars_held"] = int(np.searchsorted(be, M["ts"][mx], side="right")
                              - np.searchsorted(be, tr["entry_fill"], side="right"))
        trades.append(tr)

    for t in range(len(be)):
        # 1) pending orders whose fill minute is strictly before this bar's end execute first
        if state == "PEND_IN" and M["ts"][pend_fill] < be[t]:
            cur = finish_entry(pend_sig, pend_fill)
            state = "LONG"
        elif state == "PEND_OUT" and M["ts"][pend_fill] < be[t]:
            close_trade(cur, pend_fill, pend_sig, "signal")
            cur, state = None, "FLAT"
        # 2) signals of bar t (known at be[t])
        if state == "FLAT":
            if ent[t]:
                mf = fills.next_at(be[t])
                if mf < 0:
                    break
                state, pend_fill, pend_sig = "PEND_IN", mf, be[t]
        elif state == "PEND_IN":
            if exs[t]:                       # exit signal before the entry filled -> cancel entry
                state = "FLAT"
        elif state == "LONG":
            if exs[t]:
                mx = fills.next_at(be[t])
                if mx < 0:
                    break
                state, pend_fill, pend_sig = "PEND_OUT", mx, be[t]
        elif state == "PEND_OUT":
            if opp[t]:                       # new entry signal before the exit filled -> keep holding
                state = "LONG"
    # end of bars: resolve what is pending
    if state == "PEND_IN":
        cur = finish_entry(pend_sig, pend_fill)
        state = "LONG"
    if state == "PEND_OUT":
        close_trade(cur, pend_fill, pend_sig, "signal")
        cur, state = None, "FLAT"
    if state == "LONG" and cur is not None:
        regs = np.flatnonzero(reg_flag)
        mx = int(regs[-1]) if len(regs) and regs[-1] > cur["entry_m"] else len(M["ts"]) - 1
        close_trade(cur, mx, None, "mtm")
    return trades


def trades_frame(rows: list[dict]) -> pd.DataFrame:
    cols = ["symbol", "entry_sig", "entry_fill", "entry_px", "exit_sig", "exit_fill", "exit_px", "reason",
            "bars_held", "gross", "net", "ce", "cx", "entry_ext", "exit_ext", "delayed"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols]


def ns_to_et(ns) -> pd.Series:
    arr = np.asarray(ns, dtype=object)
    vals = [pd.NaT if (v is None or (isinstance(v, float) and np.isnan(v))) else pd.Timestamp(int(v), unit="ns", tz="UTC")
            for v in arr]
    return pd.Series(pd.DatetimeIndex(vals).tz_convert(C.ET))


def time_member(sym: str, day: str) -> bool:
    return sym in C.time_members(day)


def window_ret(days: list[str], close: np.ndarray, name: str) -> dict | None:
    a, b = C.WINDOWS[name]
    idx = [i for i, d in enumerate(days) if a <= d <= b]
    if not idx:
        return None
    i0, i1 = idx[0], idx[-1]
    start = 1.0 if i0 == 0 else close[i0 - 1]
    curve = np.r_[start, close[i0:i1 + 1]]
    return {"ret": float(curve[-1] / curve[0] - 1),
            "mdd": float((curve / np.maximum.accumulate(curve) - 1).min())}
