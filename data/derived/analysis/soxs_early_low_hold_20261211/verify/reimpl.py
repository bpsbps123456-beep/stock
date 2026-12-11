"""Independent re-implementation from BRIEF.md only (no study code read).

W=90, close-confirmation trigger, entry = next actual 1-min bar open (<=15:59 bar).
Cells X in {3,6,10}% x exits {C0,A0,O1,C1}; N = same month other days, same ET minute
open, same exit (prev month added if other days < 10). Pool = full regular days
2025-01-02..2026-12-09 (12/10 only as next-day exit for 12/9 and as the example).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import exchange_calendars as xc

ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / "data/derived/analysis"
OUT = Path(__file__).resolve().parent / "reimpl.json"
ET = "America/New_York"

a = pd.read_parquet(BASE / "soxs_minute_run_20261211/cache/m1_SOXS.parquet")
b = pd.read_parquet(BASE / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")
df = pd.concat([a, b]).sort_values("start")
df = df[df.feed == "sip"].drop_duplicates("start", keep="last").set_index("start")

cal = xc.get_calendar("XNYS")
sched = cal.schedule.loc["2025-01-02":"2026-12-10"]

days = {}  # date -> dict
for d, row in sched.iterrows():
    o, c = row["open"], row["close"]
    reg = df[(df.index >= o) & (df.index < c)]
    exp = int((c - o).total_seconds() // 60)
    half = c.tz_convert(ET).hour != 16
    full = (not half) and len(reg) >= exp - 5
    auction = df.loc[c, "open"] if c in df.index else reg["close"].iloc[-1]
    ah_end = c + pd.Timedelta(hours=4)
    ah = df[(df.index >= c) & (df.index < ah_end)]
    a0 = ah["close"].iloc[-1] if len(ah) else auction
    off = ((reg.index - o) / pd.Timedelta(minutes=1)).astype(int).to_numpy()
    days[d.date()] = dict(
        open_ts=o, close_ts=c, half=half, full=full, off=off,
        o=reg["open"].to_numpy(), h=reg["high"].to_numpy(), l=reg["low"].to_numpy(),
        c=reg["close"].to_numpy(), et=[t.tz_convert(ET).strftime("%H:%M") for t in reg.index],
        C0=float(auction), A0=float(a0), first_open=float(reg["open"].iloc[0]),
    )

dates = sorted(days)
nxt = {dates[k]: dates[k + 1] for k in range(len(dates) - 1)}
for d in dates[:-1]:
    n = days[nxt[d]]
    days[d]["O1"] = n["first_open"]
    days[d]["C1"] = n["C0"]

POOL_END = pd.Timestamp("2026-12-09").date()
pool = [d for d in dates if days[d]["full"] and d <= POOL_END]
by_month = {}
for d in pool:
    by_month.setdefault((d.year, d.month), []).append(d)

EXITS = ["C0", "A0", "O1", "C1"]


def null_days(d):
    ym = (d.year, d.month)
    others = [x for x in by_month.get(ym, []) if x != d]
    if len(others) < 10:
        py, pm = (d.year, d.month - 1) if d.month > 1 else (d.year - 1, 12)
        others = others + by_month.get((py, pm), [])
    return others


# minute open lookup per day
open_at = {d: dict(zip(days[d]["off"], days[d]["o"])) for d in dates}


def null_mean(d, minute, ex):
    vals = []
    for x in null_days(d):
        p = open_at[x].get(minute)
        if p is None or ex not in days[x]:
            continue
        vals.append(days[x][ex] / p - 1)
    return float(np.mean(vals)) if vals else np.nan


def find_signal(dd, X, W=90, mode="close", dip=None):
    """Return (sig_idx, entry_idx, entry_price, low) or None."""
    o, h, l, c, off = dd["o"], dd["h"], dd["l"], dd["c"], dd["off"]
    rl, lb = np.inf, None
    for i in range(len(c)):
        prev_rl, prev_lb = rl, lb
        if l[i] < rl:
            rl, lb = l[i], off[i]
        if mode == "touch":
            if i == 0 or prev_lb is None or prev_lb > W - 1:
                if lb is not None and lb > W - 1:
                    return None
                continue
            line = prev_rl * (1 + X)
            if h[i] >= line:
                return (i, i, max(o[i], line), prev_rl)
            if lb > W - 1:
                return None
            continue
        if lb > W - 1:
            return None
        if c[i] >= rl * (1 + X):
            if i + 1 >= len(c):
                return None  # no regular bar after signal
            return (i, i + 1, o[i + 1], rl)
    return None


def run(X, mode="close", W=90, start="2026-07-01", end="2026-12-09"):
    s, e = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    rows = []
    for d in dates:
        if d < s or d > e or not days[d]["full"]:
            continue
        dd = days[d]
        sig = find_signal(dd, X, W, mode)
        if sig is None:
            continue
        si, ei, p0, low = sig
        minute = int(dd["off"][ei])
        r = dict(date=str(d), X=X, sig_et=dd["et"][si], entry_et=dd["et"][ei], p0=float(p0),
                 low=float(low), dip=bool(low <= dd["first_open"] * 0.97))
        for ex in EXITS:
            R = dd[ex] / p0 - 1
            N = null_mean(d, minute, ex)
            r["R_" + ex], r["N_" + ex], r["E_" + ex] = float(R), N, float(R - N)
        rows.append(r)
    return rows


def stats(rows, ex, period):
    lim = {"H2": ("2026-07-01", "2026-12-09"), "A": ("2026-07-01", "2026-09-30"),
           "Q4": ("2026-10-01", "2026-12-09")}[period]
    sel = [r for r in rows if lim[0] <= r["date"] <= lim[1]]
    if not sel:
        return dict(n=0)
    return dict(n=len(sel), R=float(np.mean([r["R_" + ex] for r in sel])),
                N=float(np.mean([r["N_" + ex] for r in sel])),
                E=float(np.mean([r["E_" + ex] for r in sel])))


result = {"cells": {}, "events": {}}
for X in (0.03, 0.05, 0.06, 0.10):
    rows = run(X)
    result["events"][f"X{round(X*100)}"] = rows
    if X == 0.05:
        continue
    for ex in EXITS:
        result["cells"][f"X{round(X*100)}|{ex}"] = {p: stats(rows, ex, p) for p in ("H2", "A", "Q4")}

touch = run(0.06, mode="touch")
result["touch_X6_C0"] = {p: stats(touch, "C0", p) for p in ("H2", "A", "Q4")}
result["events"]["touch_X6"] = touch
dip = [r for r in result["events"]["X6"] if r["dip"]]
result["dip_X6_C0"] = {p: stats(dip, "C0", p) for p in ("H2", "A", "Q4")}

# 12/10 example
d = pd.Timestamp("2026-12-10").date()
dd = days[d]
first90 = dd["off"] <= 89
k = int(np.argmin(np.where(first90, dd["l"], np.inf)))
ex = dict(date=str(d), open=float(dd["first_open"]), low90=float(dd["l"][k]), low90_et=dd["et"][k],
          C0=dd["C0"], A0=dd["A0"])
sig = find_signal(dd, 0.05)
if sig:
    si, ei, p0, low = sig
    ex.update(X5_sig_et=dd["et"][si], X5_entry_et=dd["et"][ei], X5_p0=float(p0),
              X5_R_C0=float(dd["C0"] / p0 - 1), X5_R_A0=float(dd["A0"] / p0 - 1),
              X5_N_C0=null_mean(d, int(dd["off"][ei]), "C0"))
result["example"] = ex

OUT.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
for k, v in result["cells"].items():
    print(k, {p: {kk: (round(vv * 100, 3) if kk != "n" else vv) for kk, vv in s.items()} for p, s in v.items()})
print("touch", result["touch_X6_C0"])
print("dip", result["dip_X6_C0"])
print("example", ex)
