"""Independent reimplementation of BRIEF §5 item 3 (verification subset), written from BRIEF.md only.

Main variant: 51-ticker universe, open->open execution, cost 0%.
Signals {S0 W3, S0 W5, S3 15m W3, S3 60m W5, S6 15m W2, S6 60m W5, S7 40m W3, S2 60m W5} x K {1,3}, TOP only,
plus universe EW and META16 (rolling selection, M=20, score = cumulative return of entry dates d-M-1..d-2).

Style: explicit per-session / per-ticker loops (deliberately different from a vectorised engine).
Run:  py data/derived/analysis/semi_rs_20261218/code/indep/indep_subset.py
"""
import json
import math
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

CACHE = os.path.join(F, "cache", "sip5m")
OUT = os.path.join(F, "results", "indep")

OPEN_MIN = 9 * 60 + 30            # 09:30 ET
FULL_END = 16 * 60                # 16:00 ET
EARLY_CLOSE = {date(2026, 11, 27): 13 * 60}   # BRIEF §1: early close 11/27 -> regular slots 09:30..12:55
BAR_LEN = {"15m": 15, "40m": 40, "60m": 60, "240m": 240, "1d": None}
BARS_PER_DAY = {"15m": 26, "40m": 10, "60m": 7, "240m": 2, "1d": 1}

# (code, bar, W) of the 8 verification signals
SIGNALS = [
    ("S0", "na", 3), ("S0", "na", 5),
    ("S3", "15m", 3), ("S3", "60m", 5),
    ("S6", "15m", 2), ("S6", "60m", 5),
    ("S7", "40m", 3), ("S2", "60m", 5),
]
KS = [1, 3]
M = 20
S0_BAR = "1d"   # S0 benchmark term computed on daily bars (ranking is invariant to this choice, see notes)


def sig_name(code, bar, w):
    return f"{code}|{bar}|W{w}"


def cfg_name(code, bar, w, k, side="TOP"):
    return f"{code}|{bar}|W{w}|K{k}|{side}"


# ----------------------------------------------------------------------------------------------
# calendar
# ----------------------------------------------------------------------------------------------
def minute_of_day(idx):
    return np.asarray(idx.hour * 60 + idx.minute)


def load_sessions():
    spy = pd.read_parquet(os.path.join(CACHE, "SPY.parquet"))
    m = minute_of_day(spy.index)
    reg = spy[(m >= OPEN_MIN) & (m < FULL_END)]
    return sorted(set(reg.index.date))


def session_end(d):
    return EARLY_CLOSE.get(d, FULL_END)


def slot_minutes(d):
    return list(range(OPEN_MIN, session_end(d), 5))


def group_last_slot(d, bar):
    """Indices (into slot_minutes(d)) of the last 5m slot of each grouped bar, in order."""
    mins = slot_minutes(d)
    if bar == "1d":
        return [len(mins) - 1]
    L = BAR_LEN[bar]
    last = {}
    for k, mm in enumerate(mins):
        g = (mm - OPEN_MIN) // L
        last[g] = k
    return [last[g] for g in sorted(last)]


# ----------------------------------------------------------------------------------------------
# per-ticker data: filled regular-session 5m closes, session open
# ----------------------------------------------------------------------------------------------
def load_ticker(t, sessions):
    df = pd.read_parquet(os.path.join(CACHE, f"{t}.parquet"))
    m = minute_of_day(df.index)
    dts = df.index.date
    close_v = df["Close"].to_numpy(dtype=float)
    open_v = df["Open"].to_numpy(dtype=float)
    by_day = {}
    for i in range(len(df)):
        d = dts[i]
        mm = int(m[i])
        if mm < OPEN_MIN or mm >= session_end(d):
            continue
        rec = by_day.setdefault(d, {"close": {}, "open": None, "open_min": None})
        rec["close"][mm] = close_v[i]
        if mm < OPEN_MIN + 30 and (rec["open_min"] is None or mm < rec["open_min"]):
            rec["open_min"] = mm
            rec["open"] = open_v[i]
    closes, opens = {}, {}
    carry = float("nan")
    for d in sessions:
        rec = by_day.get(d)
        if rec is None or not rec["close"]:
            closes[d] = None          # no regular bar at all -> ticker missing this session
            opens[d] = float("nan")
            continue
        arr = []
        for mm in slot_minutes(d):
            if mm in rec["close"]:
                carry = rec["close"][mm]
            arr.append(carry)         # empty slot -> previous close (across sessions)
        closes[d] = np.array(arr, dtype=float)
        opens[d] = rec["open"] if rec["open"] is not None else float("nan")
    return closes, opens


# ----------------------------------------------------------------------------------------------
# grouped bar panel per bar size: close matrix, returns, benchmark
# ----------------------------------------------------------------------------------------------
class Panel:
    def __init__(self, bar, sessions, tickers, closes):
        self.bar = bar
        rows_close = []
        self.sess_start, self.sess_end = [], []
        for d in sessions:
            gl = group_last_slot(d, bar)
            self.sess_start.append(len(rows_close))
            for k in gl:
                row = []
                for t in tickers:
                    arr = closes[t][d]
                    row.append(float("nan") if arr is None else arr[k])
                rows_close.append(row)
            self.sess_end.append(len(rows_close))
        C = np.array(rows_close, dtype=float)
        R = np.full_like(C, np.nan)
        R[1:] = C[1:] / C[:-1] - 1.0          # continuous across sessions: first bar vs previous session close
        B = np.full(len(C), np.nan)
        for b in range(len(C)):
            vals = R[b][~np.isnan(R[b])]
            if len(vals):
                B[b] = vals.mean()
        self.C, self.R, self.B = C, R, B

    def window(self, i, w, j):
        """Price path [pre-window close, bar closes...] and bar returns for ticker column j, window of w sessions
        ending at session index i. None if unavailable."""
        if i - w < 0:
            return None
        a = self.sess_start[i - w + 1]
        e = self.sess_end[i]
        if a - 1 < 0:
            return None
        P = self.C[a - 1:e, j]
        if np.isnan(P).any():
            return None
        r = self.R[a:e, j]
        rb = self.B[a:e]
        if np.isnan(r).any() or np.isnan(rb).any():
            return None
        return P, r, rb


def s1_slope(x, bpd):
    L = np.cumsum(x)
    k = np.arange(1, len(x) + 1, dtype=float)
    kc = k - k.mean()
    return float((kc * (L - L.mean())).sum() / (kc * kc).sum()) * bpd


def compute_signal(code, panel, i, w, j):
    win = panel.window(i, w, j)
    if win is None:
        return float("nan")
    P, r, rb = win
    x = np.log1p(r) - np.log1p(rb)
    if code == "S0":
        return float(x.sum())
    if code == "S3":
        up = rb > 0
        if up.sum() < 3:
            return float("nan")
        return float(r[up].sum() / rb[up].sum())
    if code == "S6":
        return float(math.log(P[-1] / P.min()))
    if code == "S7":
        lo_pos = int(np.argmin(P))
        lo = P[lo_pos]
        hi = P[:lo_pos + 1].max()
        if hi - lo < 0.005 * lo:
            return 1.5
        return float(min(max((P[-1] - lo) / (hi - lo), 0.0), 1.5))
    if code == "S2":
        if len(x) < 3:
            return float("nan")
        prev = panel.window(i - w, w, j)
        if prev is None:
            return float("nan")
        _, r0, rb0 = prev
        x0 = np.log1p(r0) - np.log1p(rb0)
        bpd = BARS_PER_DAY[panel.bar]
        return s1_slope(x, bpd) - s1_slope(x0, bpd)
    raise ValueError(code)


def main():
    os.makedirs(OUT, exist_ok=True)
    uni = universe()
    tickers = sorted(uni)
    assert len(tickers) == 51, len(tickers)
    sessions = load_sessions()
    N = len(sessions)

    closes, opens = {}, {}
    for t in tickers:
        closes[t], opens[t] = load_ticker(t, sessions)

    bars_needed = sorted({b for _, b, _ in SIGNALS if b != "na"} | {S0_BAR})
    panels = {b: Panel(b, sessions, tickers, closes) for b in bars_needed}

    # ---- signals: explicit loop over decision sessions and tickers
    s0_ws = sorted({w for _, _, w in SIGNALS} | {2})   # S0 for every W used, for tie-breaks
    sig_rows = []
    sig = {}    # (i, name) -> {ticker: value}
    s0 = {}     # (i, W) -> {ticker: value}
    for i in range(N):
        for w in s0_ws:
            s0[(i, w)] = {t: compute_signal("S0", panels[S0_BAR], i, w, j) for j, t in enumerate(tickers)}
        for code, bar, w in SIGNALS:
            nm = sig_name(code, bar, w)
            if code == "S0":
                sig[(i, nm)] = dict(s0[(i, w)])
            else:
                sig[(i, nm)] = {t: compute_signal(code, panels[bar], i, w, j) for j, t in enumerate(tickers)}
        for t in tickers:
            row = {"decision_date": pd.Timestamp(sessions[i]), "ticker": t}
            for code, bar, w in SIGNALS:
                row[sig_name(code, bar, w)] = sig[(i, sig_name(code, bar, w))][t]
            sig_rows.append(row)
    sig_df = pd.DataFrame(sig_rows).set_index(["decision_date", "ticker"]).sort_index()
    sig_df.to_parquet(os.path.join(OUT, "subset_signals.parquet"))

    # ---- holding returns per entry date d = session i+1 (decision i), exit at session i+2 open, last day at close
    def leg_return(t, ei):
        ent = opens[t][sessions[ei]]
        if ei + 1 < N:
            ex = opens[t][sessions[ei + 1]]
        else:
            arr = closes[t][sessions[ei]]
            ex = float("nan") if arr is None else arr[-1]
        if not (ent > 0) or not (ex > 0):
            return None
        return ex / ent - 1.0

    cfgs = [(code, bar, w, k) for code, bar, w in SIGNALS for k in KS]
    ids = [cfg_name(*c) for c in cfgs]
    entry_dates, ret_rows, hold_rows = [], [], []
    exit_missing = 0
    for i in range(N - 1):
        ei = i + 1
        d = sessions[ei]
        entry_dates.append(pd.Timestamp(d))
        row = {}
        for (code, bar, w, k), cid in zip(cfgs, ids):
            vals = sig[(i, sig_name(code, bar, w))]
            tie = s0[(i, w)]
            cand = [t for t in tickers if not np.isnan(vals[t])]
            cand.sort(key=lambda t: (-vals[t], -tie[t], t))
            top = cand[:k]
            legs = []
            for t in top:
                if not (opens[t][d] > 0):
                    continue           # no open -> drop, do not refill from next rank
                lr = leg_return(t, ei)
                if lr is None:
                    exit_missing += 1
                    continue
                legs.append((t, lr))
            row[cid] = float(np.mean([x for _, x in legs])) if legs else 0.0
            hold_rows.append({"entry_date": d.isoformat(), "config": cid,
                              "tickers": " ".join(t for t, _ in legs)})
        ew_legs = [leg_return(t, ei) for t in tickers if opens[t][d] > 0]
        ew_legs = [x for x in ew_legs if x is not None]
        row["EW"] = float(np.mean(ew_legs)) if ew_legs else 0.0
        ret_rows.append(row)
    R = pd.DataFrame(ret_rows, index=pd.DatetimeIndex(entry_dates, name="entry_date"))[ids + ["EW"]]

    # ---- META16 rolling selection
    meta = np.full(len(R), np.nan)
    choice_rows = []
    Rv = R[ids].to_numpy()
    for jx in range(len(R)):
        lo, hi = jx - M - 1, jx - 1          # entry dates d-M-1 .. d-2 inclusive -> slice [lo, hi)
        if lo < 0:
            continue
        best_id, best = None, None
        for c, cid in enumerate(ids):
            sc = float(np.prod(1.0 + Rv[lo:hi, c]) - 1.0)
            if best is None or sc > best or (sc == best and cid < best_id):
                best, best_id = sc, cid
        meta[jx] = Rv[jx, ids.index(best_id)]
        choice_rows.append({"entry_date": R.index[jx].date().isoformat(), "chosen_id": best_id,
                            "score": best})
    R["META16"] = meta
    R.to_parquet(os.path.join(OUT, "subset_returns.parquet"))
    pd.DataFrame(choice_rows).to_csv(os.path.join(OUT, "meta16_choice.csv"), index=False)
    pd.DataFrame(hold_rows).to_csv(os.path.join(OUT, "subset_holdings.csv"), index=False)

    # ---- summary
    def cum(a, b):
        s = R.loc[a:b]
        return {c: (None if s[c].isna().any() else round(float(np.prod(1 + s[c]) - 1), 6)) for c in R.columns}

    windows = {"back_2026-11-02_12-17": ("2026-11-02", "2026-12-17"),
               "front_2026-07-01_10-30": ("2026-07-01", "2026-10-30"),
               "recent_q_2026-10-01_12-17": ("2026-10-01", "2026-12-17"),
               "dec_2026-12-01_12-17": ("2026-12-01", "2026-12-17")}
    summary = {k: cum(*v) for k, v in windows.items()}
    notes = {
        "spec": "BRIEF.md §5 item 3 verification subset; appendix rules; main variant (51 tickers, open exec, cost 0)",
        "sessions": {"n": N, "first": sessions[0].isoformat(), "last": sessions[-1].isoformat(),
                     "rule": "days where SPY has a 5m bar starting in [09:30,16:00)"},
        "interpretations": [
            "Early close 2026-11-27: regular slots 09:30..12:55 (bar start < 13:00); post-13:00 SIP bars are extended hours and "
            "ignored; that day's close = 12:55 bar close. SPY has bars after 13:00 so the end time is hard-coded from BRIEF §1.",
            "Grouped bars: group k = [09:30+L*k, 09:30+L*(k+1)) clipped at session end; close = last (filled) 5m close in group. "
            "11/27 has 14 x15m, 6 x40m, 4 x60m bars.",
            "Fill: empty regular slot -> previous close carried across sessions; a session with no regular bar -> ticker missing "
            "(NaN close, so that bar and the next bar have NaN returns). Only CBRS pre-IPO is affected (no mid-sample gaps found).",
            "Window = last W sessions incl. t; requires the pre-window close (last close of session t-W) and all bar returns; "
            "S2 additionally requires the previous W-session window and its own pre-window close.",
            "S0 benchmark term computed on daily (1d) bars. Because sum(log(1+B)) is common to all tickers, the S0 cross-sectional "
            "ranking equals ranking by log(P_t close / P_{t-W} close) for any bar size; only the stored level differs.",
            "Tie-break: signal desc, then S0 of the same W desc, then ticker asc (S6 15m W2 uses S0 W2, computed internally, not "
            "stored as a column). Exact float equality only (relevant for S7 clipped 1.5).",
            "Open = Open of first 5m bar starting in [09:30,10:00). Entry at d open, exit at next session open; last entry date "
            "2026-12-17 exits at its 16:00 close (last regular 5m close). Top-K names without an entry open are dropped and the "
            "rest share equally; no signal -> cash 0%.",
            "EW = equal weight over all 51 tickers with an entry open on d (and an exit price), same open->open.",
            "Entry dates = sessions[1:]; configs hold cash (0%) on early dates before their signals exist. META16 starts once "
            "entry dates d-M-1..d-2 exist (M=20), i.e. from the 22nd entry date; ties -> lexicographically first id.",
            "META16 score = prod(1+r)-1 over the 20 entry dates d-21..d-2 (d-1 entry is not finished at t=d-1 close).",
        ],
        "exit_price_missing_legs_dropped": exit_missing,
        "cumulative_returns": summary,
        "meta16_choice_counts_back": pd.DataFrame(choice_rows).assign(
            entry_date=lambda x: pd.to_datetime(x.entry_date)).set_index("entry_date").loc["2026-11-02":"2026-12-17",
                                                                                       "chosen_id"].value_counts().to_dict(),
        "files": ["subset_returns.parquet", "meta16_choice.csv", "subset_signals.parquet", "subset_holdings.csv",
                  "notes.json"],
    }
    with open(os.path.join(OUT, "notes.json"), "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary["back_2026-11-02_12-17"], indent=1))
    print("META16 first:", choice_rows[0]["entry_date"] if choice_rows else None, "exit_missing", exit_missing)


if __name__ == "__main__":
    main()
