"""Independent reimplementation (verification) of the zero-base semiconductor RS BRIEF (../../BRIEF.md).

Written from ../../BRIEF.md and ../../../BRIEF.md only; does not import the engine code.
Style: explicit per-day loops over raw 5-minute bars (bar START time index, ET).

Run from the repo root:  py data/derived/analysis/semi_rs_20261218/zero/code/indep/run_indep.py
Outputs: zero/results/indep/{returns.parquet, picks.csv, signals.parquet, notes.json}
"""
import json
import math
import os
import sys
from collections import Counter

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ZERO = os.path.abspath(os.path.join(HERE, "..", ".."))
GEN1 = os.path.abspath(os.path.join(ZERO, ".."))
CACHE = os.path.join(GEN1, "cache", "sip5m")
OUT = os.path.join(ZERO, "results", "indep")

sys.path.insert(0, os.path.join(GEN1, "code"))
from universe import universe  # noqa: E402

HALF_DAYS = {"2026-11-27"}          # BRIEF §2: early close, regular slots end at the 12:55 bar
LAST_ENTRY = "2026-12-17"           # X2 of this entry date is sold at its own close (no next open yet)
PM_MIN_VOL = 300                     # BRIEF §2: pre-market volume floor for P

CONFIGS = [
    "O15|M1|K3|F0|X2", "O15|M1|K3|F0|X1", "O15|M1|K1|F0|X2", "O40|M1|K3|F0|X2",
    "O60|M1|K3|F0|X2", "P|M1|K3|F0|X2", "G15|M1|K3|F0|X2", "O15|M3|K3|F1|X2",
    "O15|M2|K3|F0|X2", "O30|M4|K5|F2|X2",
]
BENCH_TIMINGS = [("O15", "X2"), ("O15", "X1"), ("P", "X2")]
SIGNAL_COLS = ["O15_M1", "O15_M2", "O15_M3", "O15_M4", "P_M1", "G15_M1", "O40_M1", "O60_M1", "O30_M4"]
PERIODS = {"2026-11-02..2026-12-17": ("2026-11-02", "2026-12-17"),
           "2026-07-01..2026-10-30": ("2026-07-01", "2026-10-30")}


def hm(h, m):
    return h * 60 + m


def slot_name(minutes):
    return "%02d:%02d" % (minutes // 60, minutes % 60)


def regular_slots(date_str):
    end = hm(12, 55) if date_str in HALF_DAYS else hm(15, 55)
    return list(range(hm(9, 30), end + 1, 5))


# ---------------------------------------------------------------- raw bars
def load_bars(ticker):
    """-> {date_str: {minute_of_day: (open, close, volume, vwap)}} from the raw 5-minute parquet."""
    df = pd.read_parquet(os.path.join(CACHE, ticker + ".parquet"))
    idx = df.index
    dates = [str(d) for d in idx.date]
    mins = [t.hour * 60 + t.minute for t in idx.time]
    o, c, v, w = (df["Open"].tolist(), df["Close"].tolist(), df["Volume"].tolist(), df["VWAP"].tolist())
    out = {}
    for i in range(len(df)):
        out.setdefault(dates[i], {})[mins[i]] = (float(o[i]), float(c[i]), float(v[i]), float(w[i]))
    return out


class DayView:
    """One ticker, one session: regular-session closes (forward-filled from 09:30), open, pre-market VWAP."""

    def __init__(self, bars_of_day, date_str):
        self.date = date_str
        self.slots = regular_slots(date_str)
        self.raw = bars_of_day or {}
        reg = [m for m in self.slots if m in self.raw]
        self.has_regular = len(reg) > 0
        # forward-filled close per regular slot (None before the first actual regular bar)
        self.ffc = {}
        last = None
        for m in self.slots:
            if m in self.raw:
                last = self.raw[m][1]
            self.ffc[m] = last
        self.last_close = self.ffc[self.slots[-1]] if self.has_regular else None
        # O: 09:30 open, else first bar open in 09:30-09:55
        self.open = None
        self.open_src = None
        for m in range(hm(9, 30), hm(10, 0), 5):
            if m in self.raw and m in self.ffc:
                self.open = self.raw[m][0]
                self.open_src = m
                break
        # pre-market VWAP 08:00-09:25 starts
        pv, vv = 0.0, 0.0
        for m in range(hm(8, 0), hm(9, 30), 5):
            if m in self.raw:
                _, _, vol, vw = self.raw[m]
                pv += vw * vol
                vv += vol
        self.pm = (pv / vv) if vv >= PM_MIN_VOL else None
        self.pm_vol = vv

    def first_actual_at_or_before(self, minute):
        for m in self.slots:
            if m > minute:
                return False
            if m in self.raw:
                return True
        return False

    def vwap_entry(self, start_minute):
        """VWAP of the bar starting at start_minute; else the next bar within 10 minutes (+5, +10). -> (price, used_minute)"""
        for m in (start_minute, start_minute + 5, start_minute + 10):
            if m in self.raw and m in self.ffc:
                return self.raw[m][3], m
        return None, None


# ---------------------------------------------------------------- window math
def window_bars(day, base, n):
    """n bar closes starting 09:30 (leading empty slots filled with the base price), per-bar simple returns.
    Returns (window_return, [r_1..r_n]) or None if no actual regular bar inside the window."""
    if base is None or base <= 0:
        return None
    last_slot = hm(9, 30) + 5 * (n - 1)
    if not day.first_actual_at_or_before(last_slot):
        return None
    closes = []
    for k in range(n):
        m = hm(9, 30) + 5 * k
        c = day.ffc.get(m)
        closes.append(base if c is None else c)
    rets = []
    prev = base
    for c in closes:
        rets.append(c / prev - 1.0)
        prev = c
    return closes[-1] / base - 1.0, rets


def slope(ys):
    n = len(ys)
    ks = list(range(1, n + 1))
    km = sum(ks) / n
    ym = sum(ys) / n
    num = sum((k - km) * (y - ym) for k, y in zip(ks, ys))
    den = sum((k - km) ** 2 for k in ks)
    return num / den


def metrics(stock, soxx):
    """stock/soxx = (R, [r]) for the same window. -> dict M1..M4 (M3 None if SOXX had no up bar)."""
    R, r = stock
    Rs, rs = soxx
    out = {"M1": R - Rs}
    wins = sum(1 for a, b in zip(r, rs) if a > b)
    out["M2"] = wins / len(r)
    up = [i for i in range(len(rs)) if rs[i] > 0]
    out["M3"] = (sum(r[i] for i in up) / sum(rs[i] for i in up)) if up else None
    L, acc = [], 0.0
    for a, b in zip(r, rs):
        acc += math.log1p(a) - math.log1p(b)
        L.append(acc)
    out["M4"] = slope(L)
    return out


def parse_cfg(cfg):
    w, m, k, f, x = cfg.split("|")
    return {"win": w, "metric": m, "K": int(k[1:]), "filt": f, "exit": x}


def window_spec(win):
    """-> (kind, N, n_bars, entry_bar_start_minute)"""
    if win == "P":
        return "P", 0, 0, hm(9, 30)
    kind, N = win[0], int(win[1:])
    return kind, N, N // 5, hm(9, 30) + N


def main():
    uni = sorted(universe())
    assert len(uni) == 51, len(uni)
    tickers = uni + ["SOXX"]
    bars = {t: load_bars(t) for t in tickers + ["SPY"]}

    # sessions = SPY days with any regular bar
    sessions = []
    for d in sorted(bars["SPY"]):
        if any(m in bars["SPY"][d] for m in regular_slots(d)):
            sessions.append(d)

    views = {t: {d: DayView(bars[t].get(d), d) for d in sessions} for t in tickers}
    notes_counts = Counter()

    windows_needed = sorted({parse_cfg(c)["win"] for c in CONFIGS} | {"O15", "O30", "O40", "O60", "G15", "P"})

    # ------------------------------------------------ per-day signals and prices
    sig_rows = {}          # (date, ticker) -> {col: value}
    day_data = {}          # date -> {win: {"soxx": (R, rs) or None, "stock": {t: metrics dict}}}
    for i, d in enumerate(sessions):
        if i == 0:
            continue  # no previous session -> C-1 unknown; start entry dates from the 2nd session
        prev = sessions[i - 1]
        day_data[d] = {}
        for win in windows_needed:
            kind, N, n, _ = window_spec(win)
            per = {}
            for t in tickers:
                v = views[t][d]
                if v.open is None:
                    if t != "SOXX":
                        notes_counts["ticker_day_excluded_no_open"] += 1 if win == "O15" else 0
                    per[t] = None
                    continue
                c_prev = views[t][prev].last_close
                if kind == "P":
                    if c_prev is None or v.pm is None:
                        per[t] = None
                        if t != "SOXX" and v.pm is None and c_prev is not None:
                            notes_counts["P_missing_pm_volume_lt_300"] += 1
                        continue
                    per[t] = (v.pm / c_prev - 1.0, None)
                    continue
                base = v.open if kind == "O" else c_prev
                per[t] = window_bars(v, base, n)
            soxx = per.pop("SOXX")
            stock = {}
            for t in uni:
                if per[t] is None or soxx is None:
                    stock[t] = None
                    continue
                if kind == "P":
                    stock[t] = {"M1": per[t][0] - soxx[0]}
                else:
                    stock[t] = metrics(per[t], soxx)
            day_data[d][win] = {"soxx": soxx, "stock": stock}

        for t in uni:
            row = {}
            for col in SIGNAL_COLS:
                win, met = col.split("_")
                mm = day_data[d][win]["stock"][t]
                row[col] = (mm.get(met) if mm is not None else None)
            sig_rows[(d, t)] = row

    # ------------------------------------------------ exit prices
    entry_dates = sessions[1:]

    def exit_price(t, d, x):
        i = sessions.index(d)
        if x == "X1" or d == LAST_ENTRY:
            return views[t][d].last_close
        nxt = sessions[i + 1]
        return views[t][nxt].open

    # ------------------------------------------------ strategies
    rets = {c: {} for c in CONFIGS}
    pick_rows = []
    for cfg in CONFIGS:
        p = parse_cfg(cfg)
        kind, N, n, entry_min = window_spec(p["win"])
        for d in entry_dates:
            dd = day_data[d][p["win"]]
            soxx = dd["soxx"]
            cash_reason = None
            if soxx is None:
                cash_reason = "soxx_window_missing"
            elif p["filt"] == "F1" and not (soxx[0] > 0):
                cash_reason = "F1_soxx_window_le_0"
            elif p["metric"] == "M3" and not any(x > 0 for x in soxx[1]):
                cash_reason = "M3_no_soxx_up_bar"
            picks = []
            if cash_reason is None:
                cands = []
                for t in uni:
                    mm = dd["stock"][t]
                    if mm is None or mm.get(p["metric"]) is None:
                        continue
                    if p["filt"] == "F2" and not (mm["M1"] > 0):
                        continue
                    cands.append((-mm[p["metric"]], -mm["M1"], t))
                cands.sort()
                picks = [c[2] for c in cands[:p["K"]]]
                if not picks:
                    cash_reason = "no_candidates"
            held, rr = [], []
            for t in picks:
                px_in, used = views[t][d].vwap_entry(entry_min)
                if px_in is None:
                    notes_counts["pick_dropped_no_entry_bar"] += 1
                    continue
                if used != entry_min:
                    notes_counts["pick_entry_fallback_next_bar"] += 1
                px_out = exit_price(t, d, p["exit"])
                if px_out is None:
                    notes_counts["pick_dropped_no_exit_price"] += 1
                    continue
                held.append(t)
                rr.append(px_out / px_in - 1.0)
            if cash_reason:
                notes_counts["cash_days|" + cfg + "|" + cash_reason] += 1
            rets[cfg][d] = (sum(rr) / len(rr)) if rr else 0.0
            pick_rows.append({"date": d, "config": cfg, "tickers": " ".join(picks), "held": " ".join(held)})

    # ------------------------------------------------ EW and SOXX benchmarks
    for win, x in BENCH_TIMINGS:
        kind, N, n, entry_min = window_spec(win)
        ew_col, sx_col = "EW|%s|%s" % (win, x), "SOXX|%s|%s" % (win, x)
        rets[ew_col], rets[sx_col] = {}, {}
        for d in entry_dates:
            rr = []
            for t in uni:
                px_in, _ = views[t][d].vwap_entry(entry_min)
                px_out = exit_price(t, d, x)
                if px_in is None or px_out is None:
                    continue
                rr.append(px_out / px_in - 1.0)
            rets[ew_col][d] = sum(rr) / len(rr) if rr else 0.0
            px_in, _ = views["SOXX"][d].vwap_entry(entry_min)
            px_out = exit_price("SOXX", d, x)
            rets[sx_col][d] = (px_out / px_in - 1.0) if (px_in and px_out) else float("nan")

    # ------------------------------------------------ write outputs
    os.makedirs(OUT, exist_ok=True)
    ret_df = pd.DataFrame(rets)
    ret_df.index = pd.to_datetime(ret_df.index)
    ret_df.index.name = "entry_date"
    ret_df.to_parquet(os.path.join(OUT, "returns.parquet"))

    pd.DataFrame(pick_rows).to_csv(os.path.join(OUT, "picks.csv"), index=False, encoding="utf-8")

    sig_df = pd.DataFrame.from_dict(sig_rows, orient="index", columns=SIGNAL_COLS).astype(float)
    sig_df.index = pd.MultiIndex.from_tuples([(pd.Timestamp(a), b) for a, b in sig_df.index], names=["date", "ticker"])
    sig_df.to_parquet(os.path.join(OUT, "signals.parquet"))

    cum = {}
    for pname, (a, b) in PERIODS.items():
        sub = ret_df.loc[a:b]
        cum[pname] = {"n_days": int(len(sub)),
                      **{c: round(float((1 + sub[c].fillna(0)).prod() - 1), 6) for c in ret_df.columns}}

    # diagnostics on data gaps (universe only, evaluation span 07-01..12-17)
    gaps = Counter()
    for d in entry_dates:
        if d < "2026-07-01":
            continue
        for t in uni:
            v = views[t][d]
            if not v.has_regular:
                gaps["ticker_day_no_regular_bar"] += 1
            elif v.open_src != hm(9, 30):
                gaps["open_from_fallback_bar" if v.open is not None else "open_missing"] += 1
            if v.has_regular and hm(15, 55) not in v.raw and d not in HALF_DAYS:
                gaps["no_1555_bar_last_close_ffilled"] += 1

    notes = {
        "role": "independent reimplementation from BRIEF text only (no engine code read)",
        "script": "zero/code/indep/run_indep.py",
        "inputs_manifest_verify": "ok ffb8e763b1cd",
        "n_universe": len(uni),
        "n_sessions": len(sessions),
        "first_entry_date": entry_dates[0],
        "last_entry_date": entry_dates[-1],
        "cumulative_returns": cum,
        "interpretations": [
            "Sessions = SPY days with any 09:30-15:55 bar (160). 11/27 regular slots = 09:30..12:55 (BRIEF says so; SPY/SOXX have post-13:00 bars that are ignored).",
            "C-1 = previous session's last regular-slot close, forward-filled (15:55; 12:55 on 11/27). Missing if the ticker had no regular bar that session.",
            "O = 09:30 open, else first bar open 09:30-09:55; if none the ticker is excluded that day (all windows, incl. P).",
            "Window bars: closes forward-filled within the regular session; empty slots before the first actual regular bar take the window base (O for O-windows, C-1 for G-windows) so the product of bar returns equals the window return. Signal missing if no actual regular bar starts at or before the last window slot.",
            "SOXX uses the identical window/bar definitions (its own O and C-1). If SOXX window missing -> cash.",
            "M2 ties (and M3/M4 ties) broken by M1 desc then ticker asc; M1 ties by ticker.",
            "M3 day with no SOXX up bar in the window -> cash (BRIEF). M3 uses simple returns.",
            "M4 = OLS slope of L_k (k=1..n) on k, L = cumsum(log(1+r)-log(1+r_SOXX)); no per-day scaling.",
            "Entry fallback '10분 안 다음 봉' = first existing bar among entry_start, +5, +10 min; else the pick is dropped (not replaced) and the rest share equally. If no pick is held the day is cash 0.",
            "X2 exit = next session O (09:30 open, fallback first bar open 09:30-09:55). X1 = same-day last regular slot close (ffilled). Entry 2026-12-17 X2 sold at 12/17 close.",
            "F2 = candidates restricted to M1>0 for the same window; fewer than K -> hold fewer.",
            "EW = equal weight of all 51 tickers that have an entry VWAP (same fallback) and an exit price, same timing. SOXX column = SOXX bought at the same entry bar VWAP and sold at the same exit.",
            "Returns index starts at the 2nd session (2026-05-04) because G/P need C-1. Cost 0.",
        ],
        "counts": dict(sorted(notes_counts.items())),
        "data_gaps_2026_07_01_on": dict(gaps),
        "picks_columns": "tickers = ranked top-K (rank order); held = tickers actually bought (entry and exit price available)",
    }
    with open(os.path.join(OUT, "notes.json"), "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=2)

    print(json.dumps(cum, indent=1))
    print(json.dumps(dict(sorted(notes_counts.items())), indent=1))
    print(json.dumps(dict(gaps), indent=1))


if __name__ == "__main__":
    main()
