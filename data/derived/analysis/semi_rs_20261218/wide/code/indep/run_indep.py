"""Independent reimplementation of the wide-universe pre-registration (BRIEF.md sections 2-3).

Written only from wide/BRIEF.md and docs/desk_system.md section 19, without reading the
main engine. Rule S2|60m|W2|K3 on six universes (U51, U115, N100, N500, NLIQ, NALL).

Run:  py data/derived/analysis/semi_rs_20261218/wide/code/indep/run_indep.py
Out:  data/derived/analysis/semi_rs_20261218/wide/results/indep/

Interpretation choices (where the BRIEF leaves room) are listed in INTERPRETATION below and
copied into summary.json.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
HERE = Path(__file__).resolve().parent
WIDE = HERE.parents[1]                      # .../semi_rs_20261218/wide
BASE = WIDE.parent                          # .../semi_rs_20261218
YF_DIR = BASE / "cache" / "yf60m_wide"
DL_DIR = BASE / "cache" / "alp30m_delisted"
D1_PATH = BASE / "cache" / "alp1d_wide_raw.parquet"   # Alpaca SIP daily, adjustment=raw
PATCH_PATH = BASE / "cache" / "alp30m_patch.parquet"  # Alpaca SIP 30m for days Yahoo lacks market-wide
PATCH_DATES = ["2025-07-03", "2025-11-28", "2025-12-24", "2026-11-05", "2026-11-27"]
SYM_PATH = WIDE / "inputs" / "symbols.csv"
OUT = WIDE / "results" / "indep"

K = 3
FIRST_ENTRY = np.datetime64("2025-03-10")
LAST_ENTRY = np.datetime64("2026-12-17")
EXTRA_DECISION = np.datetime64("2026-12-17")   # picks only, not scored
LAST_FULL_SESSION = np.datetime64("2026-12-17")  # 2026-12-18 holds only the 09:30 bar(s)
EXPECTED_EARLY = ["2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27"]
OPEN_MIN = 9 * 60 + 30
EARLY_SLOTS = 4
if "--early-slots" in sys.argv:
    EARLY_SLOTS = int(sys.argv[sys.argv.index("--early-slots") + 1])
    OUT = OUT / f"variant_early{EARLY_SLOTS}"
EARLY_CUT = 13 * 60    # early-close session end: bars starting at/after 13:00 are outside the session
if "--early-1300-bar" in sys.argv:
    # sensitivity: also put the Alpaca 13:00-13:30 30m bar (closing cross + post-close prints) into
    # slot 3 [12:30,13:30) on early-close days. This reproduces the main engine exactly.
    EARLY_CUT = 13 * 60 + 30
    OUT = OUT / "variant_early1300bar"
PRICE_SRC = "alpaca"   # sensitivity: --price yahoo (last traded Yahoo 60m close, split-adjusted)
if "--price" in sys.argv:
    PRICE_SRC = sys.argv[sys.argv.index("--price") + 1]
    OUT = OUT / f"variant_px{PRICE_SRC}"
UNIVERSES = ["U51", "U115", "N100", "N500", "NLIQ", "NALL"]
NASDAQ_SRC = {"nasdaq_active", "nasdaq_inactive"}
DYN = {  # name: (min price, min DV20, top N or None)
    "N100": (5.0, None, 100),
    "N500": (5.0, None, 500),
    "NLIQ": (5.0, 10e6, None),
    "NALL": (1.0, 1e6, None),
}
PERIODS = {
    "P1": ("2026-01-02", "2026-04-30"),
    "P2": ("2026-05-01", "2026-06-30"),
    "P3": ("2026-07-01", "2026-10-30"),
    "P4": ("2026-11-02", "2026-12-17"),
    "Q4": ("2026-10-01", "2026-12-17"),
    "Y26": ("2026-01-02", "2026-12-17"),
    "Y25": ("2025-03-10", "2025-12-31"),
}
INTERPRETATION = [
    "Bar grid: 60m slot k = [09:30+60k, 09:30+60(k+1)); 7 slots, 4 on early-close days. A bar belongs "
    "to the slot of its start time and only if start < session close (16:00, 13:00 early), so the Alpaca "
    "16:00 bar (2026-11-05) and 13:00 bar (early closes) are excluded; --early-1300-bar puts the 13:00 bar "
    "into slot 3 (sensitivity, matches the main engine).",
    "Yahoo 60m bar = 'no trade' only if Volume==0 (NaN counts as 0) AND High==Low (flat placeholder, e.g. "
    "ANT IPO-day 09:30). Volume==0 with High>Low is a real trade (Yahoo volume fault, e.g. SWKS 2026-12-07 "
    "09:30) and is kept everywhere: signal closes, presence, entry/exit opens, last close, N eligibility. "
    "Bars with NaN Open/Close are dropped. Alpaca 30m bars (delisted names, patch days) need Volume>0.",
    "Patch days 2025-07-03, 2025-11-28, 2025-12-24, 2026-11-27 (early, 09:30-13:00, 4 slots) and 2026-11-05 "
    "(full, 7 slots): every ticker's Yahoo (or delisted Alpaca) bars on these dates are dropped and replaced "
    "by alp30m_patch.parquet bars (Volume>0), aggregated to 09:30-aligned 60m slots (open = first 30m open "
    "in the slot, close = last 30m close). No patch rows -> no bars that day.",
    "Close grid: traded slot closes, forward-filled across all bars (crossing sessions, also across a "
    "skipped session), then every bar of a session with zero trades for that ticker is set missing. "
    "r = c/c_prev - 1 on the grid; r is missing if either close is missing (so the first bar after a "
    "missing session has no r).",
    "B = arithmetic mean of simple r over universe members having r on that bar; x = log1p(r) - log1p(B). "
    "Fixed lists (U51/U115): every list ticker with r on the bar counts in B, even if its own signal is "
    "missing. Dynamic lists: B uses the members chosen on decision day t, for all 4 window sessions.",
    "S1(a,b) = OLS slope of L_k = cumsum(x_1..x_k) on k = 1..n over all bars of sessions a,b (n=14, "
    "fewer with an early close) times 7. S2 = S1(t-1,t) - S1(t-3,t-2). S0W2 = sum of x over t-1,t.",
    "Strict rule: any missing x among the window bars (t-3..t) -> no signal. Rank S2 desc, S0W2 desc, ticker asc.",
    "Price filter P_t = Alpaca SIP daily Close on t from alp1d_wide_raw.parquet (adjustment=raw, the actual "
    "price on t); if the raw row is missing on t, fall back to the ticker's last traded Yahoo 60m close on t "
    "(counted).",
    "DV = raw-file Volume*VWAP (VWAP missing -> Close). Session calendar for DV20 = SPY Alpaca daily dates "
    "before the first Yahoo session, then SPY Yahoo sessions. 'Listing' = first Alpaca daily row of the "
    "symbol with Volume>0 (Alpaca ships zero-volume filler rows for some symbols before they trade); if "
    "that is the first calendar day (2025-02-03) the symbol counts as listed before. Sessions "
    "before listing are excluded from the median; sessions after listing with no Alpaca row count as 0. "
    "DV20 = median of the last <=20 such sessions ending at t. Symbols absent from the Alpaca daily file "
    "have DV20 = 0.",
    "N eligibility: src in {nasdaq_active, nasdaq_inactive}, at least one traded (Volume>0) regular bar in "
    "each of sessions t-4..t, then price/DV20 filters; top-N by DV20 desc, ticker asc.",
    "Fixed-list members on t (for EW and n_members) = list tickers with a traded regular bar on session t.",
    "Entry = t+1 09:30 bar open with Volume>0, else the stock is not bought (no replacement). Day return = "
    "mean of bought names, 0 if none. Exit = t+2 09:30 bar open; else t+2 first traded bar open "
    "(exit_fallback=1); else t+1 last traded regular close (exit_fallback=2, 'substitute sell').",
    "EW = mean return of all members on t that have a t+1 09:30 entry open, same exit rules.",
    "For entry 2026-12-17 the exit session is 2026-12-18 (only its first bar(s) exist in the cache).",
    "Yahoo first, Alpaca 30m only for the 9 delisted names (when both exist, Yahoo is used); Alpaca "
    "30m pairs are merged: open = first 30m bar in the slot, close = last, volume = sum.",
]


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def to_minutes(idx: pd.DatetimeIndex) -> np.ndarray:
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York").tz_localize(None)
    return idx.values.astype("datetime64[m]")


def read_yahoo(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ----------------------------------------------------------------------------- sessions
def build_sessions():
    spy = read_yahoo(YF_DIR / "SPY.parquet")
    ts = to_minutes(spy.index)
    day = ts.astype("datetime64[D]")
    mins = (ts - day.astype("datetime64[m]")).astype(np.int64)
    days = np.unique(day)
    nslots, info = [], {}
    for d in days:
        m = mins[day == d]
        m = m[(m >= OPEN_MIN) & (m < 16 * 60)]
        slots = sorted(set(((m - OPEN_MIN) // 60).tolist()))
        info[str(d)] = slots
        if d > LAST_FULL_SESSION:
            nslots.append(7)  # partial (download cut-off); only opens are used
        elif max(slots) <= 3:
            # early close (no SPY bar at/after 13:00). BRIEF: 09:30-13:00, 4 slots. Yahoo ships only
            # 09:30/10:30/11:30 on these days; the bars come from the Alpaca 30m patch instead.
            # EARLY_SLOTS=3 is an old sensitivity run.
            nslots.append(EARLY_SLOTS)
        else:
            nslots.append(7)
    nslots = np.array(nslots, dtype=np.int64)
    odd = {k: v for k, v in info.items() if v != list(range(7))}
    early = [str(d) for d, n in zip(days, nslots) if n < 7]
    assert early == EXPECTED_EARLY, f"early-close detection {early} != {EXPECTED_EARLY}"
    return days, nslots, odd, early


# ----------------------------------------------------------------------------- bars -> grid
class Grid:
    def __init__(self, days, nslots, tickers):
        self.days = days
        self.ns = len(days)
        self.nslots = nslots
        self.close_min = np.where(nslots < 7, OPEN_MIN + 60 * nslots, 16 * 60)
        self.close_min = np.where(nslots == 4, EARLY_CUT, self.close_min)
        self.off = np.concatenate([[0], np.cumsum(nslots)[:-1]])
        self.nb = int(nslots.sum())
        self.tickers = list(tickers)
        self.col = {t: j for j, t in enumerate(self.tickers)}
        nt = len(self.tickers)
        self.C = np.full((self.nb, nt), np.nan)
        self.O09 = np.full((self.ns, nt), np.nan)
        self.FO = np.full((self.ns, nt), np.nan)
        self.LC = np.full((self.ns, nt), np.nan)
        self.TR = np.zeros((self.ns, nt), dtype=bool)
        self.cov = np.zeros(self.nb, dtype=np.int64)  # tickers with a traded bar per grid slot
        self.stats = {"bars_in": 0, "vol0_flat_dropped": 0, "vol0_flat_0930": 0,
                      "vol0_range_kept": 0, "vol0_range_kept_0930": 0, "alpaca_vol0_dropped": 0,
                      "nan_px_dropped": 0, "off_calendar": 0, "off_slot": 0, "dup_slot_bars": 0,
                      "patch_day_bars_replaced": 0, "patch_bars_in": 0}
        self.vol0_kept_examples = []

    def add(self, ticker, ts, O, H, L, C, V, source, drop_days=None):
        """source 'yahoo': no-trade = Volume==0 AND High==Low; 'alpaca': no-trade = Volume<=0.
        drop_days: datetime64[D] array; bars on these dates are discarded (patch-day replacement)."""
        j = self.col[ticker]
        st = self.stats
        day = ts.astype("datetime64[D]")
        if drop_days is not None and len(drop_days):
            dd = np.isin(day, drop_days)
            st["patch_day_bars_replaced"] += int(dd.sum())
            ts, O, H, L, C, V, day = ts[~dd], O[~dd], H[~dd], L[~dd], C[~dd], V[~dd], day[~dd]
        st["bars_in"] += len(ts)
        if source == "patch":
            st["patch_bars_in"] += len(ts)
        mins = (ts - day.astype("datetime64[m]")).astype(np.int64)
        si = np.searchsorted(self.days, day)
        sic = np.minimum(si, self.ns - 1)
        oncal = (si < self.ns) & (self.days[sic] == day)
        st["off_calendar"] += int((~oncal).sum())
        inslot = oncal & (mins >= OPEN_MIN) & (mins < self.close_min[sic])
        slot = (mins - OPEN_MIN) // 60
        st["off_slot"] += int((oncal & ~inslot).sum())
        good_px = np.isfinite(C) & np.isfinite(O)
        st["nan_px_dropped"] += int((inslot & ~good_px).sum())
        v0 = np.nan_to_num(V, nan=0.0) <= 0
        if source == "yahoo":
            with np.errstate(invalid="ignore"):
                ranged = np.isfinite(H) & np.isfinite(L) & (H > L)
            traded = ~v0 | ranged
            flat = inslot & good_px & v0 & ~ranged
            kept0 = inslot & good_px & v0 & ranged
            st["vol0_flat_dropped"] += int(flat.sum())
            st["vol0_flat_0930"] += int((flat & (slot == 0)).sum())
            st["vol0_range_kept"] += int(kept0.sum())
            st["vol0_range_kept_0930"] += int((kept0 & (slot == 0)).sum())
            if kept0.any() and len(self.vol0_kept_examples) < 20:
                k0 = np.flatnonzero(kept0)[:2]
                self.vol0_kept_examples += [f"{ticker} {ts[i]}" for i in k0]
        else:
            traded = ~v0
            st["alpaca_vol0_dropped"] += int((inslot & good_px & v0).sum())
        keep = inslot & traded & good_px
        if not keep.any():
            return
        ts, si, slot, O, C = ts[keep], si[keep], slot[keep], O[keep], C[keep]
        order = np.argsort(ts, kind="stable")
        ts, si, slot, O, C = ts[order], si[order], slot[order], O[order], C[order]
        bid = self.off[si] + slot
        ub, fi = np.unique(bid, return_index=True)
        _, li_rev = np.unique(bid[::-1], return_index=True)
        li = len(bid) - 1 - li_rev
        st["dup_slot_bars"] += int(len(bid) - len(ub))
        bo, bc = O[fi], C[li]
        bs, bslot = si[fi], slot[fi]
        self.C[ub, j] = bc
        self.cov[ub] += 1
        z = bslot == 0
        self.O09[bs[z], j] = bo[z]
        us, sfi = np.unique(bs, return_index=True)
        _, sli_rev = np.unique(bs[::-1], return_index=True)
        sli = len(bs) - 1 - sli_rev
        self.FO[us, j] = bo[sfi]
        self.LC[us, j] = bc[sli]
        self.TR[us, j] = True

    def finish(self):
        # forward fill closes across bars, then blank sessions without any trade
        C = np.array(pd.DataFrame(self.C).ffill().to_numpy(), dtype=float, copy=True)
        sess_of_bar = np.repeat(np.arange(self.ns), self.nslots)
        C[~self.TR[sess_of_bar, :]] = np.nan
        self.C = C
        R = np.full_like(C, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            R[1:] = C[1:] / C[:-1] - 1.0
        self.R = R


def ohlcv(df):
    return tuple(df[c].to_numpy(float) for c in ("Open", "High", "Low", "Close", "Volume"))


def load_patch():
    """alp30m_patch.parquet -> {symbol: (ts_minutes, O, H, L, C, V)}; only the PATCH_DATES rows."""
    p = pd.read_parquet(PATCH_PATH)
    ts = to_minutes(pd.DatetimeIndex(p["t"]))
    day = ts.astype("datetime64[D]")
    keep = np.isin(day, np.array(PATCH_DATES, dtype="datetime64[D]"))
    p, ts = p.loc[keep].reset_index(drop=True), ts[keep]
    out = {}
    syms = p["symbol"].astype(str).to_numpy()
    O, H, L, C, V = ohlcv(p)
    order = np.argsort(syms, kind="stable")
    us, first = np.unique(syms[order], return_index=True)
    bounds = list(first) + [len(order)]
    for k, s in enumerate(us):
        ix = order[bounds[k]:bounds[k + 1]]
        out[s] = (ts[ix], O[ix], H[ix], L[ix], C[ix], V[ix])
    return out, sorted(set(str(d) for d in np.unique(day[keep])))


# ----------------------------------------------------------------------------- signals
def slope7(X):
    """OLS slope of cumsum(X) on k=1..n, per column, times 7."""
    n = X.shape[0]
    k = np.arange(1, n + 1, dtype=float)
    w = k - k.mean()
    L = np.cumsum(X, axis=0)
    return (w @ L) / (w @ w) * 7.0


def signals(G: Grid, ti: int, members: np.ndarray):
    """members: column indices. Returns (cols, S2, S0W2) for valid signals."""
    b0 = G.off[ti - 3]
    bm = G.off[ti - 1]
    b1 = G.off[ti] + G.nslots[ti]
    Rw = G.R[b0:b1][:, members]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        B = np.nanmean(Rw, axis=1)
    X = np.log1p(Rw) - np.log1p(B)[:, None]
    valid = np.isfinite(X).all(axis=0)
    X = X[:, valid]
    n1 = bm - b0
    s_old = slope7(X[:n1])
    s_new = slope7(X[n1:])
    S2 = s_new - s_old
    W2 = X[n1:].sum(axis=0)
    return members[valid], S2, W2


def rank_top(G, cols, S2, W2, k):
    names = np.array([G.tickers[c] for c in cols], dtype=object)
    order = sorted(range(len(cols)), key=lambda i: (-S2[i], -W2[i], names[i]))
    return [(int(cols[i]), float(S2[i]), float(W2[i])) for i in order[:k]]


def trade(G: Grid, ti: int, cols: np.ndarray):
    """Entry t+1 09:30 open, exit t+2. Returns arrays entry, exit, ret, held, fb."""
    e, x = ti + 1, ti + 2
    entry = G.O09[e, cols]
    held = np.isfinite(entry)
    exit_ = np.full(len(cols), np.nan)
    fb = np.zeros(len(cols), dtype=np.int64)
    if x < G.ns:
        exit_ = G.O09[x, cols].copy()
        m1 = ~np.isfinite(exit_)
        exit_[m1] = G.FO[x, cols][m1]
        fb[m1] = 1
        m2 = ~np.isfinite(exit_)
        exit_[m2] = G.LC[e, cols][m2]
        fb[m2] = 2
    else:
        fb[:] = -1  # exit session not in data
    ret = exit_ / entry - 1.0
    fb[~held] = 0
    return entry, exit_, ret, held, fb


# ----------------------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sym = pd.read_csv(SYM_PATH)
    for c in ("ai115", "semi51"):
        sym[c] = sym[c].astype(str).str.lower().eq("true")
    days, nslots, odd, early = build_sessions()
    log(f"sessions {len(days)} {days[0]}..{days[-1]}, early closes {early}")

    yf_have = {p.stem for p in YF_DIR.glob("*.parquet")}
    dl_have = {p.stem for p in DL_DIR.glob("*.parquet")}
    all_syms = sym["symbol"].astype(str).tolist()
    tickers = [s for s in all_syms if s in yf_have or s in dl_have]
    no_data = [s for s in all_syms if s not in yf_have and s not in dl_have]
    G = Grid(days, nslots, tickers)
    patch, patch_days_found = load_patch()
    pdays = np.array(PATCH_DATES, dtype="datetime64[D]")
    assert all(str(d) in set(map(str, days)) for d in pdays), "patch day missing from SPY calendar"
    src_used, patched = {}, 0
    for i, t in enumerate(tickers):
        if t in yf_have:
            df = read_yahoo(YF_DIR / f"{t}.parquet")
            if len(df):
                G.add(t, to_minutes(df.index), *ohlcv(df), source="yahoo", drop_days=pdays)
            src_used[t] = "yahoo"
        else:
            df = pd.read_parquet(DL_DIR / f"{t}.parquet")
            G.add(t, to_minutes(df.index), *ohlcv(df), source="alpaca", drop_days=pdays)
            src_used[t] = "alpaca30m"
        if t in patch:
            G.add(t, *patch[t], source="patch")
            patched += 1
        if (i + 1) % 1000 == 0:
            log(f"loaded {i + 1}/{len(tickers)}")
    G.finish()
    patch_unused = sorted(set(patch) - set(tickers))
    log(f"grid {G.nb} bars x {len(tickers)} tickers; patched {patched}, patch symbols without bar "
        f"file {len(patch_unused)}; stats {G.stats}")

    # ---- daily DV20 and price (Alpaca daily)
    d1 = pd.read_parquet(D1_PATH, columns=["symbol", "date", "Close", "Volume", "VWAP"])
    sym1 = d1["symbol"].astype(object).to_numpy()
    date1 = d1["date"].astype(object).to_numpy()
    vol1 = d1["Volume"].to_numpy(float)
    vwap1 = d1["VWAP"].to_numpy(float)
    close1 = d1["Close"].to_numpy(float)
    dv1 = vol1 * np.where(np.isfinite(vwap1), vwap1, close1)
    spy_d = np.array(sorted(set(date1[sym1 == "SPY"])), dtype="datetime64[D]")
    pre = spy_d[spy_d < days[0]]
    cal = np.concatenate([pre, days])
    overlap = spy_d[(spy_d >= days[0]) & (spy_d <= days[-1])]
    cal_mismatch = sorted(set(map(str, overlap)) ^ set(map(str, days)))
    cal_s = [str(x) for x in cal]
    ri = pd.Index(cal_s).get_indexer(date1)
    ci = pd.Index(tickers).get_indexer(sym1)
    ok1 = (ri >= 0) & (ci >= 0)
    nC = len(cal)
    DVm = np.full((nC, len(tickers)), np.nan)
    PXm = np.full((nC, len(tickers)), np.nan)
    VOLm = np.zeros((nC, len(tickers)))
    DVm[ri[ok1], ci[ok1]] = dv1[ok1]
    PXm[ri[ok1], ci[ok1]] = close1[ok1]
    VOLm[ri[ok1], ci[ok1]] = vol1[ok1]
    # listing = first Alpaca daily row with Volume > 0 (Alpaca also ships zero-volume filler rows)
    listed = np.maximum.accumulate(VOLm > 0, axis=0)
    dvv = np.where(listed, np.nan_to_num(DVm, nan=0.0), np.nan)
    dv20 = pd.DataFrame(dvv).rolling(20, min_periods=1).median().to_numpy()
    dv20 = np.nan_to_num(dv20, nan=0.0)
    npre = len(pre)
    DV20 = dv20[npre:]          # aligned with Yahoo sessions
    PX = PXm[npre:]
    in_daily = set(sym1.tolist())
    no_daily = [t for t in tickers if t not in in_daily]
    log(f"daily: calendar {len(cal)} ({len(pre)} pre-Yahoo), mismatch {cal_mismatch}, "
        f"tickers without daily {len(no_daily)}")

    # ---- universes
    tick_arr = np.array(tickers, dtype=object)
    src = sym.set_index("symbol").reindex(tickers)
    is_nas = src["src"].isin(NASDAQ_SRC).to_numpy()
    fixed = {"U51": np.flatnonzero(src["semi51"].fillna(False).to_numpy(bool)),
             "U115": np.flatnonzero(src["ai115"].fillna(False).to_numpy(bool))}
    order_tick = np.argsort(tick_arr.astype(str), kind="stable")  # ticker rank for ties
    tick_rank = np.empty(len(tickers), dtype=np.int64)
    tick_rank[order_tick] = np.arange(len(tickers))

    price_fallback = {"count": 0, "examples": []}
    px_diag = {"alp_vs_yahoo_gt2pct": 0, "checked": 0, "member_diff_if_yahoo_price": {}}

    def dyn_members(name, ti, price_src=PRICE_SRC):
        pmin, dvmin, topn = DYN[name]
        elig = is_nas & G.TR[ti - 4:ti + 1].all(axis=0)
        p = PX[ti].copy()
        if price_src == "yahoo":
            p = G.LC[ti].copy()
        else:
            miss = elig & ~np.isfinite(p)
            if miss.any():
                p[miss] = G.LC[ti][miss]
        ok = elig & np.isfinite(p) & (p >= pmin)
        if dvmin is not None:
            ok &= DV20[ti] >= dvmin
        cols = np.flatnonzero(ok)
        if topn is not None:
            o = np.lexsort((tick_rank[cols], -DV20[ti][cols]))
            cols = cols[o[:topn]]
        return np.sort(cols)

    sidx = {str(d): i for i, d in enumerate(days)}
    entry_ok = (days >= FIRST_ENTRY) & (days <= LAST_ENTRY)
    dec_eval = [i - 1 for i in np.flatnonzero(entry_ok)]
    ti_extra = sidx[str(EXTRA_DECISION)]
    assert dec_eval[0] - 4 >= 0, "need session t-4 for the first decision"

    # price-filter diagnostics (eligible nasdaq names, all eval decisions)
    for ti in dec_eval + [ti_extra]:
        elig = is_nas & G.TR[ti - 4:ti + 1].all(axis=0)
        miss = elig & ~np.isfinite(PX[ti])
        if miss.any():
            price_fallback["count"] += int(miss.sum())
            if len(price_fallback["examples"]) < 15:
                price_fallback["examples"] += [f"{days[ti]}:{tick_arr[c]}" for c in np.flatnonzero(miss)[:3]]
        both = elig & np.isfinite(PX[ti]) & np.isfinite(G.LC[ti])
        rel = np.abs(PX[ti][both] / G.LC[ti][both] - 1)
        px_diag["checked"] += int(both.sum())
        px_diag["alp_vs_yahoo_gt2pct"] += int((rel > 0.02).sum())
    for name in DYN:
        nd = 0
        for ti in dec_eval:
            a = dyn_members(name, ti)
            b = dyn_members(name, ti, price_src="yahoo")
            if not np.array_equal(a, b):
                nd += 1
        px_diag["member_diff_if_yahoo_price"][name] = nd
    log(f"price diag {px_diag}, fallback {price_fallback['count']}")

    summary = {"interpretation": INTERPRETATION, "universes": {}, "data": {}}
    for U in UNIVERSES:
        pick_rows, day_rows, nvalid = [], [], []
        for ti in dec_eval + [ti_extra]:
            if U in fixed:
                lst = fixed[U]
                members_t = lst[G.TR[ti, lst]]
                cols, S2, W2 = signals(G, ti, lst)
            else:
                members_t = dyn_members(U, ti)
                cols, S2, W2 = signals(G, ti, members_t)
            top = rank_top(G, cols, S2, W2, K)
            tcols = np.array([c for c, _, _ in top], dtype=np.int64)
            en, ex, rt, hd, fb = trade(G, ti, tcols)
            scored = ti != ti_extra
            for r_, ((c, s2, w2), a, b, rr, h, f) in enumerate(zip(top, en, ex, rt, hd, fb), start=1):
                pick_rows.append({
                    "decision_date": str(days[ti]), "entry_date": str(days[ti + 1]), "rank": r_,
                    "ticker": tickers[c], "S2": s2, "S0W2": w2,
                    "entry_px": a, "exit_px": (b if (h and scored) else np.nan),
                    "ret": (rr if (h and scored) else np.nan), "held": bool(h),
                    "exit_fallback": (int(f) if (h and scored) else -1),
                })
            if not scored:
                continue
            nvalid.append(len(cols))
            day_ret = float(np.mean(rt[hd])) if hd.any() else 0.0
            ee, xx, rr_all, hh_all, fb_all = trade(G, ti, members_t)
            ew = float(np.mean(rr_all[hh_all])) if hh_all.any() else 0.0
            day_rows.append({"entry_date": str(days[ti + 1]), "ret": day_ret, "ew": ew,
                             "n_members": int(len(members_t)), "n_held": int(hd.sum()),
                             "_ew_n": int(hh_all.sum()), "_ew_fb2": int((fb_all[hh_all] == 2).sum()),
                             "_ew_fb1": int((fb_all[hh_all] == 1).sum())})
        picks = pd.DataFrame(pick_rows)
        daily = pd.DataFrame(day_rows)
        picks.to_csv(OUT / f"picks_{U}.csv", index=False, float_format="%.10g")
        daily[["entry_date", "ret", "ew", "n_members", "n_held"]].to_csv(
            OUT / f"daily_{U}.csv", index=False, float_format="%.12g")

        per = {}
        for pn, (a, b) in PERIODS.items():
            m = (daily["entry_date"] >= a) & (daily["entry_date"] <= b)
            per[pn] = {"n_days": int(m.sum()),
                       "top3_pct": round(float(np.prod(1 + daily.loc[m, "ret"]) - 1) * 100, 4),
                       "ew_pct": round(float(np.prod(1 + daily.loc[m, "ew"]) - 1) * 100, 4)}
        ev = picks[picks["decision_date"] != str(EXTRA_DECISION)]
        nm = daily["n_members"]
        summary["universes"][U] = {
            "periods": per,
            "n_decisions": int(len(daily)),
            "members": {"min": int(nm.min()), "median": float(nm.median()), "max": int(nm.max())},
            "valid_signals": {"min": int(np.min(nvalid)), "median": float(np.median(nvalid)),
                              "max": int(np.max(nvalid))},
            "picks_not_held": int((~ev["held"]).sum()),
            "exit_fallback_first_bar": int((ev["exit_fallback"] == 1).sum()),
            "exit_fallback_prev_close": int((ev["exit_fallback"] == 2).sum()),
            "ew_exit_fallback_first_bar": int(daily["_ew_fb1"].sum()),
            "ew_exit_fallback_prev_close": int(daily["_ew_fb2"].sum()),
            "distinct_tickers": int(ev["ticker"].nunique()),
            "decision_2026-12-17": picks.loc[picks["decision_date"] == str(EXTRA_DECISION),
                                             ["rank", "ticker", "S2", "S0W2", "entry_px"]].to_dict("records"),
        }
        log(f"{U}: " + " ".join(f"{k}={v['top3_pct']:.2f}/{v['ew_pct']:.2f}" for k, v in per.items()))

    thin = []
    for si in range(G.ns):
        c = G.cov[G.off[si]:G.off[si] + G.nslots[si]]
        med = np.median(c)
        for k, v in enumerate(c):
            if v < 0.5 * med:
                thin.append(f"{days[si]} slot{k} {int(v)}/{int(med)}")
    summary["data_thin_slots"] = thin
    summary["data"] = {
        "sessions": len(days), "first_session": str(days[0]), "last_session": str(days[-1]),
        "early_closes_detected": early, "early_closes_expected": EXPECTED_EARLY,
        "spy_sessions_not_7_slots": odd,
        "tickers_with_bars": len(tickers), "symbols_without_bar_file": len(no_data),
        "delisted_from_alpaca30m": sorted(t for t, s in src_used.items() if s == "alpaca30m"),
        "grid_stats": G.stats, "vol0_range_kept_examples": G.vol0_kept_examples,
        "patch_days": patch_days_found, "patch_tickers_with_rows": patched,
        "patch_symbols_without_bar_file": patch_unused[:50],
        "daily_file": D1_PATH.name, "price_src": PRICE_SRC,
        "early_close_session_end": f"{EARLY_CUT // 60:02d}:{EARLY_CUT % 60:02d}",
        "daily_calendar_mismatch_vs_spy_alpaca": cal_mismatch,
        "tickers_without_alpaca_daily": len(no_daily),
        "price_fallback_to_yahoo": price_fallback, "price_diag": px_diag,
        "eval_decisions": len(dec_eval), "first_decision": str(days[dec_eval[0]]),
        "last_decision": str(days[dec_eval[-1]]),
        "runtime_sec": round(time.time() - T0, 1),
    }
    with open(OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=str)
    log("done")


if __name__ == "__main__":
    sys.exit(main())
