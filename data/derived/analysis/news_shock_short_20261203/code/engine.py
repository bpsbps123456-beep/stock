"""News-shock event study (rules fixed in ../PREREG.md).

Reads ../events_frozen.json and cached prices (prices.py), writes ../results/.
Run: py code/engine.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from prices import REFERENCE_24H, THEME_INVERSE, load_daily, load_hourly, proxies_for

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
HOLDS = [1, 3, 5, 10, 20]
BRACKETS = [(x, y) for x in (0.03, 0.05, 0.08) for y in (0.03, 0.05)]
RULES = [("hold", h) for h in HOLDS] + [("br", x, y, h) for (x, y) in BRACKETS for h in HOLDS]
COSTS = {"c0": 0.0, "c10": 0.001, "c30": 0.003}
MAIN_COST, MAIN_H = 0.001, 5
ENTRY_LAG = pd.Timedelta(minutes=10)
BTC_LAG = pd.Timedelta(minutes=60)
DECLUSTER = 5
YEAR_START, H2_START, RECENT_START = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-09-01")
N_PERM = 20_000
STRICT_TIME = True  # False reproduces the first run (before the 2026-12-03 audit)
ET = "America/New_York"

CAL = xcals.get_calendar("XNYS", start="2025-01-02", end="2027-12-31")
SCHED = CAL.schedule.loc["2025-09-01":"2026-12-31"]
S = pd.DatetimeIndex(SCHED.index).tz_localize(None).normalize()
OPEN_UTC = pd.DatetimeIndex(SCHED["open"]).tz_convert("UTC")
CLOSE_UTC = pd.DatetimeIndex(SCHED["close"]).tz_convert("UTC")


def rule_name(r) -> str:
    return f"hold{r[1]}" if r[0] == "hold" else f"br{int(r[1]*100)}_{int(r[2]*100)}_h{r[3]}"


# ---------------------------------------------------------------- per-ticker session tables
class Ticker:
    """Daily bars aligned to the XNYS session list, plus every rule's short return per entry session."""

    def __init__(self, sym: str):
        self.sym = sym
        d = load_daily(sym)
        self.ok = d is not None
        if not self.ok:
            return
        d = d[~d.index.duplicated(keep="last")]
        self.d = d.reindex(S)  # NaN where the ticker has no bar for that session
        self.o = self.d["Open"].to_numpy(float)
        self.h = self.d["High"].to_numpy(float)
        self.l = self.d["Low"].to_numpy(float)
        self.c = self.d["Close"].to_numpy(float)
        self.sma50 = self.d["Close"].rolling(50, min_periods=50).mean().to_numpy(float)
        self.hourly = load_hourly(sym)
        self.table = self._table()

    def _valid(self, k: int, h: int) -> bool:
        if k + h >= len(S):
            return False
        seg_o = self.o[k:k + h + 1]
        return bool(np.isfinite(seg_o).all() and np.isfinite(self.h[k:k + h]).all() and np.isfinite(self.l[k:k + h]).all())

    def short_gross(self, k: int, rule) -> float:
        """Short return before costs for entry at session k's open under `rule` (NaN if not computable)."""
        h = rule[1] if rule[0] == "hold" else rule[3]
        if not self._valid(k, h):
            return math.nan
        entry = self.o[k]
        if rule[0] == "hold":
            return -(self.o[k + h] / entry - 1.0)
        _, x, y, _ = rule
        stop, tp = entry * (1 + y), entry * (1 - x)
        for j in range(k, k + h):
            if j > k:  # gap through a resting order at the open fills at the open
                if self.o[j] >= stop or self.o[j] <= tp:
                    return -(self.o[j] / entry - 1.0)
            if self.h[j] >= stop:  # both touched the same day -> stop first (conservative)
                return -y
            if self.l[j] <= tp:
                return x
        return -(self.o[k + h] / entry - 1.0)

    def _table(self) -> pd.DataFrame:
        ks = [k for k, s in enumerate(S) if s >= YEAR_START]
        rows = {rule_name(r): [self.short_gross(k, r) for k in ks] for r in RULES}
        return pd.DataFrame(rows, index=[S[k] for k in ks])

    def p0(self, t: pd.Timestamp, date_only: bool, et_date: str) -> tuple[float, str]:
        """Last price before the news. Returns (price, how)."""
        if date_only:
            day = pd.Timestamp(et_date)
            k = int(S.searchsorted(day)) - 1  # session strictly before the ET date
            return self.c[k], "prev_close(date_only)"
        inside = np.where((OPEN_UTC <= t) & (t < CLOSE_UTC))[0]
        if len(inside):
            i = inside[0]
            if self.hourly is not None and np.isfinite(self.c[i]):
                day = self.hourly[(self.hourly.index >= OPEN_UTC[i]) & (self.hourly.index < CLOSE_UTC[i])]
                bars = day[day.index <= t]
                if len(bars):
                    # Yahoo hourly bars are not dividend-adjusted; rescale to the adjusted daily close
                    # of the same session so the gap compares like with like (audit 2026-12-03).
                    factor = self.c[i] / float(day["Close"].iloc[-1])
                    return float(bars["Open"].iloc[-1]) * factor, "hourly_open(intraday,adj)"
            return self.c[i - 1], "prev_close(intraday_fallback)"
        k = int(np.searchsorted(CLOSE_UTC.asi8, t.value, side="right")) - 1  # last close at or before t
        return self.c[k], "prev_close"


_TICKERS: dict[str, Ticker] = {}


def tick(sym: str) -> Ticker:
    if sym not in _TICKERS:
        _TICKERS[sym] = Ticker(sym)
    return _TICKERS[sym]


# ---------------------------------------------------------------- event timing
UNVERIFIED_TIME = re.compile(r"not (?:been )?(?:verified|confirmed|found|fetched|pinned|established)|unverified|"
                             r"time (?:is )?unknown|unknown time|no time of day|likely the evening|after the close", re.I)


# Phrase matches whose recorded time is still a source-stamped time (the "not verified" part refers to
# something else): arXiv submission stamp, The Block datePublished 08:09 ET, CoinDesk 17:12 EDT story
# (later than the theft, so conservative), Sunday post (next session either way).
TIME_OK = {"C02", "C03", "C10", "A08"}


def time_unverified(e: dict) -> bool:
    """PREREG: a time that cannot be established counts as date_only (audit 2026-12-03 found default
    pre-open times whose own evidence says the time was never verified)."""
    return (e["time_precision"] != "date_only" and e["id"] not in TIME_OK
            and bool(UNVERIFIED_TIME.search(e.get("timestamp_evidence", ""))))


def pub_time(e: dict) -> tuple[pd.Timestamp, bool]:
    if e["time_precision"] == "date_only" or (STRICT_TIME and time_unverified(e)):
        return pd.Timestamp(f"{e['et_date']} 23:59", tz=ET).tz_convert("UTC"), True
    t = pd.Timestamp(e["first_public_utc"])
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t, False


def entry_session(t: pd.Timestamp, lag=ENTRY_LAG) -> int:
    return int(np.searchsorted(OPEN_UTC.asi8, (t + lag).value, side="left"))


def btc_24h(t: pd.Timestamp, k: int, h: int) -> float:
    hb = tick(REFERENCE_24H).hourly
    if hb is None or k + h >= len(S):
        return math.nan
    after = hb[hb.index >= t + BTC_LAG]
    ex = hb[hb.index >= OPEN_UTC[k + h]]
    if not len(after) or not len(ex) or ex.index[0] - OPEN_UTC[k + h] > pd.Timedelta(hours=2):
        return math.nan
    return -(float(ex["Open"].iloc[0]) / float(after["Open"].iloc[0]) - 1.0)


def price_events(events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        t, date_only = pub_time(e)
        k = entry_session(t)
        syms = [s for s in proxies_for(e) if tick(s).ok]
        r = {
            "id": e["id"], "direction": e["direction"], "theme": e["theme"], "event_type": e["event_type"],
            "severity": e["severity"], "precision": e["time_precision"], "et_date": e["et_date"],
            "price_reaction_in_sources": bool(e.get("price_reaction_in_sources")),
            "headline": e["headline"], "pub_utc": t.isoformat(), "proxy": "+".join(syms),
            "entry_session": S[k].date().isoformat() if k < len(S) else None, "k": k,
        }
        if k >= len(S) or not syms:
            rows.append(r)
            continue
        gaps, regime = [], []
        for s in syms:
            tk = tick(s)
            p0, how = tk.p0(t, date_only, e["et_date"])
            if np.isfinite(p0) and np.isfinite(tk.o[k]):
                gaps.append(tk.o[k] / p0 - 1.0)
            if np.isfinite(tk.sma50[k - 1]):
                regime.append(tk.c[k - 1] / tk.sma50[k - 1] - 1.0)
            r["p0_how"] = how
        r["gap"] = float(np.mean(gaps)) if gaps else math.nan
        r["vs_sma50"] = float(np.mean(regime)) if regime else math.nan
        for rule in RULES:
            vals = [tick(s).table.at[S[k], rule_name(rule)] for s in syms if S[k] in tick(s).table.index]
            vals = [v for v in vals if np.isfinite(v)]
            r[f"short_{rule_name(rule)}"] = float(np.mean(vals)) if vals and len(vals) == len(syms) else math.nan
        inv = THEME_INVERSE.get(e["theme"])
        for h in HOLDS:
            if inv and tick(inv).ok and k + h < len(S):
                o = tick(inv).o
                r[f"inv_hold{h}"] = o[k + h] / o[k] - 1.0 if np.isfinite(o[k]) and np.isfinite(o[k + h]) else math.nan
            if e["theme"] == "CRYPTO":
                r[f"btc24_hold{h}"] = btc_24h(t, k, h)
        rows.append(r)
    return pd.DataFrame(rows)


def decluster(df: pd.DataFrame) -> pd.Series:
    """Keep the first event per (direction, theme/proxy); drop events entering within DECLUSTER sessions of a kept one."""
    keep = pd.Series(False, index=df.index)
    for _, g in df[df["entry_session"].notna()].groupby(["direction", "proxy"]):
        last = None
        for i in g.sort_values(["k", "pub_utc"]).index:
            if last is None or df.at[i, "k"] - last > DECLUSTER:
                keep[i] = True
                last = df.at[i, "k"]
    return keep


# ---------------------------------------------------------------- baselines
def basket_baseline(proxy: str, rule) -> pd.Series:
    """Per-session short return (gross) of the equal-weight proxy basket for every 2026 entry session."""
    syms = proxy.split("+")
    cols = [tick(s).table[rule_name(rule)] for s in syms]
    m = pd.concat(cols, axis=1)
    out = m.mean(axis=1)
    out[m.isna().any(axis=1)] = math.nan
    return out[out.index >= YEAR_START].dropna()


def half_of(day: pd.Timestamp) -> str:
    return "H1" if day < H2_START else "H2"


_BASE: dict = {}


def baseline(proxy: str, rule, half: str) -> np.ndarray:
    key = (proxy, rule_name(rule), half)
    if key not in _BASE:
        b = basket_baseline(proxy, rule)
        _BASE[key] = b[[half_of(d) == half for d in b.index]].to_numpy(float)
    return _BASE[key]


def sign(direction: str) -> float:
    return 1.0 if direction == "negative" else -1.0  # favourable = short after bad news, long after good news


def add_excess(df: pd.DataFrame, rules=RULES) -> pd.DataFrame:
    for rule in rules:
        col = f"short_{rule_name(rule)}"
        ex = []
        for _, r in df.iterrows():
            v = r.get(col, math.nan)
            if r["entry_session"] is None or not np.isfinite(v):
                ex.append(math.nan)
                continue
            if r["direction"] == "positive" and rule[0] != "hold":
                ex.append(math.nan)  # brackets are defined for shorts only
                continue
            b = baseline(r["proxy"], rule, half_of(pd.Timestamp(r["entry_session"])))
            s = sign(r["direction"])
            ex.append(s * v - s * float(np.mean(b)) if len(b) else math.nan)
        df[f"fav_{rule_name(rule)}"] = [sign(d) * v if np.isfinite(v) and (d == "negative" or rule[0] == "hold") else math.nan
                                         for d, v in zip(df["direction"], df[col])]
        df[f"excess_{rule_name(rule)}"] = ex
    return df


def permutation_p(sub: pd.DataFrame, rule, n=N_PERM, seed=20261203) -> float:
    """One-sided p: share of random same-proxy, same-half entry draws whose mean favourable return >= observed."""
    col = f"fav_{rule_name(rule)}"
    sub = sub[np.isfinite(sub[col])]
    if sub.empty:
        return math.nan
    rng = np.random.default_rng(seed)
    obs = sub[col].mean()
    total = np.zeros(n)
    for _, r in sub.iterrows():
        b = sign(r["direction"]) * baseline(r["proxy"], rule, half_of(pd.Timestamp(r["entry_session"])))
        total += b[rng.integers(0, len(b), size=n)]
    return float(np.mean(total / len(sub) >= obs))


def stats(x, cost=MAIN_COST) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if not len(x):
        return {"n": 0}
    net = x - cost
    sd = net.std(ddof=1) if len(x) > 1 else math.nan
    return {"n": int(len(x)), "mean_net": float(net.mean()), "median_net": float(np.median(net)),
            "win": float((net > 0).mean()), "t_net": float(net.mean() / (sd / math.sqrt(len(x)))) if len(x) > 1 and sd > 0 else math.nan}


def ex_stats(x) -> dict:
    x = np.asarray([v for v in x if np.isfinite(v)], float)
    if not len(x):
        return {"n": 0}
    sd = x.std(ddof=1) if len(x) > 1 else math.nan
    return {"n_excess": int(len(x)), "mean_excess": float(x.mean()), "t_excess": float(x.mean() / (sd / math.sqrt(len(x)))) if len(x) > 1 and sd > 0 else math.nan}


def gap_bucket(g: float) -> str:
    if not np.isfinite(g):
        return "na"
    if g <= -0.03:
        return "fell>=3%"
    if g < -0.01:
        return "fell1-3%"
    return "fell<1%_or_up"


def summarize(df: pd.DataFrame) -> dict:
    out: dict = {"n_events": int(len(df)), "n_priced": int(df["entry_session"].notna().sum())}
    neg = df[(df["direction"] == "negative") & df["entry_session"].notna()].copy()
    pos = df[(df["direction"] == "positive") & df["entry_session"].notna()].copy()
    main = neg[neg["kept"]]
    hold = ("hold", MAIN_H)
    hn = rule_name(hold)
    out["n_negative"], out["n_negative_main"], out["n_positive"] = int(len(neg)), int(len(main)), int(len(pos))

    # ---- primary criterion
    entry = pd.to_datetime(main["entry_session"])
    h1, h2, rec = main[entry < H2_START], main[entry >= H2_START], main[entry >= RECENT_START]
    crit = {
        "all": {**stats(main[f"fav_{hn}"]), **ex_stats(main[f"excess_{hn}"])},
        "H1": {**stats(h1[f"fav_{hn}"]), **ex_stats(h1[f"excess_{hn}"])},
        "H2": {**stats(h2[f"fav_{hn}"]), **ex_stats(h2[f"excess_{hn}"])},
        "recent_from_0901": {**stats(rec[f"fav_{hn}"]), **ex_stats(rec[f"excess_{hn}"])},
        "perm_p": permutation_p(main, hold),
    }
    c = crit
    crit["pass"] = {
        "1_mean_net_gt0": bool(c["all"].get("mean_net", -1) > 0),
        "2_H1_H2_excess_gt0": bool(c["H1"].get("mean_excess", -1) > 0 and c["H2"].get("mean_excess", -1) > 0),
        "3_recent_excess_gt0": bool(c["recent_from_0901"].get("mean_excess", -1) > 0),
        "4_perm_p_lt_0.10": bool(np.isfinite(c["perm_p"]) and c["perm_p"] < 0.10),
    }
    crit["verdict"] = "통과" if all(crit["pass"].values()) else "불통과"
    out["primary"] = crit

    # ---- holds x samples x costs
    tbl = []
    for name, sub in (("main_declustered", main), ("all_negative", neg)):
        for h in HOLDS:
            rn = f"hold{h}"
            for cn, cv in COSTS.items():
                tbl.append({"sample": name, "hold": h, "cost": cn, **stats(sub[f"fav_{rn}"], cv), **{"excess": ex_stats(sub[f"excess_{rn}"]).get("mean_excess")}})
    out["holds"] = tbl

    # ---- what the user can actually buy (inverse ETFs) and 24h BTC reference
    inv = []
    for h in HOLDS:
        col = f"inv_hold{h}"
        if col in main:
            for th, g in main.groupby("theme"):
                if g[col].notna().any():
                    inv.append({"theme": th, "hold": h, **stats(g[col])})
    out["inverse_long"] = inv
    out["btc_24h_reference"] = [{"hold": h, **stats(main[main["theme"] == "CRYPTO"].get(f"btc24_hold{h}", pd.Series(dtype=float)))} for h in HOLDS]

    # ---- bracket grid (time stop 10)
    out["brackets_h10"] = [{"tp": x, "sl": y, **stats(main[f"fav_br{int(x*100)}_{int(y*100)}_h10"]),
                            "excess": ex_stats(main[f"excess_br{int(x*100)}_{int(y*100)}_h10"]).get("mean_excess")}
                           for x, y in BRACKETS]

    # ---- reaction decomposition: gap (before you can trade) vs drift (after)
    dec = []
    for name, sub in (("negative_main", main), ("negative_all", neg), ("positive", pos)):
        s = sign(sub["direction"].iloc[0]) if len(sub) else 1.0
        dec.append({"sample": name, "n": int(len(sub)), "mean_gap_fav": float((-s * sub["gap"]).mean()) if len(sub) else None,
                    **{f"drift_fav_h{h}": float(sub[f"fav_hold{h}"].mean()) for h in HOLDS},
                    **{f"excess_h{h}": float(sub[f"excess_hold{h}"].mean()) for h in HOLDS}})
    out["decomposition"] = dec

    # ---- H2 delay hypothesis (gap buckets) and other ex-ante cells
    cells = []
    main = main.assign(gap_bucket=main["gap"].map(gap_bucket),
                       regime=np.select([main["vs_sma50"] > 0, main["vs_sma50"] <= 0], ["above_sma50", "below_sma50"], "na"),
                       half=np.where(pd.to_datetime(main["entry_session"]) < H2_START, "H1", "H2"),
                       exact=np.where(main["precision"] == "date_only", "date_only", "exact_or_hour"))
    for dim in ("gap_bucket", "severity", "theme", "event_type", "regime", "exact", "price_reaction_in_sources"):
        for val, g in main.groupby(dim):
            for half, gh in [("all", g)] + list(g.groupby("half")):
                cells.append({"dim": dim, "value": str(val), "half": half, **stats(gh[f"fav_{hn}"]),
                              "excess": ex_stats(gh[f"excess_{hn}"]).get("mean_excess")})
    out["cells"] = cells
    out["n_cells_reported"] = len(cells)

    # ---- select-in-H1 / confirm-in-H2, and rolling quarter-to-next-quarter
    def best(sub):
        sc = {rule_name(r): sub[f"excess_{rule_name(r)}"].mean() for r in RULES}
        sc = {k: v for k, v in sc.items() if np.isfinite(v)}
        return max(sc, key=sc.get) if sc else None

    m_entry = pd.to_datetime(main["entry_session"])
    b1 = best(main[m_entry < H2_START])
    out["h1_select_h2_confirm"] = {"rule": b1, "H1": ex_stats(main[m_entry < H2_START][f"excess_{b1}"]) if b1 else None,
                                   "H2": {**ex_stats(main[m_entry >= H2_START][f"excess_{b1}"]),
                                          **stats(main[m_entry >= H2_START][f"fav_{b1}"])} if b1 else None}
    q = m_entry.dt.quarter
    roll, fwd = [], []
    for qq in (1, 2, 3):
        b = best(main[q == qq])
        nxt = main[q == qq + 1]
        if b is None:
            continue
        roll.append({"pick_in": f"Q{qq}", "rule": b, "apply_to": f"Q{qq+1}", **ex_stats(nxt[f"excess_{b}"]),
                     "mean_net": stats(nxt[f"fav_{b}"]).get("mean_net")})
        fwd.extend(nxt[f"excess_{b}"].dropna().tolist())
    out["rolling_quarter"] = {"steps": roll, "chained": ex_stats(fwd)}

    # ---- bias disclosure: events whose sources do not mention a price reaction
    clean = main[~main["price_reaction_in_sources"]]
    out["no_price_mention"] = {**stats(clean[f"fav_{hn}"]), **ex_stats(clean[f"excess_{hn}"]),
                               "perm_p": permutation_p(clean, hold) if len(clean) else None}
    # ---- positive events (H3)
    pe = pd.to_datetime(pos["entry_session"])
    out["positive_long"] = {"all": {**stats(pos[f"fav_{hn}"]), **ex_stats(pos[f"excess_{hn}"]), "perm_p": permutation_p(pos, hold) if len(pos) else None},
                            "H1": ex_stats(pos[pe < H2_START][f"excess_{hn}"]), "H2": ex_stats(pos[pe >= H2_START][f"excess_{hn}"])}
    # ---- baseline (random-day short) means for context
    out["baseline_short_hold5"] = {p: {h: float(np.mean(baseline(p, hold, h))) for h in ("H1", "H2")}
                                   for p in sorted(set(main["proxy"]))}
    return out


def main() -> None:
    frozen = json.loads((ROOT / "events_frozen.json").read_text(encoding="utf-8"))
    events = frozen["events"]
    RES.mkdir(exist_ok=True)
    df = price_events(events)
    df["kept"] = decluster(df)
    df = add_excess(df)
    df.drop(columns=["k"]).to_csv(RES / "events_priced.csv", index=False, encoding="utf-8-sig")
    summary = summarize(df)
    (RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    p = summary["primary"]
    print(json.dumps({k: p[k] for k in ("all", "H1", "H2", "recent_from_0901", "perm_p", "pass", "verdict")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
