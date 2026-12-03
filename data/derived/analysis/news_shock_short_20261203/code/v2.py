"""2nd study (PREREG_v2.md): premarket entry, 3-day short, 512 price/trend filters, H1->H2 selection,
rolling quarters and a placebo of random event sets.
Run after v2_prices.py: py code/v2.py
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd

import engine as E
from prices import CACHE, THEME_INVERSE, proxies_for

ROOT, RES = E.ROOT, E.RES
HOLDS = [1, 2, 3, 4, 5]
MAIN_H, COST = 3, 0.001
COSTS = {"c10": 0.001, "c30": 0.003, "c60": 0.006}
LAG = pd.Timedelta(minutes=10)
BAD_PRINT = 0.08
N_PERM, N_PLACEBO = 20_000, 200
MIN_H1, MIN_H2, MIN_Q = 8, 4, 5
H2_START, RECENT = E.H2_START, E.RECENT_START

CAL = E.CAL
SCH = CAL.schedule.loc["2024-06-01":"2026-12-31"]
S = pd.DatetimeIndex(SCH.index).tz_localize(None).normalize()
OPEN = pd.DatetimeIndex(SCH["open"]).tz_convert("UTC")
POS = {d: i for i, d in enumerate(S)}
Y0 = int(S.searchsorted(pd.Timestamp("2026-01-01")))


# ---------------------------------------------------------------- prices
def daily(sym: str) -> pd.DataFrame:
    d = pd.read_csv(CACHE / f"dl_{sym.replace('^', '')}.csv", index_col=0, parse_dates=True)
    d.index = pd.DatetimeIndex(d.index).normalize()
    return d[~d.index.duplicated(keep="last")].reindex(S)


class Px:
    """Daily (adjusted) aligned to S plus pre/post-market 1h bars rescaled to the adjusted daily level."""

    def __init__(self, sym: str):
        self.sym = sym
        d = daily(sym)
        self.o, self.c = d["Open"].to_numpy(float), d["Close"].to_numpy(float)
        c = d["Close"]
        self.sma = {n: c.rolling(n, min_periods=n).mean().to_numpy(float) for n in (20, 30, 40, 50, 100, 175, 200)}
        self.kd = kalman_distance(self.c)
        h = pd.read_csv(CACHE / f"hp_{sym}.csv", index_col=0)
        h.index = pd.to_datetime(h.index, utc=True)
        h = h.dropna(subset=["Open"])
        et = h.index.tz_convert("America/New_York")
        h["day"] = et.tz_localize(None).normalize()
        h["min"] = et.hour * 60 + et.minute
        reg = h[(h["min"] >= 570) & (h["min"] < 960)]
        last_reg = reg.groupby("day")["Close"].last()
        adj = pd.Series(self.c, index=S).reindex(last_reg.index) / last_reg
        h["f"] = h["day"].map(adj).ffill().bfill()
        self.h = h
        kst = (h.index.hour + 9) % 24
        self.ok_bar = (kst >= 8) & (kst <= 23)
        self.bad_prints = 0

    def entry(self, t: pd.Timestamp) -> tuple[int, float, pd.Timestamp] | None:
        """First bar starting >= t+LAG whose start is inside KST 08-24: (trading day k, price, bar time)."""
        cand = self.h[(self.h.index >= t + LAG) & self.ok_bar]
        if cand.empty:
            return None
        b = cand.iloc[0]
        if b["day"] not in POS:
            return None
        k = POS[b["day"]] + (1 if b["min"] >= 960 else 0)
        px, ref = b["Open"] * b["f"], self.c[k - 1]
        if abs(px / ref - 1) > BAD_PRINT and abs(b["Open"] / b["Close"] - 1) > BAD_PRINT:
            px = b["Close"] * b["f"]
            self.bad_prints += 1
        return k, float(px), cand.index[0]

    def premarket_open(self, k: int) -> float:
        """Baseline entry: the 04:00 ET bar of session k (fallback: regular open)."""
        day = S[k]
        bars = self.h[(self.h["day"] == day) & (self.h["min"] >= 240) & (self.h["min"] < 300)]
        if len(bars):
            return float(bars["Open"].iloc[0] * bars["f"].iloc[0])
        return self.o[k]


def kalman_distance(c: np.ndarray, days: int = 10, rms_n: int = 25, r: float = 3.0) -> np.ndarray:
    """Daily port of the Kalman 5-zone distance (kalman_zones/code/core.py): (close-K)/RMS(close-K)."""
    g = 2.0 / (days + 1.0)
    s = g / (1 - g)
    q = r * s * s / (1 + s)
    K = np.full(len(c), np.nan)
    x, P = np.nan, 1.0
    for i, z in enumerate(c):
        if not np.isfinite(z):
            K[i] = x
            continue
        if not np.isfinite(x):
            x, P = z, 1.0
        Pp = P + q
        G = Pp / (Pp + r)
        x = x + G * (z - x)
        P = (1 - G) * Pp
        K[i] = x
    dev = c - K
    u = pd.Series(dev).pow(2).rolling(rms_n, min_periods=rms_n).mean().pow(0.5).to_numpy()
    return dev / u


_PX: dict[str, Px] = {}


def px(sym: str) -> Px:
    if sym not in _PX:
        _PX[sym] = Px(sym)
    return _PX[sym]


# ---------------------------------------------------------------- features at k-1
BASE = ["below20", "below50", "below100", "below200", "gateD", "gateSA", "finviz", "drawdown", "kalman_sell",
        "kalman_buy", "ret5_neg", "soxx_below100", "soxx_below20", "vix20", "spy_below50", "gap_fell1_3"]


def ticker_flags(p: Px, k: int) -> dict:
    j = k - 1
    c, sm = p.c, p.sma
    dd = False
    for i in range(max(0, j - 19), j + 1):
        hi = np.nanmax(p.c[max(0, i - 59):i + 1])
        if p.c[i] <= 0.9 * hi:
            dd = True
            break
    return {
        "below20": c[j] < sm[20][j], "below50": c[j] < sm[50][j], "below100": c[j] < sm[100][j], "below200": c[j] < sm[200][j],
        "gateD": c[j] < sm[200][j] and sm[50][j] < sm[200][j], "gateSA": c[j] > sm[50][j] > sm[200][j],
        "finviz": c[j] > sm[40][j] and c[j] > sm[175][j] and sm[30][j] > sm[40][j], "drawdown": dd,
        "kalman_sell": p.kd[j] <= -0.75, "kalman_buy": p.kd[j] >= 0.75, "ret5_neg": c[j] / c[j - 5] - 1 < 0,
    }


_VIX: list = []


def market_flags(k: int) -> dict:
    j = k - 1
    if not _VIX:
        _VIX.append(daily("^VIX")["Close"].ffill().to_numpy(float))
    sx, sp, vx = px("SOXX"), px("SPY"), _VIX[0]
    return {"soxx_below100": sx.c[j] < sx.sma[100][j], "soxx_below20": sx.c[j] < sx.sma[20][j],
            "vix20": vx[j] >= 20, "spy_below50": sp.c[j] < sp.sma[50][j]}


def basket_flags(syms: list[str], k: int, gap: float) -> dict:
    per = [ticker_flags(px(s), k) for s in syms]
    out = {key: float(np.mean([f[key] for f in per])) > 0.5 for key in per[0]}
    out.update(market_flags(k))
    out["gap_fell1_3"] = bool(-0.03 < gap <= -0.01) if np.isfinite(gap) else False
    return out


# ---------------------------------------------------------------- events
def price_events(events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        t, date_only = E.pub_time(e)
        syms = proxies_for(e)
        ent = [px(s).entry(t) for s in syms]
        if any(x is None for x in ent):
            rows.append({"id": e["id"], "direction": e["direction"], "valid": False})
            continue
        k = max(x[0] for x in ent)
        ent = [x if x[0] == k else px(s).entry(OPEN[k] - LAG - pd.Timedelta(hours=6)) for s, x in zip(syms, ent)]
        r = {"id": e["id"], "direction": e["direction"], "theme": e["theme"], "severity": e["severity"],
             "headline": e["headline"], "proxy": "+".join(syms), "k": k, "entry_day": S[k].date().isoformat(),
             "entry_bar_utc": min(x[2] for x in ent).isoformat(), "valid": True,
             "price_reaction_in_sources": bool(e.get("price_reaction_in_sources"))}
        gaps = []
        for s, x in zip(syms, ent):
            p0, _ = E.tick(s).p0(t, date_only, e["et_date"])
            gaps.append(x[1] / p0 - 1)
        r["gap"] = float(np.mean(gaps))
        et = min(x[2] for x in ent).tz_convert("America/New_York")
        mins = et.hour * 60 + et.minute
        r["session"] = "pre" if mins < 570 else ("reg" if mins < 960 else "post")
        for h in HOLDS:
            vals = [-(px(s).o[k + h] / x[1] - 1) if k + h < len(S) and np.isfinite(px(s).o[k + h]) else math.nan
                    for s, x in zip(syms, ent)]
            r[f"short_h{h}"] = float(np.mean(vals)) if all(np.isfinite(vals)) else math.nan
            inv = THEME_INVERSE.get(e["theme"])
            if inv:
                xi = px(inv).entry(t)
                r[f"inv_h{h}"] = (px(inv).o[xi[0] + h] / xi[1] - 1) if xi and xi[0] + h < len(S) and np.isfinite(px(inv).o[xi[0] + h]) else math.nan
        r.update(basket_flags(syms, k, r["gap"]))
        rows.append(r)
    return pd.DataFrame(rows)


def decluster(df: pd.DataFrame) -> pd.Series:
    keep = pd.Series(False, index=df.index)
    for _, g in df[df["valid"]].groupby(["direction", "proxy"]):
        last = None
        for i in g.sort_values(["k", "entry_bar_utc"]).index:
            if last is None or df.at[i, "k"] - last > E.DECLUSTER:
                keep[i] = True
                last = df.at[i, "k"]
    return keep


# ---------------------------------------------------------------- baselines (random-day premarket short)
_BL: dict = {}


def baseline_table(proxy: str) -> pd.DataFrame:
    """Per 2026 session k: premarket short return for each hold, the proxy flags, the 04:00 gap."""
    if proxy in _BL:
        return _BL[proxy]
    syms = proxy.split("+")
    rows = []
    for k in range(Y0, len(S) - 1):
        ent = [px(s).premarket_open(k) for s in syms]
        if not all(np.isfinite(ent)) or not all(np.isfinite(px(s).c[k - 1]) for s in syms):
            continue
        r = {"k": k, "day": S[k]}
        for h in HOLDS:
            v = [-(px(s).o[k + h] / x - 1) if k + h < len(S) else math.nan for s, x in zip(syms, ent)]
            r[f"short_h{h}"] = float(np.mean(v)) if all(np.isfinite(v)) else math.nan
        gap = float(np.mean([x / px(s).c[k - 1] - 1 for s, x in zip(syms, ent)]))
        r["gap"] = gap
        r.update(basket_flags(syms, k, gap))
        rows.append(r)
    t = pd.DataFrame(rows)
    t["half"] = np.where(t["day"] < H2_START, "H1", "H2")
    _BL[proxy] = t
    return t


def base_mean(proxy: str, half: str, h: int) -> float:
    t = baseline_table(proxy)
    return float(t.loc[t["half"] == half, f"short_h{h}"].mean())


# ---------------------------------------------------------------- filters
def filters() -> list[tuple]:
    singles = [((b, v),) for b in BASE for v in (True, False)]
    pairs = [((a, va), (b, vb)) for a, b in itertools.combinations(BASE, 2) for va in (True, False) for vb in (True, False)]
    return [()] + singles + pairs


def fname(f: tuple) -> str:
    return " & ".join(("" if v else "not ") + b for b, v in f) or "none"


def mask(df: pd.DataFrame, f: tuple) -> np.ndarray:
    m = np.ones(len(df), bool)
    for b, v in f:
        m &= (df[b].to_numpy(bool) == v)
    return m


def perm_p(sub: pd.DataFrame, h: int, seed: int, n: int = N_PERM) -> float:
    col = f"short_h{h}"
    sub = sub[np.isfinite(sub[col])]
    if sub.empty:
        return math.nan
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    for _, r in sub.iterrows():
        t = baseline_table(r["proxy"])
        pool = t.loc[t["half"] == r["half"], col].dropna().to_numpy()
        total += pool[rng.integers(0, len(pool), n)]
    return float(np.mean(total / len(sub) >= sub[col].mean()))


def summarize_rows(df: pd.DataFrame, h: int = MAIN_H, cost: float = COST) -> dict:
    x = df[f"short_h{h}"].dropna()
    ex = df.loc[x.index, f"excess_h{h}"]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "mean_net": float(x.mean() - cost), "median_net": float(x.median() - cost),
            "win": float(((x - cost) > 0).mean()), "excess": float(ex.mean())}


def select(df: pd.DataFrame, fl: list[tuple], h: int = MAIN_H) -> dict:
    """H1 top-1 (n_H1 >= MIN_H1) -> its H2 result; plus top-5."""
    col = f"excess_h{h}"
    h1, h2 = df[df["half"] == "H1"], df[df["half"] == "H2"]
    scored = []
    for f in fl[1:]:
        m1 = mask(h1, f)
        if m1.sum() < MIN_H1:
            continue
        scored.append((float(h1.loc[m1, col].mean()), f))
    scored.sort(key=lambda z: -z[0])
    out = []
    for s1, f in scored[:5]:
        m2 = mask(h2, f)
        out.append({"filter": fname(f), "f": f, "H1_n": int(mask(h1, f).sum()), "H1_excess": s1, "H2_n": int(m2.sum()),
                    "H2_excess": float(h2.loc[m2, col].mean()) if m2.sum() else math.nan})
    return {"top": out, "n_eligible": len(scored)}


def rolling(df: pd.DataFrame, fl: list[tuple], h: int = MAIN_H) -> dict:
    col = f"excess_h{h}"
    q = pd.to_datetime(df["entry_day"]).dt.quarter
    steps, chain = [], []
    for qq in (1, 2, 3):
        cur, nxt = df[q == qq], df[q == qq + 1]
        best = None
        for f in fl[1:]:
            m = mask(cur, f)
            if m.sum() >= MIN_Q:
                v = float(cur.loc[m, col].mean())
                if best is None or v > best[0]:
                    best = (v, f)
        if best is None:
            continue
        m = mask(nxt, best[1])
        vals = nxt.loc[m, col].dropna().tolist()
        steps.append({"pick_in": f"Q{qq}", "filter": fname(best[1]), "in_excess": best[0], "apply_to": f"Q{qq+1}",
                      "n": len(vals), "excess": float(np.mean(vals)) if vals else math.nan})
        chain += vals
    return {"steps": steps, "chained_n": len(chain), "chained_excess": float(np.mean(chain)) if chain else math.nan}


def placebo(main: pd.DataFrame, fl: list[tuple], h: int = MAIN_H, n_sets: int = N_PLACEBO) -> dict:
    """Same selection on random-entry 'events' (same proxy, same half) -> distribution of the H2 result."""
    rng = np.random.default_rng(7)
    pools = {}
    for p, hf in set(zip(main["proxy"], main["half"])):
        t = baseline_table(p)
        pool = t[(t["half"] == hf) & t[f"short_h{h}"].notna()].copy()
        pool[f"excess_h{h}"] = pool[f"short_h{h}"] - base_mean(p, hf, h)
        pools[(p, hf)] = pool[BASE + ["half", f"excess_h{h}"]].reset_index(drop=True)
    keys = list(zip(main["proxy"], main["half"]))
    res = []
    for _ in range(n_sets):
        rows = [pools[key].iloc[int(rng.integers(0, len(pools[key])))] for key in keys]
        sel = select(pd.DataFrame(rows).reset_index(drop=True), fl, h)
        res.append(sel["top"][0]["H2_excess"] if sel["top"] else math.nan)
    a = np.array([v for v in res if np.isfinite(v)])
    return {"n_sets": len(a), "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "values": a.tolist()}


def main() -> None:
    events = json.loads((ROOT / "events_frozen.json").read_text(encoding="utf-8"))["events"]
    df = price_events(events)
    df = df[df["valid"]].copy()
    df["kept"] = decluster(df).reindex(df.index).fillna(False)
    df["half"] = np.where(pd.to_datetime(df["entry_day"]) < H2_START, "H1", "H2")
    s = np.where(df["direction"] == "negative", 1.0, -1.0)
    for h in HOLDS:
        df[f"short_h{h}"] = s * df[f"short_h{h}"]  # favourable direction (long for positive news)
        df[f"excess_h{h}"] = [v - sg * base_mean(p, hf, h) if np.isfinite(v) else math.nan
                              for v, sg, p, hf in zip(df[f"short_h{h}"], s, df["proxy"], df["half"])]
    RES.mkdir(exist_ok=True)
    df.to_csv(RES / "v2_events.csv", index=False, encoding="utf-8-sig")

    main_ = df[(df["direction"] == "negative") & df["kept"] & df[f"short_h{MAIN_H}"].notna()].copy()
    rec = main_[pd.to_datetime(main_["entry_day"]) >= RECENT]
    out = {"n_main": int(len(main_)), "entry_session_counts": main_["session"].value_counts().to_dict(),
           "bad_prints": {k: v.bad_prints for k, v in _PX.items() if v.bad_prints}}
    out["unfiltered"] = {
        "holds": {h: {c: summarize_rows(main_, h, cv) for c, cv in COSTS.items()} for h in HOLDS},
        "H1": summarize_rows(main_[main_["half"] == "H1"]), "H2": summarize_rows(main_[main_["half"] == "H2"]),
        "recent": summarize_rows(rec), "perm_p": perm_p(main_, MAIN_H, 11),
        "regular_open_v1_h3": next(r for r in json.loads((RES / "summary.json").read_text(encoding="utf-8"))["holds"]
                                   if r["sample"] == "main_declustered" and r["hold"] == 3 and r["cost"] == "c10"),
    }
    u = out["unfiltered"]
    u["pass"] = {"1": u["holds"][MAIN_H]["c10"]["mean_net"] > 0, "2": u["H1"]["excess"] > 0 and u["H2"]["excess"] > 0,
                 "3": u["recent"].get("excess", -1) > 0, "4": u["perm_p"] < 0.10}
    inv = {}
    for th in ("SEMIS", "BROAD_MARKET", "CRYPTO", "AI_BIGTECH"):
        g = main_[main_["theme"] == th]
        if f"inv_h{MAIN_H}" in g and g[f"inv_h{MAIN_H}"].notna().any():
            v = g[f"inv_h{MAIN_H}"].dropna()
            inv[th] = {"n": int(len(v)), "mean_net": float(v.mean() - COST)}
    out["inverse_h3"] = inv
    pos = df[(df["direction"] == "positive") & df[f"short_h{MAIN_H}"].notna()]
    out["positive_long_h3"] = summarize_rows(pos)

    fl = filters()
    table = []
    for f in fl:
        m = mask(main_, f)
        sub = main_[m]
        r = {"filter": fname(f), "n": int(m.sum())}
        r.update({f"all_{k}": v for k, v in summarize_rows(sub).items() if k != "n"})
        for hf in ("H1", "H2"):
            ss = sub[sub["half"] == hf]
            r[f"{hf}_n"], r[f"{hf}_excess"] = int(len(ss)), float(ss[f"excess_h{MAIN_H}"].mean()) if len(ss) else math.nan
        rr = sub[pd.to_datetime(sub["entry_day"]) >= RECENT]
        r["recent_n"], r["recent_excess"] = int(len(rr)), float(rr[f"excess_h{MAIN_H}"].mean()) if len(rr) else math.nan
        table.append(r)
    ft = pd.DataFrame(table)
    ft.to_csv(RES / "v2_filters.csv", index=False, encoding="utf-8-sig")
    both = ft[(ft["H1_n"] >= MIN_H1) & (ft["H2_n"] >= MIN_H2)]
    out["filters"] = {"n_filters": len(fl) - 1, "n_both_halves_eligible": int(len(both)),
                      "share_both_positive": float(((both["H1_excess"] > 0) & (both["H2_excess"] > 0)).mean()),
                      "share_H2_positive_given_H1_positive": float((both.loc[both["H1_excess"] > 0, "H2_excess"] > 0).mean())}
    sel = select(main_, fl)
    if sel["top"]:
        f = sel["top"][0]["f"]
        h2 = main_[(main_["half"] == "H2") & mask(main_, f)]
        sel["top1_H2_perm_p"] = perm_p(h2, MAIN_H, 13) if len(h2) else math.nan
        sel["top1_H2_mean_net"] = float(h2[f"short_h{MAIN_H}"].mean() - COST) if len(h2) else math.nan
    sel["top5_H2_excess_mean"] = float(np.nanmean([t["H2_excess"] for t in sel["top"]])) if sel["top"] else math.nan
    for t in sel["top"]:
        t.pop("f")
    out["select_H1_confirm_H2"] = sel
    out["rolling"] = rolling(main_, fl)
    pl = placebo(main_, fl)
    out["placebo"] = {k: v for k, v in pl.items() if k != "values"}
    top1 = sel["top"][0]["H2_excess"] if sel["top"] else math.nan
    out["placebo"]["real_top1_H2_excess"] = top1
    out["placebo"]["real_rank_pct"] = float(np.mean(np.array(pl["values"]) < top1)) if np.isfinite(top1) else math.nan
    out["verdict_filters"] = {
        "2_H1top1_H2": bool(sel["top"] and sel["top"][0]["H2_n"] >= MIN_H2 and sel["top"][0]["H2_excess"] > 0 and sel.get("top1_H2_perm_p", 1) < 0.10),
        "3_rolling": bool(out["rolling"]["chained_excess"] > 0),
        "4_placebo_p90": bool(np.isfinite(top1) and top1 > pl["p90"]),
    }
    (RES / "v2_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o)), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_main", "entry_session_counts", "bad_prints")}, ensure_ascii=False, default=str))
    print(json.dumps(out["unfiltered"], ensure_ascii=False, indent=0, default=float)[:3000])


if __name__ == "__main__":
    main()
