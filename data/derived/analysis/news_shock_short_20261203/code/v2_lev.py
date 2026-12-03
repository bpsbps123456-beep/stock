"""User follow-up (2026-12-04): "soxs나 해당 섹터 마이너스 2배나 3배 레버리지 조합해".

Same events, entry rule (premarket, PREREG_v2.md) and filters as v2.py, but the position is the
theme's actual leveraged inverse ETF bought at the entry bar and sold at the open of day h (1, 2, 3).
Instrument map was fixed before computing (names checked with yfinance 2026-12-04). AI_POWER and OTHER
have no inverse ETF and drop out. Random-day baseline = buying the same ETF at the 04:00 ET premarket bar.
Run: py code/v2_lev.py  (downloads missing caches first)
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import yfinance as yf

import v2
from prices import CACHE

LEV = {  # theme -> {"3x": [...], "2x": [...]} ; a list means an equal-weight basket
    "SEMIS": {"3x": ["SOXS"], "2x": ["SSG"]},
    "MEMORY": {"3x": ["SOXS"], "2x": ["SSG"]},
    "AI_BIGTECH": {"3x": ["SQQQ"], "2x": ["QID"]},
    "SOFTWARE": {"3x": ["TECS"], "2x": ["REW"]},
    "BROAD_MARKET": {"3x": ["SPXU"], "2x": ["SDS"]},
    "AI_INFRA": {"2x": ["CORD"]},
    "CRYPTO": {"2x": ["SBIT"]},
    "QUANTUM": {"2x": ["IONZ", "RGTZ", "QBTZ"]},
    "EV_TSLA": {"2x": ["TSLZ"]},
}
HOLDS = (1, 2, 3)
COSTS = {"c10": 0.001, "c30": 0.003, "c60": 0.006}
CANDS = {"none": (), "below50 & not spy_below50": (("below50", True), ("spy_below50", False)),
         "below50 & not vix20": (("below50", True), ("vix20", False))}


def ensure_cache(syms: set[str]) -> None:
    for t in sorted(syms):
        if not (CACHE / f"dl_{t}.csv").exists():
            d = yf.download(t, start="2024-06-01", end="2026-12-05", auto_adjust=True, progress=False, multi_level_index=False)
            d[["Open", "High", "Low", "Close"]].to_csv(CACHE / f"dl_{t}.csv")
        if not (CACHE / f"hp_{t}.csv").exists():
            h = yf.download(t, start="2025-12-15", end="2026-12-05", interval="1h", auto_adjust=False, progress=False,
                            multi_level_index=False, prepost=True)
            h.index = h.index.tz_convert("UTC")
            h[["Open", "High", "Low", "Close"]].to_csv(CACHE / f"hp_{t}.csv")


def basket_long(syms: list[str], t: pd.Timestamp, k_event: int) -> dict:
    """Buy each ETF at its first eligible bar after the news (aligned to the event's trading day)."""
    out = {}
    ents = []
    for s in syms:
        x = v2.px(s).entry(t)
        if x is None:
            return {}
        if x[0] != k_event:
            x = v2.px(s).entry(v2.OPEN[k_event] - v2.LAG - pd.Timedelta(hours=6))
        ents.append((s, x))
    for h in HOLDS:
        vals = []
        for s, (k, p, _) in ents:
            o = v2.px(s).o
            vals.append(o[k + h] / p - 1 if k + h < len(v2.S) and np.isfinite(o[k + h]) else math.nan)
        out[h] = float(np.mean(vals)) if all(np.isfinite(vals)) else math.nan
    return out


_BASE: dict = {}


def baseline(syms: tuple[str, ...], half: str, h: int) -> np.ndarray:
    key = (syms, half, h)
    if key not in _BASE:
        vals = []
        for k in range(v2.Y0, len(v2.S) - h):
            day = v2.S[k]
            if ("H1" if day < v2.H2_START else "H2") != half:
                continue
            r = []
            for s in syms:
                p, o = v2.px(s).premarket_open(k), v2.px(s).o[k + h]
                r.append(o / p - 1 if np.isfinite(p) and np.isfinite(o) else math.nan)
            if all(np.isfinite(r)):
                vals.append(float(np.mean(r)))
        _BASE[key] = np.array(vals)
    return _BASE[key]


def stats(x: np.ndarray, cost: float) -> dict:
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    net = x - cost
    return {"n": int(len(x)), "mean_net": float(net.mean()), "median_net": float(np.median(net)), "win": float((net > 0).mean()),
            "worst": float(net.min()), "best": float(net.max())}


def perm_p(rows: pd.DataFrame, h: int, n: int = 20_000, seed: int = 5) -> float:
    rng = np.random.default_rng(seed)
    total = np.zeros(n)
    for _, r in rows.iterrows():
        pool = baseline(tuple(r["inst"].split("+")), r["half"], h)
        total += pool[rng.integers(0, len(pool), n)]
    return float(np.mean(total / len(rows) >= rows[f"lev_h{h}"].mean()))


def main() -> None:
    ensure_cache({s for m in LEV.values() for v in m.values() for s in v})
    ev = pd.read_csv(v2.RES / "v2_events.csv")
    for b in v2.BASE:
        ev[b] = ev[b].astype(bool)
    events = {e["id"]: e for e in json.loads((v2.ROOT / "events_frozen.json").read_text(encoding="utf-8"))["events"]}
    main_ = ev[(ev["direction"] == "negative") & ev["kept"]].copy()
    rows = []
    for _, r in main_.iterrows():
        m = LEV.get(r["theme"])
        if not m:
            continue
        t, _ = v2.E.pub_time(events[r["id"]])
        for lev in ("3x", "2x", "best"):
            syms = m.get(lev) if lev != "best" else (m.get("3x") or m.get("2x"))
            if not syms:
                continue
            res = basket_long(syms, t, int(r["k"]))
            if not res:
                continue
            row = {"id": r["id"], "theme": r["theme"], "lev": lev, "inst": "+".join(syms), "half": r["half"],
                   "entry_day": r["entry_day"], **{b: r[b] for b in v2.BASE}}
            for h in HOLDS:
                row[f"lev_h{h}"] = res[h]
                row[f"one_x_h{h}"] = r[f"short_h{h}"]
                b = baseline(tuple(syms), r["half"], h)
                row[f"lev_ex_h{h}"] = res[h] - float(b.mean()) if np.isfinite(res[h]) else math.nan
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(v2.RES / "v2_lev_events.csv", index=False, encoding="utf-8-sig")
    out = {}
    f = lambda v: f"{v*100:+.2f}%"
    for lev in ("best", "3x", "2x"):
        for cname, cf in CANDS.items():
            sub = df[(df["lev"] == lev) & v2.mask(df, cf)] if cf else df[df["lev"] == lev]
            for h in HOLDS:
                s = sub[np.isfinite(sub[f"lev_h{h}"])]
                rec = s[pd.to_datetime(s["entry_day"]) >= v2.RECENT]
                key = f"{lev}|{cname}|h{h}"
                out[key] = {
                    **{c: stats(s[f"lev_h{h}"].to_numpy(), cv) for c, cv in COSTS.items()},
                    "one_x_same_events": stats(s[f"one_x_h{h}"].to_numpy(), 0.001),
                    "excess": float(s[f"lev_ex_h{h}"].mean()) if len(s) else math.nan,
                    "H1": stats(s[s["half"] == "H1"][f"lev_h{h}"].to_numpy(), 0.001),
                    "H2": stats(s[s["half"] == "H2"][f"lev_h{h}"].to_numpy(), 0.001),
                    "recent": stats(rec[f"lev_h{h}"].to_numpy(), 0.001),
                    "perm_p": perm_p(s, h) if len(s) else math.nan,
                }
                o = out[key]
                if lev == "best" or cname == "none":
                    print(f"{lev:4s} {cname:26s} {h}일 n={o['c10']['n']:2d} 평균 {f(o['c10']['mean_net'])} (비용0.6% {f(o['c60']['mean_net'])}) "
                          f"중앙 {f(o['c10']['median_net'])} 승률 {o['c10']['win']:.0%} 최악 {f(o['c10']['worst'])} | 1배 {f(o['one_x_same_events']['mean_net'])} "
                          f"| 초과 {f(o['excess'])} p {o['perm_p']:.2f} | H1 {o['H1'].get('n',0)} {f(o['H1'].get('mean_net', math.nan))} "
                          f"H2 {o['H2'].get('n',0)} {f(o['H2'].get('mean_net', math.nan))} 최근 {o['recent'].get('n',0)} {f(o['recent'].get('mean_net', math.nan))}")
    by_inst = {}
    for (inst), g in df[df["lev"] == "best"].groupby("inst"):
        by_inst[inst] = {h: stats(g[f"lev_h{h}"].to_numpy(), 0.001) for h in HOLDS}
    out["by_instrument_best"] = by_inst
    for inst, d in by_inst.items():
        print("  ", inst, {h: (d[h]["n"], f(d[h]["mean_net"])) for h in HOLDS if d[h].get("n")})
    (v2.RES / "v2_lev.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
