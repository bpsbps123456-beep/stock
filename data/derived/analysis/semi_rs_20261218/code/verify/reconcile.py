"""Reconcile & audit: engine (results/engine) vs independent subset reimplementation (results/indep), META16 recomputation,
look-ahead truncation test, and hand checks of (entry date, config) holding returns rebuilt from raw 5-minute parquet.

Run:  py data/derived/analysis/semi_rs_20261218/code/verify/reconcile.py
Writes results/verify/reconcile.json and meta16_from_engine.csv; audit text lives in audit_findings.py. Does not modify engine/indep code or outputs.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
F = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

CACHE = os.path.join(F, "cache", "sip5m")
ENG = os.path.join(F, "results", "engine")
IND = os.path.join(F, "results", "indep")
OUT = os.path.join(F, "results", "verify")
TOL = 1e-9

SUB_SIG = ["S0|na|W3", "S0|na|W5", "S3|15m|W3", "S3|60m|W5", "S6|15m|W2", "S6|60m|W5", "S7|40m|W3", "S2|60m|W5"]
SUB_CFG = [f"{s}|K{k}|TOP" for s in SUB_SIG for k in (1, 3)]
M = 20


def d2s(x):
    return pd.Timestamp(x).date().isoformat()


# ============================================================================ 1. subset returns & signals
def compare_returns():
    e = pd.read_parquet(os.path.join(ENG, "config_returns_u51_open.parquet"))
    i = pd.read_parquet(os.path.join(IND, "subset_returns.parquet"))
    common = e.index.intersection(i.index)
    extra_i = [d2s(x) for x in i.index.difference(e.index)]
    extra_i_vals = {c: float(i.loc[i.index.difference(e.index), c].abs().max()) for c in SUB_CFG + ["EW"]}
    per = {}
    all_ok = True
    for c in SUB_CFG + ["EW"]:
        diff = (e.loc[common, c] - i.loc[common, c]).abs()
        bad = diff[diff > TOL]
        per[c] = {"max_abs_diff": float(diff.max()), "n_days_gt_1e-9": int(len(bad)),
                  "first_mismatch_dates": [d2s(x) for x in bad.index[:5]]}
        all_ok &= len(bad) == 0
    return all_ok, {"common_entry_dates": [d2s(common[0]), d2s(common[-1]), int(len(common))],
                    "indep_only_dates": extra_i, "indep_only_dates_max_abs_value": extra_i_vals,
                    "per_column": per}


def ordered(vals, s0, tickers):
    idx = [j for j in range(len(tickers)) if np.isfinite(vals[j])]
    return sorted(idx, key=lambda j: (-vals[j], -(s0[j] if np.isfinite(s0[j]) else -np.inf), tickers[j]))


def compare_signals():
    es = pd.read_parquet(os.path.join(ENG, "signals_u51.parquet"))
    isg = pd.read_parquet(os.path.join(IND, "subset_signals.parquet"))
    es = es.reindex(isg.index)
    out, all_ok = {}, True
    dates = isg.index.get_level_values(0).unique()
    tick = list(isg.loc[dates[0]].index)
    for c in SUB_SIG:
        a, b = es[c].to_numpy(), isg[c].to_numpy()
        nan_mis = int((np.isnan(a) != np.isnan(b)).sum())
        both = np.isfinite(a) & np.isfinite(b)
        ad = np.abs(a[both] - b[both])
        rd = ad / np.maximum(np.abs(b[both]), 1e-12)
        # rank agreement per decision day (full ordering with the engine's tie-break; S0 of same W from engine file)
        w = c.split("|")[2]
        s0c = f"S0|na|{w}"
        n_days, n_same_order, n_same_top1, n_same_top3, sp = 0, 0, 0, 0, []
        for d in dates:
            va = es.loc[d, c].to_numpy()
            vb = isg.loc[d, c].to_numpy()
            if not np.isfinite(va).any() and not np.isfinite(vb).any():
                continue
            s0 = es.loc[d, s0c].to_numpy()
            oa, ob = ordered(va, s0, tick), ordered(vb, s0, tick)
            n_days += 1
            n_same_order += oa == ob
            n_same_top1 += oa[:1] == ob[:1]
            n_same_top3 += oa[:3] == ob[:3]
            m = np.isfinite(va) & np.isfinite(vb)
            if m.sum() > 2:
                sp.append(pd.Series(va[m]).rank().corr(pd.Series(vb[m]).rank()))
        ok = nan_mis == 0 and (ad.max() if ad.size else 0) <= 1e-9 * 10 and n_same_order == n_days
        all_ok &= bool(ok)
        out[c] = {"n_nonnan": int(both.sum()), "nan_pattern_mismatch": nan_mis,
                  "max_abs_diff": float(ad.max()) if ad.size else 0.0,
                  "max_rel_diff": float(rd.max()) if rd.size else 0.0,
                  "decision_days_with_signal": n_days, "days_identical_full_order": int(n_same_order),
                  "days_same_top1": int(n_same_top1), "days_same_top3": int(n_same_top3),
                  "min_daily_spearman": float(min(sp)) if sp else None}
    return all_ok, out


def compare_picks():
    ep = pd.read_parquet(os.path.join(ENG, "picks_u51_open.parquet"))
    ih = pd.read_csv(os.path.join(IND, "subset_holdings.csv"), keep_default_na=False)
    ih["entry_date"] = pd.to_datetime(ih["entry_date"])
    n, mism = 0, []
    for _, row in ih.iterrows():
        d = row["entry_date"]
        if d not in ep.index:
            continue
        a = [t for t in str(ep.loc[d, row["config"]]).split(",") if t]
        b = [t for t in str(row["tickers"]).split(" ") if t]
        n += 1
        if a != b:
            mism.append({"entry": d2s(d), "config": row["config"], "engine": a, "indep": b})
    return {"n_compared": n, "n_mismatch": len(mism), "examples": mism[:5]}


# ============================================================================ 2. META16
def meta16():
    e = pd.read_parquet(os.path.join(ENG, "config_returns_u51_open.parquet"))
    i = pd.read_parquet(os.path.join(IND, "subset_returns.parquet"))
    ic = pd.read_csv(os.path.join(IND, "meta16_choice.csv"))
    ic["entry_date"] = pd.to_datetime(ic["entry_date"])
    ic = ic.set_index("entry_date")
    R = e[SUB_CFG].to_numpy()
    names = list(SUB_CFG)
    rows = []
    for j in range(len(e)):
        lo, hi = j - M - 1, j - 1          # rows d-M-1 .. d-2 inclusive
        if lo < 0:
            continue
        sc = np.prod(1.0 + R[lo:hi], axis=0) - 1.0
        best = max(sc)
        cand = sorted(n for n, s in zip(names, sc) if s == best)
        bid = cand[0]
        rows.append({"entry_date": e.index[j], "chosen": bid, "score": float(best), "ret": float(R[j, names.index(bid)]),
                     "window": [d2s(e.index[lo]), d2s(e.index[hi - 1])]})
    me = pd.DataFrame(rows).set_index("entry_date")
    common = me.index.intersection(ic.index)
    ch_mis = [d2s(d) for d in common if me.loc[d, "chosen"] != ic.loc[d, "chosen_id"]]
    sc_diff = float((me.loc[common, "score"] - ic.loc[common, "score"]).abs().max())
    im = i["META16"].dropna()
    cr = me.index.intersection(im.index)
    rdiff = (me.loc[cr, "ret"] - im.loc[cr]).abs()

    def cum(s, a, b):
        x = s.loc[a:b]
        return round(float(np.prod(1 + x) - 1), 6), int(len(x))

    wins = {"front": ("2026-07-01", "2026-10-30"), "back": ("2026-11-02", "2026-12-17"),
            "recent_q": ("2026-10-01", "2026-12-17"), "dec": ("2026-12-01", "2026-12-17")}
    cums = {k: {"engine_meta16": cum(me["ret"], *v), "indep_meta16": cum(im, *v)} for k, v in wins.items()}
    ok = len(ch_mis) == 0 and float(rdiff.max()) <= TOL
    first_e, first_i = d2s(me.index[0]), d2s(ic.index[0])
    me_out = me.reset_index()
    me_out["entry_date"] = me_out["entry_date"].dt.date.astype(str)
    me_out[["entry_date", "chosen", "score", "ret"]].to_csv(os.path.join(OUT, "meta16_from_engine.csv"), index=False)
    return ok, {"first_meta_date_engine_matrix": first_e, "first_meta_date_indep": first_i,
                "first_date_note": ("indep matrix starts at entry 2026-05-04 (all-cash row), engine at 05-05, so indep has its "
                                    "first full 20-day score window one entry date earlier; window offsets d-21..d-2 are identical"),
                "n_common": int(len(common)), "choice_mismatch_dates": ch_mis[:10], "n_choice_mismatch": len(ch_mis),
                "max_abs_score_diff": sc_diff, "max_abs_return_diff": float(rdiff.max()),
                "cum_returns": cums}


# ============================================================================ 3. look-ahead truncation test via engine module
def truncation_test(dates):
    sys.path.insert(0, os.path.join(F, "code", "engine"))
    import engine as E  # noqa: E402
    cal = E.Calendar(E.load_sessions())
    U = sorted(universe())
    panel = E.Panel(cal, U)
    full = E.compute_signals(cal, panel.close_ff)
    res = []
    for ds in dates:
        t = cal.sidx[date.fromisoformat(ds)]
        cf = panel.close_ff.copy()
        cf[cal.last_slot[t] + 1:] = np.nan          # erase every bar after decision time t 16:00
        tr = E.compute_signals(cal, cf)
        maxd, nanmis = 0.0, 0
        for sid in full:
            a, b = full[sid][t], tr[sid][t]
            nanmis += int((np.isnan(a) != np.isnan(b)).sum())
            m = np.isfinite(a) & np.isfinite(b)
            if m.any():
                maxd = max(maxd, float(np.abs(a[m] - b[m]).max()))
        res.append({"decision_date": ds, "n_signals": len(full), "max_abs_diff": maxd, "nan_mismatch": nanmis})
    # session/bar structure facts
    t27 = cal.sidx[date(2026, 11, 27)]
    bars27 = {b: int(cal.bar_end[b][t27] - cal.bar_start[b][t27]) for b in E.BARS}
    return res, {"n_sessions": cal.n, "has_2026-11-26": date(2026, 11, 26) in cal.sidx,
                 "slots_2026-11-27": int(cal.nslots[t27]), "bars_2026-11-27": bars27}


# ============================================================================ 4. hand checks from raw parquet (own minimal code)
class Raw:
    """Own minimal rebuild: regular 5m slot grid per session, ffill, grouped closes, opens."""

    def __init__(self, tickers):
        spy = pd.read_parquet(os.path.join(CACHE, "SPY.parquet"))
        mm = spy.index.hour * 60 + spy.index.minute
        self.sess = sorted(set(spy.index[(mm >= 570) & (mm < 960)].date))
        self.si = {d: k for k, d in enumerate(self.sess)}
        self.tickers = tickers
        self.df = {}
        for t in tickers:
            self.df[t] = pd.read_parquet(os.path.join(CACHE, f"{t}.parquet"))

    @staticmethod
    def end_min(d):
        return 780 if d == date(2026, 11, 27) else 960

    def _cache_day(self):
        if hasattr(self, "_byday"):
            return
        self._byday = {}
        for t, df in self.df.items():
            mm = df.index.hour * 60 + df.index.minute
            dd = df.index.date
            g = {}
            for k in range(len(df)):
                g.setdefault(dd[k], []).append((int(mm[k]), float(df["Open"].iat[k]), float(df["Close"].iat[k])))
            self._byday[t] = g

    def slots(self, t, d, carry):
        """filled closes of regular 5m slots of session d (None if no regular bar); returns (list, last_close)."""
        self._cache_day()
        rows = {m: c for m, o, c in self._byday[t].get(d, []) if 570 <= m < self.end_min(d)}
        if not rows:
            return None, carry
        out, last = [], carry
        for m in range(570, self.end_min(d), 5):
            if m in rows:
                last = rows[m]
            out.append(last)
        return out, last

    def opening(self, t, d):
        self._cache_day()
        rows = {m: o for m, o, c in self._byday[t].get(d, []) if 570 <= m < 600}
        for m in range(570, 600, 5):
            if m in rows:
                return rows[m]
        return None

    def px10(self, t, d):
        self._cache_day()
        rows = {m: c for m, o, c in self._byday[t].get(d, []) if 570 <= m < 600}
        for m in range(595, 565, -5):
            if m in rows:
                return rows[m]
        return None

    def build_bars(self, bar):
        """full grouped close matrix over all sessions: list of (session index, close per ticker)."""
        size = {"15m": 15, "40m": 40, "60m": 60, "240m": 240}
        key = ("bars", bar)
        if not hasattr(self, "_bars"):
            self._bars = {}
        if key in self._bars:
            return self._bars[key]
        per_t = {}
        for t in self.tickers:
            carry = None
            seq = []
            for k, d in enumerate(self.sess):
                sl, carry2 = self.slots(t, d, carry)
                n = (self.end_min(d) - 570) // 5
                if bar == "1d":
                    ends = [n]
                else:
                    st = size[bar] // 5
                    ends = list(range(st, n, st)) + [n]
                if sl is None:
                    seq.extend([(k, None)] * len(ends))
                else:
                    seq.extend([(k, sl[e - 1]) for e in ends])
                    carry = carry2
            per_t[t] = seq
        sess_idx = [k for k, _ in per_t[self.tickers[0]]]
        C = np.array([[np.nan if per_t[t][b][1] is None else per_t[t][b][1] for t in self.tickers]
                      for b in range(len(sess_idx))], dtype=float)
        self._bars[key] = (np.array(sess_idx), C)
        return self._bars[key]


BPD = {"15m": 26, "40m": 10, "60m": 7, "240m": 2, "1d": 1}


def raw_window(rw, bar, t, W):
    sidx, C = rw.build_bars(bar)
    inwin = np.where((sidx >= t - W + 1) & (sidx <= t))[0]
    a, e = inwin[0], inwin[-1] + 1
    P = C[a - 1:e]                              # n+1 rows: pre-window close + bar closes
    r_all = C[1:] / C[:-1] - 1.0                # r for bar k = r_all[k-1]
    r = r_all[a - 1:e - 1]
    B = np.array([np.nanmean(row) if np.isfinite(row).any() else np.nan for row in r])
    return P, r, B


def raw_signal(rw, sid, t):
    code, bar, w = sid.split("|")
    W = int(w[1:])
    N = len(rw.tickers)
    if code == "S0":
        bar = "1d"
    if t - W < 0:
        return np.full(N, np.nan)
    if code == "S2":
        if t - 2 * W < 0:
            return np.full(N, np.nan)
        return raw_signal(rw, f"S1|{bar}|W{W}", t) - raw_signal(rw, f"S1|{bar}|W{W}", t - W)
    P, r, B = raw_window(rw, bar, t, W)
    n = len(B)
    out = np.full(N, np.nan)
    for j in range(N):
        p, rr = P[:, j], r[:, j]
        if not np.isfinite(rr).all():
            continue
        x = np.log(1 + rr) - np.log(1 + B)
        L = np.cumsum(x)
        if code == "S0":
            v = x.sum()
        elif code == "S1":
            k = np.arange(1, n + 1)
            v = np.polyfit(k, L, 1)[0] * BPD[bar]
        elif code in ("S3", "S4"):
            up, dn = B > 0, B < 0
            if up.sum() < 3:
                continue
            v = rr[up].sum() / B[up].sum()
            if code == "S4":
                if dn.sum() < 3:
                    continue
                v = v - rr[dn].sum() / B[dn].sum()
        elif code == "S5":
            I = np.concatenate([[1.0], np.cumprod(1 + B)])
            tau = int(np.argmin(I[:n]))
            v = math.log(p[n] / p[tau]) - math.log(I[n] / I[tau])
        elif code == "S6":
            v = math.log(p[n] / p.min())
        elif code == "S7":
            pos = int(np.argmin(p))
            lo, hi = p[pos], p[:pos + 1].max()
            v = 1.5 if hi - lo < 0.005 * lo else min(1.5, max(0.0, (p[n] - lo) / (hi - lo)))
        elif code == "S8":
            if n <= 2:
                continue
            sd = np.std(x, ddof=1)
            if sd == 0:
                continue
            v = x.sum() / (sd * math.sqrt(n))
        elif code == "S9":
            v = L[-1] - max(0.0, L.max())
        else:
            raise ValueError(code)
        out[j] = v
    return out


def hand_check(rw, cfg, entry, variant, eng_val):
    parts = cfg.split("|")
    sid, K, side = "|".join(parts[:3]), int(parts[3][1:]), parts[4]
    d = date.fromisoformat(entry)
    di = rw.si[d]
    t = di - 1
    sig = raw_signal(rw, sid, t)
    s0 = raw_signal(rw, "S0|na|" + parts[2], t)
    tk = rw.tickers
    order = [j for j in range(len(tk)) if np.isfinite(sig[j])]
    order.sort(key=lambda j: (-sig[j], -s0[j], tk[j]))
    sel = order[:K] if side == "TOP" else order[::-1][:K]
    price = rw.opening if variant != "u51_10" else rw.px10
    legs = []
    for j in sel:
        p0 = price(tk[j], d)
        if p0 is None:
            continue
        if di == len(rw.sess) - 1:
            sl, _ = rw.slots(tk[j], d, None)
            p1 = sl[-1]
        else:
            p1 = price(tk[j], rw.sess[di + 1])
        legs.append((tk[j], p0, p1, p1 / p0 - 1.0))
    val = float(np.mean([x[3] for x in legs])) if legs else 0.0
    return {"variant": variant, "entry_date": entry, "decision_date": rw.sess[t].isoformat(), "config": cfg,
            "ranked_top": [tk[j] for j in order[:max(K, 5)]] if side == "TOP" else [tk[j] for j in order[::-1][:max(K, 5)]],
            "legs": [{"ticker": a, "entry_px": b, "exit_px": c, "ret": e} for a, b, c, e in legs],
            "handcheck_return": val, "engine_return": eng_val, "abs_diff": abs(val - eng_val),
            "ok": abs(val - eng_val) <= TOL}


def run_hand_checks():
    U51 = sorted(universe())
    C40 = sorted(universe(core=True))
    rw51, rw40 = Raw(U51), Raw(C40)
    rng = random.Random(1218)
    cr = {v: pd.read_parquet(os.path.join(ENG, f"config_returns_{v}.parquet")) for v in ("u51_open", "u51_10", "core40_open")}
    nh = pd.read_parquet(os.path.join(ENG, "n_held_u51_open.parquet"))
    cfgs = [c for c in cr["u51_open"].columns if c not in ("EW", "SOXX")]
    dates = [d2s(x) for x in cr["u51_open"].index if x >= pd.Timestamp("2026-07-01")]
    cases = []
    while len(cases) < 5:                                  # 5 random (entry, config) with a non-cash holding
        c, dd = rng.choice(cfgs), rng.choice(dates)
        if nh.loc[pd.Timestamp(dd), c] > 0:
            cases.append(("u51_open", c, dd, "random"))
    cases += [("u51_open", "S7|40m|W3|K3|TOP", "2026-11-30", "decision on half-day 11/27"),
              ("u51_open", "S5|60m|W5|K3|BOT", "2026-11-27", "entry on half-day 11/27 (decision 11/25, 11/26 closed)"),
              ("u51_open", "S9|15m|W2|K5|TOP", "2026-12-17", "last entry date, exit at 12/17 16:00 close"),
              ("u51_10", "S8|240m|W5|K3|TOP", "2026-09-15", "10:00 execution variant"),
              ("core40_open", "S4|1d|W20|K3|TOP", "2026-10-21", "core40 universe (B on 40)")]
    out = []
    for variant, c, dd, why in cases:
        rw = rw40 if variant == "core40_open" else rw51
        ev = float(cr[variant].loc[pd.Timestamp(dd), c])
        h = hand_check(rw, c, dd, variant, ev)
        h["why"] = why
        out.append(h)
    # EW and stock-level spot check from raw (u51_open) on a few dates
    ew_chk = []
    for dd in ["2026-07-01", "2026-11-27", "2026-11-30", "2026-12-17"]:
        d = date.fromisoformat(dd)
        di = rw51.si[d]
        legs = []
        for tk in U51:
            p0 = rw51.opening(tk, d)
            if p0 is None:
                continue
            p1 = rw51.slots(tk, d, None)[0][-1] if di == len(rw51.sess) - 1 else rw51.opening(tk, rw51.sess[di + 1])
            if p1 is None:
                continue
            legs.append(p1 / p0 - 1)
        ev = float(cr["u51_open"].loc[pd.Timestamp(dd), "EW"])
        ew_chk.append({"entry_date": dd, "raw_EW": float(np.mean(legs)), "engine_EW": ev, "n": len(legs),
                       "ok": abs(float(np.mean(legs)) - ev) <= TOL})
    return out, ew_chk


# ============================================================================ main
def main():
    os.makedirs(OUT, exist_ok=True)
    rok, rdet = compare_returns()
    sok, sdet = compare_signals()
    pdet = compare_picks()
    mok, mdet = meta16()
    trunc, calfacts = truncation_test(["2026-07-01", "2026-09-15", "2026-11-25", "2026-11-27", "2026-12-16"])
    hc, ew_chk = run_hand_checks()
    sys.path.insert(0, HERE)
    try:
        from audit_findings import AUDIT as audit  # noqa: E402
    except ImportError:
        audit = {"findings": [], "checked_ok": [], "verdict": "pending"}
    res = {
        "subset_match": bool(rok and sok and pdet["n_mismatch"] == 0),
        "details": {"returns": rdet, "signals": sdet, "picks": pdet, "returns_match": rok, "signals_match": sok},
        "meta16_match": bool(mok),
        "meta16": mdet,
        "lookahead_truncation_test": {"method": "engine.compute_signals on close_ff with every 5m slot after t's last regular "
                                                "slot set to NaN; compare all 249 signals at t with the full run",
                                      "results": trunc, "all_identical": all(x["max_abs_diff"] == 0.0 and x["nan_mismatch"] == 0
                                                                             for x in trunc)},
        "calendar_facts": calfacts,
        "audit_findings": audit["findings"],
        "audit_checked_ok": audit["checked_ok"],
        "hand_checks": {"n": len(hc), "all_ok": all(h["ok"] for h in hc), "cases": hc, "EW_spot": ew_chk},
    }
    res["verdict"] = audit["verdict"]
    with open(os.path.join(OUT, "reconcile.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({"subset_match": res["subset_match"], "returns_match": rok, "signals_match": sok,
                      "picks_mismatch": pdet["n_mismatch"], "meta16_match": mok,
                      "meta16_choice_mismatch": mdet["n_choice_mismatch"], "meta16_cum": mdet["cum_returns"],
                      "trunc": res["lookahead_truncation_test"]["all_identical"],
                      "hand": [(h["config"], h["entry_date"], round(h["handcheck_return"], 6), round(h["engine_return"], 6), h["ok"])
                               for h in hc], "ew": ew_chk}, indent=1, default=str))


if __name__ == "__main__":
    main()
