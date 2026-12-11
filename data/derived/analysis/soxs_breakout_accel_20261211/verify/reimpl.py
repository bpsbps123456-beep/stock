"""Independent reimplementation from BRIEF.md only (no breakout.py/accel.py/study.py).

Line A (failed-rebound-high breakout) cells (D5,a2,f1), (D5,a3,f2), (D7,a2,f1),
line C (OPEN, D5), line D (PREV, D5): events, entry, F30, same-month same-minute
null N_F30, fake-line F30 for delta -1.5/-0.75/+0.75/+1.5 %.
Part 2 rules sma5_above, prev1_up, gap_dn0.

Conventions taken from BRIEF.md (and, for items it marks '앞 연구와 같음', from the
prior studies' BRIEF.md files, not their code):
- regular session = XNYS open..close, feed=='sip', bar start in [open, close)
- half days excluded from events and nulls (only 2026-11-27 inside Jul-Dec 9)
- open O = 09:30 bar open; close C = open of bar starting at session close
- F30 = open of bar (entry+30) / P0 - 1, close C if past the session
- null = mean over same-month other eval days at the same ET minute
  (if < 10 other days, add the whole previous month)

Interpretation choices for line A (BRIEF ambiguity) are parametrised so variants
can be compared: see `line_a_events`.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import exchange_calendars as xc

ROOT = Path(__file__).resolve().parents[5]
CACHE = ROOT / "data/derived/analysis/soxs_minute_run_20261211/cache/m1_SOXS.parquet"
HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"

START, END = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-09")
DELTAS = [-0.015, -0.0075, 0.0075, 0.015]
DKEYS = ["PL-1.5", "PL-0.75", "PL+0.75", "PL+1.5"]


def load_days():
    df = pd.read_parquet(CACHE)
    s = df[df.feed == "sip"].sort_values("start").reset_index(drop=True)
    cal = xc.get_calendar("XNYS")
    sch = cal.schedule.loc["2026-04-01":"2026-12-09"]
    st = s.start.values
    days = {}
    for d, r in sch.iterrows():
        op, cl = r.open, r.close
        a = np.searchsorted(st, np.datetime64(op.tz_convert("UTC").tz_localize(None)), "left")
        b = np.searchsorted(st, np.datetime64(cl.tz_convert("UTC").tz_localize(None)), "left")
        x = s.iloc[a:b]
        assert len(x) == int((cl - op).total_seconds() // 60), d
        cbar = s.iloc[b] if b < len(s) and s.start.iloc[b] == cl else None
        C = float(cbar.open) if cbar is not None else float(x.close.iloc[-1])
        # premarket last bar = bar starting 09:29 (or last bar before open)
        pre = s.iloc[max(a - 1, 0)]
        pre_ok = pre.start == op - pd.Timedelta(minutes=1)
        pre_last = s.iloc[a - 1] if a > 0 and (op - s.start.iloc[a - 1]) < pd.Timedelta(hours=6) else None
        days[d.normalize().tz_localize(None) if d.tzinfo else d] = dict(
            o=x.open.values.astype(float), h=x.high.values.astype(float),
            l=x.low.values.astype(float), c=x.close.values.astype(float),
            v=x.volume.values.astype(float), C=C, O=float(x.open.iloc[0]),
            half=(cl - op) < pd.Timedelta(hours=6, minutes=30),
            pre929=float(pre.close) if pre_ok else np.nan,
            pre_last=float(pre_last.close) if pre_last is not None else np.nan,
        )
    return days


def fwd(dd, j, k=30):
    """F_k from entry bar j (entry = open of bar j)."""
    n = len(dd["o"])
    p0 = dd["o"][j]
    if j + k < n:
        return dd["o"][j + k] / p0 - 1
    return dd["C"] / p0 - 1


def first_cross(dd, base, line, start_below_required=True):
    """From bar `base` (inclusive): close first strictly below line, then first close strictly above.
    Returns breakout bar index or None."""
    c = dd["c"]
    below = False
    for i in range(base, len(c)):
        if not below:
            if c[i] < line:
                below = True
            continue
        if c[i] > line:
            return i
    return None


def crash_bar(dd, D):
    hm = np.maximum.accumulate(dd["h"])
    idx = np.nonzero(dd["l"] <= hm * (1 - D))[0]
    return int(idx[0]) if len(idx) else None


def line_a_events(dd, D, a, f, peak_incl_lowbar=False, same_bar_fail=True, line_update=False):
    """Returns (breakout bar, line, fail bar) or None.
    Defaults = my primary reading of BRIEF:
    - peak = max high of bars strictly after the low bar
    - failure may be confirmed on the same bar that lifts peak to >= L(1+a)
    - once a line is set, it is fixed until a new low (peak no longer updated)
    """
    k0 = crash_bar(dd, D)
    if k0 is None:
        return None
    h, l, c = dd["h"], dd["l"], dd["c"]
    L = l[k0]
    peak = h[k0] if peak_incl_lowbar else None
    line = None
    fb = None
    armed_prev = False
    for i in range(k0 + 1, len(c)):
        if l[i] < L:
            L = l[i]
            peak = h[i] if peak_incl_lowbar else None
            line = None
            fb = None
            armed_prev = False
            continue
        if line is not None and c[i] > line:
            return i, line, fb, k0
        if line is not None and not line_update:
            continue
        armed_before = peak is not None and peak >= L * (1 + a)
        peak = h[i] if peak is None else max(peak, h[i])
        armed = peak >= L * (1 + a)
        ok = armed if same_bar_fail else armed_before
        if ok and c[i] <= peak * (1 - f):
            if line is None or peak > line:
                line = peak
                fb = i
    return None


def line_cd_event(dd, D, lineval):
    k0 = crash_bar(dd, D)
    if k0 is None:
        return None
    b = first_cross(dd, k0, lineval)
    if b is None:
        return None
    return b, lineval, k0, k0


def main():
    days = load_days()
    keys = sorted(days)
    ev_days = [d for d in keys if START <= d <= END and not days[d]["half"]]
    prevC = {keys[i]: days[keys[i - 1]]["C"] for i in range(1, len(keys))}
    print("eval days", len(ev_days), file=sys.stderr)

    # null pools
    def pool(d):
        same = [x for x in ev_days if x.month == d.month and x.year == d.year and x != d]
        if len(same) < 10:
            pm = (d.replace(day=1) - pd.Timedelta(days=1))
            same += [x for x in keys if x.month == pm.month and x.year == pm.year and not days[x]["half"]]
        return same

    def null_f30(d, j):
        vals = []
        for x in pool(d):
            if j < len(days[x]["o"]):
                vals.append(fwd(days[x], j))
        return float(np.mean(vals)) if vals else np.nan

    def build(cell, fn, variant=None):
        rows = []
        for d in ev_days:
            dd = days[d]
            r = fn(dd)
            if r is None:
                continue
            b, line, base, k0 = r
            j = b + 1
            if j >= len(dd["o"]):
                continue
            f30 = fwd(dd, j)
            pls = {}
            for dk, de in zip(DKEYS, DELTAS):
                fb = first_cross(dd, base, line * (1 + de))
                if fb is None or fb + 1 >= len(dd["o"]):
                    pls[dk] = np.nan
                else:
                    pls[dk] = fwd(dd, fb + 1)
            pv = [v for v in pls.values() if not np.isnan(v)]
            rows.append(dict(cell=cell, date=str(d.date()), k0=k0, brk=b, j=j, p0=dd["o"][j], line=line,
                             base=base, F30=f30, N_F30=null_f30(d, j),
                             PL_F30=float(np.mean(pv)) if pv else np.nan, **pls))
        return pd.DataFrame(rows)

    cells = {
        "A_D5_a2_f1": lambda dd: line_a_events(dd, 0.05, 0.02, 0.01),
        "A_D5_a3_f2": lambda dd: line_a_events(dd, 0.05, 0.03, 0.02),
        "A_D7_a2_f1": lambda dd: line_a_events(dd, 0.07, 0.02, 0.01),
        "C_D5": lambda dd: line_cd_event(dd, 0.05, dd["O"]),
    }
    out = {c: build(c, fn) for c, fn in cells.items()}
    rowsD = []
    for d in ev_days:
        pass
    # line D needs prev close (per day)
    def dfn_factory():
        def fn_day(d):
            return line_cd_event(days[d], 0.05, prevC[d])
        return fn_day
    # build D separately (needs date)
    rows = []
    for d in ev_days:
        dd = days[d]
        r = line_cd_event(dd, 0.05, prevC[d])
        if r is None:
            continue
        b, line, base, k0 = r
        j = b + 1
        if j >= len(dd["o"]):
            continue
        pls = {}
        for dk, de in zip(DKEYS, DELTAS):
            fb = first_cross(dd, base, line * (1 + de))
            pls[dk] = np.nan if (fb is None or fb + 1 >= len(dd["o"])) else fwd(dd, fb + 1)
        pv = [v for v in pls.values() if not np.isnan(v)]
        rows.append(dict(cell="D_D5", date=str(d.date()), k0=k0, brk=b, j=j, p0=dd["o"][j], line=line, base=base,
                         F30=fwd(dd, j), N_F30=null_f30(d, j), PL_F30=float(np.mean(pv)) if pv else np.nan, **pls))
    out["D_D5"] = pd.DataFrame(rows)

    # line A variants (for diagnosing mismatches)
    variants = {
        "peak_incl_lowbar": dict(peak_incl_lowbar=True),
        "fail_strictly_after_arm": dict(same_bar_fail=False),
        "line_update": dict(line_update=True),
    }
    var_out = {}
    for vn, kw in variants.items():
        for cell, (D, a, f) in {"A_D5_a2_f1": (.05, .02, .01), "A_D5_a3_f2": (.05, .03, .02), "A_D7_a2_f1": (.07, .02, .01)}.items():
            var_out[(vn, cell)] = build(cell, lambda dd, D=D, a=a, f=f, kw=kw: line_a_events(dd, D, a, f, **kw))

    # ---------------- Part 2 ----------------
    p2 = []
    for d in ev_days:
        i = keys.index(d)
        dd = days[d]
        r = dd["C"] / dd["O"] - 1
        prev = keys[i - 1]
        prev1 = days[prev]["C"] / days[prev]["O"] - 1
        closes5 = [days[keys[i - k]]["C"] for k in range(1, 6)]
        pc = days[prev]["C"]
        gap = dd["pre929"] / pc - 1
        p2.append(dict(date=str(d.date()), r=r, prev1_up=prev1 > 0, gap_dn0=gap < 0,
                       sma5_above=pc > np.mean(closes5), gap=gap, prev1=prev1))
    p2 = pd.DataFrame(p2)
    part2 = {}
    for rule in ["sma5_above", "prev1_up", "gap_dn0"]:
        sel = p2[p2[rule]]
        ns = p2[~p2[rule]]
        part2[rule] = dict(n_sel=int(len(sel)), n_not=int(len(ns)), mean_sel=float(sel.r.mean()),
                           mean_not=float(ns.r.mean()), diff=float(sel.r.mean() - ns.r.mean()))

    # ---------------- Compare with project results ----------------
    E = pd.read_csv(RES / "events.csv")
    M = json.loads((RES / "main.json").read_text(encoding="utf-8"))
    cmp = {}
    for cell, mine in out.items():
        theirs = E[E.cell == cell].copy()
        md = set(mine.date)
        td = set(theirs.date)
        both = sorted(md & td)
        m = mine.set_index("date").loc[both]
        t = theirs.set_index("date").loc[both]
        same_j = (m.j.values == t.j.values)
        d_f30 = np.abs(m.F30.values - t.F30.values)
        d_n = np.abs(m.N_F30.values - t.N_F30.values)
        d_pl = np.abs(m.PL_F30.values - t.PL_F30.values)
        d_line = np.abs(m.line.values - t.line.values)
        rec = dict(n_mine=len(mine), n_theirs=len(theirs), n_both=len(both),
                   only_mine=sorted(md - td), only_theirs=sorted(td - md),
                   same_entry_bar=int(same_j.sum()),
                   entry_mismatch=[dict(date=dt, j_mine=int(a), j_theirs=int(b), line_mine=float(lm), line_theirs=float(lt))
                                   for dt, a, b, lm, lt in zip(both, m.j.values, t.j.values, m.line.values, t.line.values) if a != b],
                   line_absdiff_max=float(np.nanmax(d_line)) if len(both) else None,
                   F30_absdiff_max=float(np.nanmax(d_f30)) if len(both) else None,
                   N_F30_absdiff_max=float(np.nanmax(d_n)) if len(both) else None,
                   PL_F30_absdiff_max=float(np.nanmax(d_pl)) if len(both) else None,
                   PL_nan_mismatch=int((np.isnan(m.PL_F30.values) != np.isnan(t.PL_F30.values)).sum()),
                   mean_F30_mine=float(mine.F30.mean()), mean_F30_theirs=float(theirs.F30.mean()),
                   mean_eff_mine=float((mine.F30 - mine.N_F30).mean()), mean_eff_theirs=float((theirs.F30 - theirs.N_F30).mean()),
                   mean_G3_mine=float((mine.F30 - mine.PL_F30).dropna().mean()),
                   mean_G3_theirs=float((theirs.F30 - theirs.PL_F30).dropna().mean()))
        per_delta = {}
        for dk in DKEYS:
            a_ = m[dk].values
            b_ = t[dk].values
            per_delta[dk] = dict(nan_mismatch=int((np.isnan(a_) != np.isnan(b_)).sum()),
                                 absdiff_max=float(np.nanmax(np.abs(a_ - b_))) if np.isfinite(a_ - b_).any() else None,
                                 n_mismatch_gt1e6=int((np.abs(a_ - b_) > 1e-6).sum()))
        rec["per_delta"] = per_delta
        # values for entry-matched rows only
        mm = same_j
        rec["F30_absdiff_max_samej"] = float(np.nanmax(d_f30[mm])) if mm.any() else None
        rec["N_F30_absdiff_max_samej"] = float(np.nanmax(d_n[mm])) if mm.any() else None
        cmp[cell] = rec

    var_cmp = {}
    for (vn, cell), mine in var_out.items():
        theirs = E[E.cell == cell]
        md, td = set(mine.date), set(theirs.date)
        both = sorted(md & td)
        mj = mine.set_index("date").loc[both].j.values
        tj = theirs.set_index("date").loc[both].j.values
        var_cmp[f"{vn}|{cell}"] = dict(n_mine=len(mine), n_theirs=len(theirs), only_mine=len(md - td),
                                       only_theirs=len(td - md), same_entry=int((mj == tj).sum()),
                                       mean_eff=float((mine.F30 - mine.N_F30).mean()))

    res = dict(
        note="Independent reimplementation from BRIEF.md (+ prior BRIEFs for '앞 연구와 같음' items). No project code read before final numbers.",
        eval_days=len(ev_days),
        cells={c: dict(n=len(df), mean_F30=float(df.F30.mean()), mean_N_F30=float(df.N_F30.mean()),
                       eff=float((df.F30 - df.N_F30).mean()),
                       G3=float((df.F30 - df.PL_F30).dropna().mean()), n_G3=int((df.F30 - df.PL_F30).notna().sum()))
               for c, df in out.items()},
        compare=cmp,
        line_a_variants=var_cmp,
        part2_mine=part2,
        part2_theirs={k: v for k, v in M.get("part2", {}).items()} if isinstance(M.get("part2"), dict) else None,
    )
    (HERE / "reimpl.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for c, df in out.items():
        df.to_csv(HERE / f"reimpl_events_{c}.csv", index=False)
    p2.to_csv(HERE / "reimpl_part2_days.csv", index=False)
    print(json.dumps(dict(cells=res["cells"], part2=part2), indent=1))


if __name__ == "__main__":
    main()
