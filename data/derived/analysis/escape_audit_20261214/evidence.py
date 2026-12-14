"""Separate old cash spells from new exits, and same-day alerts from advance warnings."""
import numpy as np
import pandas as pd

from accounts import PERIODS, grouped, EPS
from sources import FOCUS

MAIN = ["year", "h2", "q3", "q4", "nov", "dec", "since_rule"]


def slices(frame):
    yield from grouped(frame)
    for name in FOCUS:
        yield name, frame[frame.sym.eq(name)]


def episodes(days):
    """Split by open-to-open position. Start-end pieces are never treated as completed cycles."""
    rows, cash = [], []
    for name in MAIN:
        a, b = PERIODS[name]
        for sym, z in days.groupby("sym", sort=True):
            z = z.set_index("date").sort_index()
            w = z.loc[a:b]
            pos = w.pos.to_numpy()
            o, c, l = (w[k].to_numpy() for k in ["o", "c", "l"])
            starts = np.r_[0, np.flatnonzero(np.diff(pos)) + 1]
            stop = np.r_[starts[1:], len(pos)]
            ret = (np.r_[o, c[-1]][stop] / o[starts]) - 1
            states = pos[starts]
            before = z[z.index < w.index[0]]
            previous = int(before.pos.iloc[-1]) if len(before) else int(z.first_prev.iloc[0])
            for i, (s, t) in enumerate(zip(starts, stop)):
                d0 = w.index[s]
                d1 = w.index[t] if t < len(w) else w.index[-1]
                active = bool(s or pos[s] != previous)
                rows.append(dict(window=name, sym=sym, group=w.group.iloc[0], pos=pos[s],
                                 start=d0.date(), end=d1.date(), sessions=t-s,
                                 new_switch=active, end_mark=t == len(pos),
                                 first=o[s], last=o[t] if t < len(pos) else c[-1], asset_return=ret[i],
                                 worst_low=l[s:t].min()/o[s]-1))
            base = np.prod(1 + ret[states == 1]) - 1
            hold = c[-1] / o[0] - 1
            # Reset the first cash interval if the window opens in cash (including a day-one switch).
            no_carry = (base + 1) * (1 + ret[0] if pos[0] == 0 else 1) - 1
            cash_periods = ret[states == 0]
            worst = min(cash_periods.min(), 0.) if len(cash_periods) else 0.
            leave_best = (1 + base) * (1 + worst) - 1
            # A deliberately descriptive control: same share of days, without the binary switches.
            exposure = pos.mean()
            r = np.r_[o[1:], c[-1]] / o - 1
            timing = ((pos - exposure) * np.log1p(r)).sum()
            cash.append(dict(window=name, sym=sym, group=w.group.iloc[0], base=base, hold=hold,
                             start_cash=not pos[0], carried=not pos[0] and previous == 0,
                             initial_cash_move=ret[0] if not pos[0] else 0.,
                             no_carry=no_carry, omit_best=leave_best, best_saved=worst, timing_log=timing,
                             cash_spells=len(cash_periods), decline_spells=int((cash_periods < -EPS).sum()),
                             rebound_spells=int((cash_periods > EPS).sum())))
    return pd.DataFrame(rows), pd.DataFrame(cash)


def cash_summary(cash):
    rows = []
    for w, m in cash.groupby("window"):
        for key, x in slices(m):
            rows.append(dict(window=w, group=key, n=len(x), start_cash=int(x.start_cash.sum()),
                             already_cash=int(x.carried.sum()), spells=int(x.cash_spells.sum()),
                             declined=int(x.decline_spells.sum()), rebounded=int(x.rebound_spells.sum()),
                             timing_positive=int((x.timing_log > EPS).sum()), timing_med=x.timing_log.median(),
                             n_better=int((x.base - x.hold > EPS).sum()),
                             winning_no_initial=int((x.no_carry - x.hold > EPS).sum()),
                             winning_omit_best=int((x.omit_best - x.hold > EPS).sum()),
                             median_diff=(x.base - x.hold).median(), median_no_initial=(x.no_carry - x.hold).median(),
                             median_omit_best=(x.omit_best - x.hold).median()))
    return pd.DataFrame(rows)


def add_events(days):
    z = days.sort_values(["sym", "date"]).copy()
    by = z.groupby("sym")
    z["day_n"] = by.cumcount()
    z["lapse"] = z.day_n.where(z.warn)
    z["last_warn"] = z.groupby("sym").lapse.transform(lambda v: v.ffill().shift())
    z["fresh"] = z.last_warn.isna() | z.day_n.sub(z.last_warn).gt(5)
    # Start a new memory after each cash spell. Today's warning cannot count as an earlier day.
    z["spell"] = z.groupby("sym").pos.transform(lambda s: (s == 0).cumsum())
    z["prior"] = z.groupby(["sym", "spell"]).lapse.transform(lambda s: s.ffill().shift())
    z["earlier5"] = z.day_n.sub(z.prior).between(1,5)
    z["same_only"] = z.out & z.warn & ~z.earlier5
    z["fall10"] = (z.low5 <= -.10).astype(float).where(z.low5.notna())
    z["fall5"] = (z.low5 <= -.05).astype(float).where(z.low5.notna())
    z["entry_gap"] = z.o / by.c.shift() - 1
    z["next_gap"] = by.o.shift(-1) / z.c - 1
    z["change"] = by.pos.diff()
    z["distance_pre"] = by.c.shift() / z.red - 1
    z["distance_end"] = z.c / z.red - 1
    # First recorded 5m bar in which the warning could be known after bar close.
    shift = (z.date.dt.tz_localize("America/New_York") + pd.Timedelta(hours=12)).dt.tz_convert("Asia/Seoul")
    z["warn_kst"] = z.hit_orange + 5 + (shift.dt.hour * 60 + 1440 - 720)
    z["in_hours"] = ((z.warn_kst % 1440) >= 480) & z.warn
    z["step_conflict"] = ((z.zone > 0) & z.pos.eq(0)) | ((z.zone < 0) & z.pos.eq(1))
    return z


def warning_summary(z):
    """Outcomes are censored within each window; compare against enabled days with no alert."""
    rows, detail = [], []
    for name in MAIN:
        a, b = PERIODS[name]
        m = z.loc[z.date.between(a,b)].copy()
        idx = np.sort(m.date.unique())
        full = m.date.le(idx[-6])
        # Restrict the predictive comparison to the same eligible days, excluding today's exit.
        m["usable"] = full
        m["future_ok"] = full & m.enabled & ~m.out
        for g, x in slices(m):
            held = x[x.pos == 1]
            warns = held[held.warn]
            exits = held[held.out]
            row = dict(window=name, group=g, n=x.sym.nunique(), held=len(held),
                       enabled=int(held.enabled.sum()), warned=len(warns), red_first_bar=int((~warns.before_red).sum()),
                       red_same_day=int(warns.red_hit.sum()), upper_in_kst=int(warns.in_hours.sum()),
                       same_exit=int(warns.out.sum()), repeats5=int((~warns.fresh).sum()),
                       exit_count=len(exits), prior_5=int(exits.earlier5.sum()), same_only=int(exits.same_only.sum()),
                       zone_direction=int(x.zone.abs().gt(0).sum()), conflict=int(x.step_conflict.sum()),
                       ordinary=int(x.zone.abs().eq(1).sum()),
                       ordinary_conflict=int((x.zone.abs().eq(1) & x.step_conflict).sum()),
                       close_red_gap=exits.next_gap.median())
            rows.append(row)
            for kind, filt in (
                ("held", x.usable & x.pos.eq(1)),
                ("enabled", x.usable & x.enabled),
                ("survive", x.future_ok),
                ("fresh", x.future_ok & x.fresh),
                ("above_red", x.future_ok & ~x.red_hit),
            ):
                for alert, y in x[filt].groupby("warn"):
                    detail.append(dict(window=name, group=g, kind=kind, warning=bool(alert), days=len(y),
                                       names=y.sym.nunique(), unique_dates=y.date.nunique(),
                                       same_day=y.out.mean(), five_inc=y.out0to4.mean(),
                                       five_next=y.out1to5.mean(), fall5=y.fall5.mean(),
                                       fall10=y.fall10.mean(), mean_next5=y.next5.mean(),
                                       median_next5=y.next5.median(), mean_next1=y.next1.mean()))
    return pd.DataFrame(rows), pd.DataFrame(detail)


def matched_dates(z):
    """Uniform weight per date with both groups represented, instead of pooling correlated ticker-days."""
    out = []
    for window in MAIN:
        a,b = PERIODS[window]
        m = z[z.date.between(a,b)]
        m = m[m.enabled & ~m.out & (m.date <= np.sort(m.date.unique())[-6])]
        # Extra descriptive control. Only the "pre" bin is known in the morning.
        m = m.assign(pre=np.floor(m.distance_pre * 100), end=np.floor(m.distance_end * 100))
        for value in ("out1to5", "fall10", "next5", "next1"):
            for key in (["date"], ["sym"], ["date", "group"], ["date", "pre"], ["date", "end"]):
                pivot = m.groupby(key + ["warn"])[value].mean().unstack("warn").reindex(columns=[False, True]).dropna()
                delta = pivot[True] - pivot[False]
                out.append(dict(window=window, how="_".join(key), measure=value, n=len(delta),
                                warning=pivot[True].mean(), no_warning=pivot[False].mean(),
                                paired_delta=delta.mean(), median_delta=delta.median()))
    return pd.DataFrame(out)


def whipsaws(history):
    """Only completed cycles that actually started within the window. No terminal marks as exits."""
    rows = []
    for w, window in history.groupby("window"):
        for k, piece in slices(window):
            for position in (0, 1):
                g = piece[piece.new_switch & piece.pos.eq(position)]
                full = g[~g.end_mark]
                ret = full.asset_return
                rows.append(dict(window=w, group=k, pos=position, started=len(g), completed=len(full),
                                 num1=int(full.sessions.eq(1).sum()), num5=int(full.sessions.le(5).sum()),
                                 loss=int((ret < -EPS).sum()), gain=int((ret > EPS).sum()),
                                 median=ret.median(), days=full.sessions.median(),
                                 min=ret.min(), max=ret.max()))
    return pd.DataFrame(rows)


def next_week(z):
    """Forward price returns after a signal close, even if another switch happens during the week.
    This diagnostic includes unfinished trades; only incomplete five-session horizons drop out.
    """
    rows = []
    for w in MAIN:
        part = z.loc[z.date.between(*PERIODS[w])]
        part = part[part.date.le(np.sort(part.date.unique())[-6])]
        for key, x in slices(part):
            for label, sel in (("out", x.out), ("back", x.back),
                               ("stay_cash", x.pos.eq(0) & ~x.back),
                               ("stay_in", x.pos.eq(1) & ~x.out)):
                m = x[sel]
                if not len(m):
                    continue
                rows.append(dict(window=w, group=key, signal=label, n=len(m),
                                 dates=m.date.nunique(), names=m.sym.nunique(),
                                 negative=int((m.next5 < -EPS).sum()), positive=int((m.next5 > EPS).sum()),
                                 median=m.next5.median(), mean=m.next5.mean(), low10=m.fall10.mean(),
                                 opening_gap=m.next_gap.median(), worst_gap=m.next_gap.min()))
    return pd.DataFrame(rows)
