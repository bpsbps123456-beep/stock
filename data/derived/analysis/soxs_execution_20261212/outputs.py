"""CSV tables, matched valuation dates and overfit diagnostics."""

import numpy as np
import pandas as pd

from sources import ET, MIN, INF, JUL, END, kst, tradable
from gbrc import overfit


def write(dest, name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(dest / (name + ".csv"), index=False, lineterminator="\n", float_format="%.12g")


def desc(q, m, label):
    t = min(q.exit, END)
    at_open = q.why in ("late_stop", "late_target", "kst2355", "notice", "deferred")
    i = max(0, min(m.n - 1, m.t.searchsorted(t, "left") - int(not at_open)))
    if q.exit == INF:
        session = "open"
    elif q.why in ("close", "loc", "loc_prev"):
        session = "auction"
    else:
        mm = m.wall[i]
        session = (
            "reg" if m.rth[i] else "pre" if 240 <= mm < 570 else "night" if mm < 240 or mm >= 1200 else "aft"
        )
    return dict(
        scenario=label,
        id=q.id,
        rule=q.rule,
        plan=q.plan,
        entry=q.entry,
        exit=q.exit,
        start_kst=kst(q.entry),
        end_kst=kst(q.exit),
        entry_px=q.paid,
        exit_px=q.sold,
        reason=q.why,
        exit_session=session,
        exit_in_kst=bool(tradable(t)) if q.exit <= END else None,
        ret=q.ret(m),
        tie=q.tie,
    )


def make_daily(clock, schedule, paths):
    days = schedule.loc["2026-07-01":"2026-12-11"].index
    et = pd.DatetimeIndex(days).tz_localize(ET) + pd.Timedelta(hours=20)
    cuts = np.r_[JUL, et.as_unit("ns").asi8]
    assert cuts[-1] == END
    ix = (cuts - JUL) // MIN
    daily = pd.DataFrame({name: nav[ix[1:]] / nav[ix[:-1]] - 1 for name, nav in paths.items()})
    daily.insert(0, "session", days.strftime("%Y-%m-%d"))
    return daily


def fit_diagnostic(frame):
    a = frame.drop(columns="session")
    scores = (a.mean() / a.std()).fillna(0)
    which = int(np.argmax(scores.to_numpy()))
    return dict(
        criterion="ex_post_daily_sharpe_for_diagnostic_only",
        highest=a.columns[which],
        n_days=len(a),
        summary=overfit.report_line(a.values, which, generation=2),
    )
