"""Post-hoc diagnostic only. Do the same number of one-day breaks help without warning timing?"""
import numpy as np
import pandas as pd

from accounts import curve, EPS, PERIODS


def compare_breaks(z):
    # At the next open a break is actionable only when the line was enabled and the daily state
    # otherwise stays invested. Preserve the prior day's eligibility across window boundaries.
    z = z.sort_values(["sym","date"]).copy()
    z["eligible"] = (z.enabled & ~z.out).groupby(z.sym).shift(fill_value=False)
    z["break_day"] = z.pos.gt(z.pause)
    z["repeat"] = z.groupby("sym").break_day.shift(fill_value=False)
    # The first January row can inherit a December warning. It is outside every diagnostic window.
    z = z[z.date >= pd.Timestamp(PERIODS["h2"][0])]
    assert not (z.break_day & ~z.eligible).any()
    result = []
    for w in ("h2", "q3", "q4", "nov", "since_rule"):
        for name, day in z.loc[z.date.between(*PERIODS[w])].groupby("sym"):
            p, b = day.pos.to_numpy(), day.pause.to_numpy()
            o, c, l = (day[k].to_numpy(float) for k in ("o","c","l"))
            data = dict(window=w, sym=name, n=len(p), days=int(day.break_day.sum()),
                        consecutive=int((day.break_day & day.repeat).sum()))
            slots = np.flatnonzero(day.eligible)
            data["eligible"] = len(slots)
            same = np.stack([p, b])
            for fee in (0., .001, .0025):
                perf = curve(same, o, c, l, fee)
                for met in ("ret","dd"):
                    data[f"delta_{met}_{int(1e4*fee)}"] = perf[met][1] - perf[met][0]
                if not fee:
                    data["extra_switches"] = int(np.diff(perf["switches"])[0])
            if 0 < data["days"] < len(slots):
                # Enumerate all non-zero shifts in the sequence of eligible dates **per symbol**.
                # The number of breaks and every baseline cash day are fixed. Do not select a shift.
                offsets = np.arange(1,len(slots))
                idx = (np.arange(len(slots))[None,:] - offsets[:,None]) % len(slots)
                controls = np.tile(p,(len(offsets),1))
                controls[:,slots] = b[slots][idx]
                assert np.all(controls.sum(axis=1) == b.sum())
                outcomes = curve(controls, o, c, l)
                actual = curve(b, o, c, l)
                for met in ("ret","dd"):
                    v = outcomes[met]
                    data["over_control_" + met] = actual[met] - np.median(v)
                    data["rank_" + met] = np.mean(v < actual[met] - EPS)
            result.append(data)
    return pd.DataFrame(result)
