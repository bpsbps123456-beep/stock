"""Create a self-contained, offline comparison with indexed account values only."""
import json

import numpy as np
import pandas as pd

from accounts import path, PERIODS
from sources import HERE

VIEWS = {"h2": "7월부터", "q4": "4분기", "nov": "11월부터", "since_rule": "11/23부터"}


def data_for(z, per, history):
    keep = z.date >= pd.Timestamp(PERIODS["h2"][0])
    dates = z[keep].date.drop_duplicates().sort_values().tolist()
    labels = [f"{t.month}/{t.day}" for t in dates]
    names = {}
    series = per.set_index(["sym", "window"])
    pieces = {}
    for k, rows in history.groupby(["sym", "window", "pos"]):
        pieces[k] = [[f"{r.start.month}/{r.start.day}", f"{r.end.month}/{r.end.day}",
                       int(r.sessions), round(100*r.asset_return, 4), int(r.new_switch), int(r.end_mark)]
                      for r in rows.itertuples()]
    for sym, all_days in z[keep].groupby("sym"):
        all_days = all_days.sort_values("date")
        assert all_days.date.tolist() == dates and sym.isalnum()
        days = [[int(r.pos), int(r.hit_orange) if r.warn else -1, int(r.back)-int(r.out), int(r.pos-r.first_prev)]
                for r in all_days.itertuples()]
        item = {"days": days}
        for key in VIEWS:
            rec = series.loc[(sym,key)]
            m = all_days.loc[all_days.date.between(*PERIODS[key])]
            p, o, c, l = (m[f].to_numpy(float) for f in ("pos","o","c","l"))
            positions = np.stack([p, np.ones_like(p)])
            values = path(positions, o, c, l)[0]
            peak = np.maximum.accumulate(np.c_[np.ones(2), values],axis=1)[:,1:]
            np.testing.assert_allclose(values[:,-1]-1, [rec.base_ret, rec.hold_ret], atol=1e-9)
            np.testing.assert_allclose((values/peak-1).min(axis=1), [rec.base_dd, rec.hold_dd], atol=1e-9)
            def number(x):
                return round(float(100*x), 4) if np.isfinite(x) else None
            metrics = {k:number(rec[k]) for k in ("base_ret","base_dd","hold_ret","hold_dd",
                       "ema20_ret","ema20_dd","delay0935_ret","delay0955_ret","pause_ret","pause_dd")}
            item[key] = {"curves": (values * 100).round(5).tolist(), "m": metrics,
                         "cash": pieces.get((sym,key,0), []), "holds": pieces.get((sym,key,1), []),
                         "held": int(rec.base_days)}
            assert sum(r[2] for r in item[key]["holds"]) == item[key]["held"]
            assert sum(r[2] for r in item[key]["cash"]) + item[key]["held"] == len(p)
        names[sym] = item
    return dict(dates=labels, names=names, views=VIEWS)


def render(z, per, history, digest):
    template = (HERE / "viewer.html.in").read_text(encoding="utf8")
    payload = json.dumps(data_for(z, per, history), ensure_ascii=False, allow_nan=False, separators=(",",":"))
    assert "</" not in payload
    html = template.replace("/* AUDIT_DATA */", payload).replace("INPUT_HASH",digest)
    assert len(html.encode()) < 10_000_000
    (HERE / "compare.html").write_text(html, encoding="utf8", newline="\n")
