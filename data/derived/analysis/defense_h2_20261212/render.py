"""Build the one-file, offline comparison. Regenerate after the two ledger scripts."""
import json

import pandas as pd
import numpy as np

from engine import HERE, Panel
from intraday_input import LOCK
from intraday_extra import EXTRA
from gbrc import manifest
from paper import read_history

KEYS = ("rv63", "20s", "keep", "30l", "USMV", "SPY", "RSP", "cash")


def bundle():
    p = Panel()
    frames = {tag: pd.read_csv(HERE/(tag+".csv")).fillna("") for tag in ("daily", "execution")}
    records = read_history()
    info = dict(data={}, quote={}, paper=records[0],
                locks=[p.digest, manifest.sha12(manifest.verify(LOCK)), manifest.sha12(manifest.verify(EXTRA))])
    snapshot = pd.read_csv(HERE/"paper"/records[0]["session"]/"features.csv", index_col="symbol")
    first = snapshot.loc[records[0]["symbols"]].sort_values("rank")
    info["observed"] = [[symbol, int(row["rank"]), row.relative] for symbol, row in first.iterrows()]
    dec = pd.read_csv(HERE/"december.csv").sort_values("usd")
    info["losses"] = dec[["ticker", "usd"]].values.tolist()
    frozen = pd.read_csv(HERE/"stale.csv")
    info["december"] = frozen.query("window=='dec'").set_index("rule").krw.to_dict()
    df = pd.concat([frames["daily"], pd.read_csv(HERE/"active_daily.csv").fillna("")])
    for origin in ("july", "oct", "nov", "dec", "desk", "active"):
        table = df[df.origin == origin]
        x = table[table.model == "rv63"]
        assert all(table[table.model == key].day.tolist() == x.day.tolist() for key in KEYS)
        series = {key: table[table.model == key][["krw", "usd", "turn"]].values.tolist() for key in KEYS}
        assert all(len(v) == len(x) for v in series.values())
        dates = x[["day", "held", "additions", "departures", "defense"]].copy()
        dates["current"] = table[table.model == "20s"].held.to_numpy()
        info["data"][origin] = dict(info=dates.values.tolist(), series=series)
    q = frames["execution"]
    ep = pd.read_csv(HERE/"episodes.csv")
    v = ep[ep.exit.isna()].set_index("model")
    info["quote"]["active0"] = {name: v.loc[name, ["q5", "q15", "q25"]].tolist()
                                for name in ("rv63", "20s")}
    ex = pd.read_csv(HERE/"execution_daily.csv")
    part = ex[(ex.method == "cross") & (ex.day >= v.start.iloc[0])]
    info["quote"]["active1"] = {
        name: [float(np.prod(1+part[(part.case == case) & (part.delay == m)].krw)-1)
               for m in (5, 15, 25)] for name, case in [("rv63", "desk"), ("20s", "old_desk")]}
    for tag in ("h2", "q4", "recent", "dec"):
        for switch in (False, True):
            def quote(case):
                part = q[q["case"].eq(case) & q.method.eq("cross") & q.window.eq(tag)].sort_values("delay")
                assert len(part) == 3
                return part.krw.tolist()
            info["quote"][tag+str(int(switch))] = {
                "rv63": quote("desk" if switch else tag),
                "20s": quote("old_desk" if switch else ("old" if tag == "h2" else "old_"+tag))}
    return info


def build():
    payload = json.dumps(bundle(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = (HERE/"layout.html.in").read_text(encoding="utf-8")
    assert page.count("__PACKET__") == 1
    (HERE/"compare.html").write_text(page.replace("__PACKET__", payload),
                                    newline="\n", encoding="utf-8")


if __name__ == "__main__":
    build()
