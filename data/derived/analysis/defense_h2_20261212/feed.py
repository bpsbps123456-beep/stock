"""Does the same volume rule survive a second source? No price or FX changes."""
import json
import numpy as np
import pandas as pd

from engine import HERE, Panel, run, stats
from scores import Liquid, make_plan, pick, rank_order, row_rank
from grid import save
from gbrc import manifest
from feed_input import LOCK


def alternate(p, liq):
    print("feed", manifest.sha12(manifest.verify(LOCK)))
    data = pd.read_csv(HERE/"other_volume.csv", index_col=0)
    assert data.index.equals(p.days)
    vol = data.reindex(columns=p.roster.index).to_numpy(copy=True)
    sip = liq.volume.to_numpy()
    compare = ~np.isfinite(vol) & np.isfinite(sip) & p.large
    source = json.loads((HERE/"other_volume_source.json").read_text())
    off = np.zeros_like(compare)
    for t in source["fallback"]:
        off[:, p.id[t]] = True
    # Original sources mark delisted or split data retrieved via the same SIP feed.
    # A sensitivity below removes those issuers entirely.
    vol[compare] = sip[compare]
    vol[~np.isfinite(sip)] = np.nan
    vol = pd.DataFrame(vol)
    rv = (vol/vol.shift(1).rolling(63).mean()).to_numpy()
    ok = liq.valid & p.large
    print("missing fallback issuer-days", int(compare.sum()), "common", int(ok.sum()))
    assert np.isfinite(rv[ok]).all()
    return {"sip": liq.volume_scores(), "other": row_rank(rv, ok),
            "other_only": row_rank(rv, ok & ~off & ~compare),
            "sip_same": row_rank(liq.rv, ok & ~off & ~compare)}


def test_feed():
    p = Panel()
    liq = Liquid(p)
    feed = alternate(p, liq)
    rows = []
    for origin, start, switched in [("h2", p.july, False), ("q4", p.oct, False),
                                    ("recent", p.nov, False), ("dec", p.dec, False),
                                    ("desk", p.july, True)]:
        ledgers = {}
        for name, signal in feed.items():
            plan = make_plan(p, signal, start=start, switched=switched)
            ledger = run(p, plan, detail=True)
            ledgers[name] = ledger
            base = ledgers["sip"]
            for window, lo in [("h2", p.july), ("q4", p.oct), ("recent", p.nov), ("dec", p.dec)]:
                if lo < start:
                    continue
                dates = [i for i in range(lo, p.t) if not switched or p.off[i]]
                same = [len(set(base.holdings[i]) & set(ledger.holdings[i])) for i in dates]
                exact = sum(set(ledger.holdings[i]) == set(base.holdings[i]) for i in dates)
                ret, dd = stats(ledger.krw[lo:])
                rows.append(dict(origin=origin, window=window, feed=name, krw=ret, mdd=dd,
                                 cost10=stats(ledger.net(.001)[lo:])[0], mean_shared=np.mean(same),
                                 exact=exact, n=len(same)))
    for name, s in feed.items():
        selected = pick(p, rank_order(s)[-1], s[-1], 2)
        print(name, p.tickers[list(selected)].tolist())
    f = pd.DataFrame(rows)
    save(f, "feed_check")
    print(f[f.origin == f.window].round(4).to_string(index=False))


if __name__ == "__main__":
    test_feed()
