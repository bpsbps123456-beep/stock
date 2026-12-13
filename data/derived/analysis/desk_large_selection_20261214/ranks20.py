"""Cross-sectional diagnosis of ranking alone. Each new cohort is evaluated independently."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

import history as h
import largecap as c
from engine import run as ledger
from verify import close


def cohorts(s):
    """Equal-weight issuer comparisons. Missing opening print remains in USD."""
    p = s.p
    for i in range(p.july, p.t):
        valid = s.x.valid[i - 1] & p.large
        ranks = {}
        for method, seq in s.orders.items():
            order = np.array(seq[i - 1], dtype=int)
            assert np.array_equal(np.sort(order), np.flatnonzero(valid))
            # If an issuer has two share classes, take its first eligible class in this ordering.
            unique = np.sort(np.unique(p.issuer[order], return_index=True)[1])
            ranks[method] = order[unique]
        for days in (1, 5):
            end = i + days - 1
            if end >= p.t:
                continue
            opened = np.isfinite(p.op[i, : p.n])
            eligible = opened & valid
            usd = np.zeros(p.n)
            # maturity uses opening prices while a listing is active. Only a
            # terminated name is valued there. Live cohorts exit at the close.
            value = p.cl[end, : p.n].copy()
            retired = eligible & ~np.isfinite(value)
            value[retired] = p.maturity[end, : p.n][retired]
            usd[eligible] = value[eligible] / p.op[i, : p.n][eligible] - 1
            krw = (1 + usd) * p.fx[end] / p.fx[i - 1] - 1
            assert np.isfinite(krw[valid]).all()
            for label, idx in ranks.items():
                returns = krw[idx]
                if label in {"rv", "confirm", "balance"}:
                    path = ledger(p, {i: {j: 0.2 for j in idx[:5]}})
                    close(np.prod(1 + path.krw[i : end + 1]) - 1, returns[:5].mean())
                base = returns.mean()
                sector = p.sector[idx]
                avg = np.bincount(sector, weights=returns) / np.bincount(sector)
                excess = returns - avg[sector]
                close(excess.sum(), 0)
                ranked = rankdata(returns)
                rho = np.corrcoef(-np.arange(len(idx)), ranked)[0, 1]
                yield dict(
                    signal=label,
                    horizon=days,
                    day=p.days[i],
                    end=p.days[end],
                    count=len(idx),
                    ic=rho,
                    universe=base,
                    top5=returns[:5].mean(),
                    second5=returns[5:10].mean(),
                    next10=returns[10:20].mean(),
                    third10=returns[20:30].mean(),
                    to50=returns[30:50].mean(),
                    excess5=returns[:5].mean() - base,
                    neutral5=excess[:5].mean(),
                    margin=returns[:5].mean() - returns[5:10].mean(),
                    missed5=int((~opened[idx[:5]]).sum()),
                )


def run():
    p = h.market(with_quotes=False)
    data = h.save("cohorts", list(cohorts(c.Research(p))))
    assert len(data) == (115 + 111) * len(c.ALL) and data.ic.notna().all()
    out = []
    for window in ("Q3", "Q4", "H2", "Nov+", "Nov", "Dec"):
        lo, hi = p.windows[window]
        sample = data[(data.day >= p.days[lo]) & (data.end <= p.days[hi - 1])]
        for (method, days), z in sample.groupby(["signal", "horizon"]):
            assert len(z) == hi - lo - days + 1
            fields = (
                "ic",
                "universe",
                "top5",
                "second5",
                "next10",
                "third10",
                "to50",
                "excess5",
                "neutral5",
                "margin",
            )
            out.append(
                dict(
                    signal=method,
                    horizon=days,
                    period=window,
                    dates=len(z),
                    **z[list(fields)].mean().to_dict(),
                    median=z.excess5.median(),
                    above_market=int((z.excess5 > 0).sum()),
                    above_sector=int((z.neutral5 > 0).sum()),
                    above_second=int((z.margin > 0).sum()),
                    missed5=z.missed5.sum(),
                )
            )
    h.save("rank_quality", out)
    print("cohorts", len(data), "checks", len(out))


if __name__ == "__main__":
    run()
