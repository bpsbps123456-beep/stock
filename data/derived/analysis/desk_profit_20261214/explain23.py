"""Realized gains, daily KRW arithmetic and counterfactuals holding the selection plan fixed."""

from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import source23 as src
import numpy as np
from overlay23 import Environment, paths
from sweep23 import MODES, command, curve, TOL
from review23 import CHECK, MAIN
from engine import contrib


def decompose(p, book, lo, hi):
    daily = np.zeros(hi - lo)
    by_name = defaultdict(float)
    for z in book:
        nav = np.cumprod(1 + z.krw[lo:hi])
        daily += np.diff(np.r_[1.0, nav]) / len(book)
        for ticker, val in contrib(p, z, lo, hi).items():
            by_name[ticker] += val / len(book)
    assert abs(sum(by_name.values()) - daily.sum()) < 1e-10
    return daily, by_name


def leave_days(p, book, original):
    lo, hi = p.nov, p.t
    data = np.log1p(np.array([[z.krw[lo:hi] for z in group] for group in (book, original)]))
    total = data.sum(axis=-1)

    def sample(idx):
        reduced = total[:, :, None] - data[:, :, idx].sum(axis=3)
        pair = np.expm1(reduced).mean(axis=1)
        return pair[0] - pair[1]

    for n in (1, 3, 5):
        if n == 3:
            idx = np.array(list(combinations(range(hi - lo), 3)))
        else:
            idx = np.arange(hi - lo - n + 1)[:, None] + np.arange(n)
        z = sample(idx)
        low = int(np.argmin(z))
        yield dict(
            remove=n,
            n=len(z),
            positive=int((z > TOL).sum()),
            least=z[low],
            most=z.max(),
            first=z[0],
            last=z[-1],
            adverse="|".join(p.days[lo + i] for i in idx[low]),
        )


def block(p, e, model, mode, rule, book, base, meta):
    # Partial intervention. Suppress only this issuer's limit sale from Nov 2,
    # without replacing the issuer in the underlying investment list.
    tested = {e.select.issuer[a.j] for z in book for a in z.fills if a.date >= p.nov}
    for issuer in sorted(tested):
        names = [j for j in range(p.n) if e.select.issuer[j] == issuer]
        omit = {(i, j) for j in names for i in range(p.nov, p.t)}
        alt = paths(e, model, "defense", rule, mode, omit=omit)
        ret, dd = curve(alt, p.nov, p.t)
        impact = curve(book, p.nov, p.t)[0].mean() - ret.mean()
        yield dict(
            **meta,
            symbol="|".join(p.tickers[j] for j in names),
            ret=ret.mean(),
            dd=dd.mean(),
            remaining=ret.mean() - base,
            effect=impact,
        )


def fills(p, e, model, mode, book, meta):
    for clock, z in zip(src.CLOCKS, book, strict=True):
        plan = e.orders(model, "defense", clock if mode == "quote" else None)[0]
        for a in z.fills:
            i, j = a.date, a.j
            if i < p.nov:
                continue
            scale = p.scale[i, j]
            nxt = next((s for s in plan if s > i), None)
            if nxt is None:
                ref, through = p.cl[-1, j], p.days[-1] + " close"
            elif j in p.terminal.get(nxt, {}):
                ref, through = p.terminal[nxt][j], p.days[nxt] + " settled"
            else:
                ref = p.quotes[clock][nxt][j][0] if mode == "quote" else p.op[nxt, j]
                through = p.days[nxt]
            assert np.isfinite(ref) and ref > 0
            yield dict(
                **meta,
                clock=clock,
                day=p.days[i],
                symbol=p.tickers[j],
                entered=p.days[a.entered],
                days=i - a.entered + 1,
                role=a.role,
                stage=a.stage,
                minute=a.minute,
                basis=a.basis / scale,
                sale=a.price / scale,
                gain=a.price / a.basis - 1,
                sale_weight=a.price * a.size / a.previous,
                realized=(a.price - a.basis) * a.size / a.previous,
                close_return=p.cl[i, j] / a.price - 1,
                until=through,
                next_price=ref / scale,
                next_return=ref / a.price - 1,
                next_in_list=bool(nxt is not None and j in plan[nxt]),
            )


def build(root):
    e = Environment()
    p = e.p
    led, dates, tickers, omit, suppressed = [], [], [], [], []
    for mode in MODES:
        grid = src.read("grid_" + mode)
        match = grid[(grid.case == "defense") & (grid.period == "Nov+")].set_index(
            ["model", "rule"]
        )
        for model, rules in CHECK.items():
            original = paths(e, model, "defense", "hold", mode, audit=True)
            old, prior = decompose(p, original, p.nov, p.t)
            for rule in rules:
                meta = dict(model=model, mode=mode, rule=rule)
                book = paths(e, model, "defense", rule, mode, audit=True)
                row = match.loc[(model, rule)]
                now, names = decompose(p, book, p.nov, p.t)
                assert abs(now.sum() - row.ret) < 1e-10
                rows = list(fills(p, e, model, mode, book, meta))
                assert abs(len(rows) / 3 - row.exits) < 1e-10
                assert abs(sum(r["realized"] for r in rows) / 3 - row.pnl) < 1e-9
                led.extend(rows)
                delta = now - old
                for i, change in enumerate(delta, p.nov):
                    dates.append(
                        dict(
                            **meta,
                            day=p.days[i],
                            delta=change,
                            cumulative=delta[: i - p.nov + 1].sum(),
                            base=old[i - p.nov],
                            trial=now[i - p.nov],
                            exits=np.mean([z.exits[i] for z in book]),
                            trades=np.mean([z.trades[i] for z in book]),
                            max_trades=max(z.trades[i] for z in book),
                            exposure=np.mean([z.exposure[i] for z in book]),
                        )
                    )
                for label in sorted(names.keys() | prior.keys()):
                    tickers.append(
                        dict(
                            **meta,
                            symbol=label,
                            trial=names[label],
                            base=prior[label],
                            delta=names[label] - prior[label],
                        )
                    )
                omit.extend(dict(**meta, **x) for x in leave_days(p, book, original))
                if rule in {MAIN[model], "V1", "V2", "L8", "R8", "L3h"}:
                    suppressed.extend(block(p, e, model, mode, rule, book, old.sum(), meta))
            print("attribution", model, mode, len(led), len(suppressed), flush=True)
    src.save(root, "fills", led)
    src.save(root, "dates", dates)
    src.save(root, "symbols", tickers)
    src.save(root, "omit", omit)
    src.save(root, "suppress", suppressed)


if __name__ == "__main__":
    command(__doc__, build)
