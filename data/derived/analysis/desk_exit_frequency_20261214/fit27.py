"""Rank fixed-rule shadow accounts through the close before each decision."""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass

import source27 as f
import numpy as np
import pandas as pd
from overlay23 import Environment, paths
from sweep23 import stats, choose, TOL


@dataclass
class Panels:
    krw: np.ndarray
    turn: np.ndarray
    exits: np.ndarray


def collect(e, model):
    p = e.p
    z = f.src.read("defense_open")
    out = defaultdict(list)
    for rule in f.RULES:
        book = paths(e, model, "defense", rule, mode="open")
        for k in ("krw", "turn", "exits"):
            out[k].append(np.stack([getattr(piece, k) for piece in book]))
        np.testing.assert_allclose(
            out["krw"][-1][:, p.july :].ravel(), z[model + "__" + rule], atol=2e-12, rtol=1e-11
        )
    return Panels(**{k: np.stack(v) for k, v in out.items()})


def windows(p):
    dates = pd.to_datetime(p.days)
    for i in range(p.first[9], p.t):
        first = dates[i]
        if i == p.first[first.month]:
            first = first.replace(day=1)
        n = int(dates.searchsorted(first - pd.DateOffset(months=2)))
        assert p.july <= n < i and 38 <= i - n <= 46
        yield "cal", n, i
        if i == p.oct:
            yield "quarter", p.july, i
        if i >= p.oct:
            for width in f.BACK:
                assert i - width >= p.july
                yield "d" + str(width), i - width, i


def scores(pan, lo, hi):
    gain = pan.krw[:, :, lo:hi]
    assert gain.shape == (149, 3, hi - lo)
    wealth = np.cumprod(1 + gain, axis=-1)
    draw = (wealth / np.maximum(1, np.maximum.accumulate(wealth, axis=-1)) - 1).min(axis=-1)
    returns = wealth[:, :, -1] - 1
    q = returns + draw
    return pd.DataFrame(
        dict(
            rule=tuple(f.RULES),
            score=(q.mean(axis=1) + q.min(axis=1)) / 2,
            ret=returns.mean(axis=1),
            dd=draw.mean(axis=1),
            turn=pan.turn[:, :, lo:hi].sum(axis=-1).mean(axis=1),
            exits=pan.exits[:, :, lo:hi].sum(axis=-1).mean(axis=1),
        )
    )


def select(p, model, look, lo, i, t):
    for m, g in f.GROUPS:
        if m != model:
            continue
        z = t.loc[t.rule.isin(f.POOLS[g])]
        best = choose(z, "score")
        row = z.loc[z.rule.eq(best)].iloc[0]
        second = z.loc[z.rule.ne(best), "score"].max()
        close = z.score >= z.score.max() - TOL
        yield dict(
            model=m,
            pool=g,
            look=look,
            date=p.days[i],
            start=p.days[lo],
            last=p.days[i - 1],
            days=i - lo,
            off=int(p.off[lo:i].sum()),
            top=best,
            score=row.score,
            runner=second,
            gap=max(0.0, row.score - second),
            tied=int(close.sum()),
            ret=row.ret,
            dd=row.dd,
            turn=row.turn,
            exits=row.exits,
        )


def build(root):
    """Train strictly on available dates. Check every legacy monthly score against the prior sweep."""
    e = Environment()
    p = e.p
    assert p.days[p.july] == "2026-07-01" and p.days[-1] == "2026-12-11"
    assert len(p.days) == p.t and (p.days[p.july :] == f.src.read("calendar").day).all()
    old = f.src.read("training")
    history = f.src.load("choices")
    obs = []
    own = []
    previous = direct = 0
    for model in f.MODELS:
        pan = collect(e, model)
        print("Reproduced", model, flush=True)
        for look, lo, i in windows(p):
            t = scores(pan, lo, i)
            results = list(select(p, model, look, lo, i, t))
            obs.extend(results)
            if look in ("cal", "quarter"):
                basic = t[t.rule.isin(f.FIXED)]
                own.extend(
                    dict(model=model, look=look, date=p.days[i], **a)
                    for a in basic.to_dict("records")
                )
            if look == "quarter" or (look == "cal" and i in p.first.values()):
                tag = "Q3" if look == "quarter" else "fit" + str(int(p.days[i][5:7]))
                ref = old.loc[old.model.eq(model) & old.fit.eq(tag)]
                assert ref["last"].eq(p.days[i - 1]).all() and ref["first"].eq(p.days[lo]).all()
                fields = ["ret", "dd", "turn", "exits", "score"]
                np.testing.assert_allclose(
                    t[fields], ref.set_index("rule").loc[t.rule, fields], rtol=1e-11, atol=1e-11
                )
                assert history[model][tag] == next(a["top"] for a in results if a["pool"] == "all")
                previous += len(ref)
            if (look, i) in [("cal", p.nov + 7), ("d5", p.nov + 3), ("d63", p.dec + 1)]:
                for r in f.FIXED:
                    direct_book = paths(e, model, "defense", r, mode="open", stop=i)
                    measured = stats(direct_book, lo, i)
                    for k in ("ret", "dd", "turn", "exits", "score"):
                        assert abs(t.loc[t.rule.eq(r), k].iloc[0] - measured[k]) < 1e-10
                        direct += 1
        print("Training", model, len(obs), flush=True)
    z = f.save(root, "fit", obs)
    f.save(root, "shortlist", own)
    assert len(z) == len(list(windows(p))) * 7
    assert not z.duplicated(["model", "pool", "look", "date"]).any() and (z["last"] < z.date).all()
    assert previous == 1490
    f.src.dump(
        root,
        "fit_checks",
        dict(
            input=f.sealed(),
            scores=previous,
            prefix_scalars=direct,
            decisions=len(z),
            first=z.date.min(),
            last=z.date.max(),
            last_used=z["last"].max(),
        ),
    )
    print(
        z[z.look.eq("cal") & z.date.isin([p.days[p.first[i]] for i in range(9, 13)])].pivot(
            index=["model", "pool"], columns="date", values="top"
        )
    )


if __name__ == "__main__":
    f.run(build)
