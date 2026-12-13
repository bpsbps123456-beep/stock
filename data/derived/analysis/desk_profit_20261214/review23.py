"""Screen against the identical underlying account and identify conditional results."""

from __future__ import annotations
import source23 as src
from controls23 import seal, CONTROLS
from rules23 import RULES, LABELS
from sweep23 import command, MODES, TOL, choose
import pandas as pd
import numpy as np

ALL = src.SPECS | CONTROLS
MAIN = {"pair5": "R2", "sector8": "R8", "sector5": "K8"}
CHECK = {
    "pair5": ("R2", "V1", "R3", "R8", "L10", "L3", "L3h", "D2_4h", "T3_1"),
    "sector8": ("R8", "R5", "P2_1", "V2", "L3", "L3h", "D2_4h", "T3_1"),
    "sector5": ("K8", "L8", "L10", "V2", "L6", "R8", "L3", "L3h", "D2_4h", "T3_1"),
}


def grid(mode):
    return pd.concat([src.read(x + "grid_" + mode) for x in ("", "control_")], ignore_index=True)


def daily(case, mode, extra=False):
    return src.read(("control_" if extra else "") + case + "_" + mode)


def mixed(tab):
    days = tab[tab.clock.eq(5)].day
    assert len(days) == len(tab) // 3
    assert (np.tile(days, 3) == tab.day.values).all()
    v = np.cumprod(1 + tab.iloc[:, 2:].to_numpy().reshape((3, len(days), -1)), axis=1).mean(axis=0)
    return pd.DataFrame(
        v / np.vstack([np.ones((1, v.shape[1])), v[:-1]]) - 1, index=days, columns=tab.columns[2:]
    )


def screen(data, model):
    t = pd.DataFrame([r.describe() for r in RULES.values()]).set_index("rule")
    t["model"] = model
    for mode, df in data.items():
        x = df[df.model.eq(model)]
        for tag, case, period in (
            ("q4", "defense", "Q4"),
            ("nov", "defense", "Nov+"),
            ("dec", "defense", "Dec"),
            ("new", "fresh", "new11"),
        ):
            u = x[x.case.eq(case) & x.period.eq(period)].set_index("rule").loc[t.index]
            base = u.loc["hold"]
            k = mode + "_" + tag + "_"
            for field in ("ret", "dd", "exits", "turn"):
                t[k + field] = u[field]
            t[k + "edge"] = u.ret - base.ret
            t[k + "safer"] = u.dd - base.dd
            t[k + "both"] = (u.ret > base.ret + TOL) & (u.dd >= base.dd - TOL)
            if tag == "nov":
                t[k + "floor"] = np.min(
                    u[["m5", "m15", "m25"]].to_numpy(float)
                    - base[["m5", "m15", "m25"]].to_numpy(float),
                    axis=1,
                )
                for field in ("fee10", "fee25"):
                    t[k + field] = u[field] - base[field]
                t[k + "rank"] = u.ret.round(10).rank(ascending=False, method="min").astype(int)
        t[mode] = t[mode + "_q4_both"] & t[mode + "_nov_both"] & (t[mode + "_dec_ret"] >= 0)
    t["both"] = t.open & t["quote"]
    t["ret_both"] = (t.open_nov_edge > TOL) & (t.quote_nov_edge > TOL)
    t["each"] = t.both & (t.open_nov_floor > TOL) & (t.quote_nov_floor > TOL)
    t["plus_new"] = t.both & t.open_new_both & t.quote_new_both
    t["plus_fees"] = t.both & (t.open_nov_fee25 > TOL) & (t.quote_nov_fee25 > TOL)
    assert not t.isna().any().any()
    return t.reset_index()


def summary(t):
    out = []
    for group, z in [("all", t[t.rule.ne("hold")])] + [
        (k, t[t.kind.eq(k)]) for k in LABELS if k != "H"
    ]:
        s = dict(model=z.model.iloc[0], kind=group, n=len(z))
        for mode in MODES:
            a = z.rename(columns={mode + "_nov_" + n: n for n in ("ret", "turn", "exits", "edge")})
            s[mode + "_best"] = choose(a, "ret")
            s[mode + "_median"] = a.edge.median()
            s[mode + "_ahead"] = int((a.edge > TOL).sum())
            s[mode + "_gate"] = int(z[mode].sum())
            s[mode + "_joint_best"] = choose(a[a.both], "ret") if a.both.any() else None
        for k in ("ret_both", "both", "each", "plus_new", "plus_fees"):
            s[k] = int(z[k].sum())
        out.append(s)
    return out


def build(root):
    seal()
    data = {mode: grid(mode) for mode in MODES}
    frames = [screen(data, model) for model in ALL]
    t = src.save(root, "screen", pd.concat(frames, ignore_index=True))
    f = src.save(root, "families", [r for frame in frames for r in summary(frame)])
    print(f[f.kind.eq("all")].to_string(index=False), flush=True)
    common = (
        t[t.model.isin(src.SPECS)]
        .groupby("rule", sort=False, as_index=False)
        .agg(
            same_return=("ret_both", "sum"),
            both=("both", "sum"),
            each=("each", "sum"),
            plus_new=("plus_new", "sum"),
            plus_fees=("plus_fees", "sum"),
            open_avg=("open_nov_edge", "mean"),
            quote_avg=("quote_nov_edge", "mean"),
            open_min=("open_nov_edge", "min"),
            quote_min=("quote_nov_edge", "min"),
        )
    )
    src.save(root, "common", common)
    print(common[common.same_return.eq(3)].to_string(index=False))
    decisions = []
    for mode, table in data.items():
        for generation, prefix in ((23, ""), (24, "control_")):
            f = src.read(prefix + "forward")
            a = f[f["mode"].eq(mode)]
            for (model, method, period), part in a.groupby(
                ["model", "method", "period"], sort=False
            ):
                base = part[part.baseline].iloc[0]
                alt = part[~part.baseline].iloc[0]
                decisions.append(
                    dict(
                        generation=generation,
                        model=model,
                        method=method,
                        mode=mode,
                        period=period,
                        ret=alt.ret,
                        dd=alt.dd,
                        original=base.ret,
                        base_dd=base.dd,
                        edge=alt.ret - base.ret,
                        safer=alt.dd - base.dd,
                        fee10=alt.fee10 - base.fee10,
                        fee25=alt.fee25 - base.fee25,
                    )
                )
    src.save(root, "walk", decisions)


if __name__ == "__main__":
    command(__doc__, build)
