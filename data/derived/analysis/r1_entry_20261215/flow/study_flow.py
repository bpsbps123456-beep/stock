"""SOXL overnight and premarket paths at the 09:25 R1 hold checkpoint."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inputs import p, engine as e, verify, TAPE  # noqa: E402


def observations():
    verify()
    b = e.load()
    x = pd.read_csv(TAPE, float_precision="round_trip")
    rows = []
    for period, start, end in [
        ("Q3", e.START, e.MONTH[10]),
        ("Q4", e.MONTH[10], e.CUT),
        ("case", e.START, e.END),
    ]:
        _, book, _ = e.run(b, start, end, e.BASE)
        for date, g in x.groupby("session"):
            if (date == "2026-12-14") != (period == "case"):
                continue
            z = g[g.wall == 560]
            if z.empty:
                continue
            t = z.t.item() + e.P
            held = book[(book.entry < t) & (book.exit > t)]
            if held.empty:
                continue
            assert len(held) == 1
            trade = held.iloc[0]
            j = b.t.searchsorted(t)
            assert b.t[j] == t
            first = g.iloc[0]
            expected = 1260 if t >= e.NEW else 1200
            night = g[g.wall == 235]
            ret_day = ret_open = np.nan
            if first.wall == expected and len(night) == 1:
                ret_day = night.c.item() / first.c - 1
                ret_open = night.c.item() / first.o - 1
            pre = z.c.item() / g.loc[g.wall == 240, "c"].item() - 1
            # R1 timestamps a bracket at the end of the bar that touched it.
            # A 09:30 timestamp belongs to the last premarket bar.
            at_open = t + e.P < trade.exit <= t + 7 * e.P
            rows.append(
                dict(
                    period=period,
                    session=date,
                    at=e.kst(t),
                    entry=e.kst(trade.entry),
                    exit=e.kst(trade.exit),
                    day=ret_day,
                    open_day=ret_open,
                    pre=pre,
                    before=b.o[j] / trade.entry_px - 1,
                    remaining=trade.sold / b.o[j] - 1,
                    hit=int(trade.reason == "TP"),
                    open_stop=int(at_open and trade.reason == "SL"),
                    open_target=int(at_open and trade.reason == "TP"),
                    reason=trade.reason,
                )
            )
    df = pd.DataFrame(rows)
    prev = pd.read_csv(HERE.parent / "held925.csv")
    base = df[df.period != "case"]
    assert list(prev.session) == list(base.session) and list(prev.reason) == list(base.reason)
    np.testing.assert_allclose(prev.ret405, base.pre, atol=1e-10)
    assert not (df.open_stop & df.open_target).any()
    assert not df.loc[df.period == "Q4", "entry"].duplicated().any()
    assert df.reason.isin(["TP", "SL", "LOC"]).all()
    return df


def save(df, name):
    df.to_csv(HERE / (name + ".csv"), index=False, lineterminator="\n", float_format="%.12g")


def main():
    df = observations()
    lock = HERE / "inputs_manifest.json"
    files = [HERE.parent / name for name in ("inputs_manifest.json", "held925.csv")]
    if not lock.exists():
        p.manifest.write(
            lock,
            files,
            provider="Prior R1 frozen price manifest and held925; verify underlying prices before each replay",
        )
    print(p.manifest.sha12(p.manifest.verify(lock)))
    df["pre_dir"] = np.where(df.pre < 0, "down", "up_or_flat")
    for k in ("day", "open_day"):
        df[k + "_dir"] = np.where(df[k].isna(), "na", np.where(df[k] < 0, "down", "up_or_flat"))
    save(df, "events")
    valid = df[df.period != "case"]
    g = valid.groupby(["period", "day_dir", "pre_dir"])
    stats = g.agg(
        n=("hit", "size"),
        target=("hit", "sum"),
        open_stops=("open_stop", "sum"),
        open_targets=("open_target", "sum"),
        mean_remaining=("remaining", "mean"),
        median_remaining=("remaining", "median"),
        better_held=("remaining", lambda v: (v > 0).sum()),
    ).reset_index()
    print(stats.to_string(index=False))
    print(df.tail(1).to_string(index=False))
    save(stats, "groups")
    # Score only already observed outcomes. Pure held-to-exit labels are never used in the grouping.
    scores = []
    for mode in ("fixed", "rolling"):
        for r in valid.query("period=='Q4'").itertuples():
            cut = "2026-10-01" if mode == "fixed" else r.session[:7] + "-01"
            from_date = (
                "2026-07-01"
                if mode == "fixed"
                else (pd.Timestamp(cut) - pd.DateOffset(months=2)).strftime("%Y-%m-%d")
            )
            train = valid[
                (valid.session >= from_date) & (valid.session < cut) & (valid.exit < cut + " 00:00")
            ]
            assert len(train) and (train.exit < r.at).all()
            for name, cols in [
                ("all", []),
                ("pre", ["pre_dir"]),
                ("both", ["pre_dir", "day_dir"]),
                ("open", ["pre_dir", "open_day_dir"]),
            ]:
                sample = train
                for col in cols:
                    if getattr(r, col) == "na":
                        continue
                    subset = sample[sample[col] == getattr(r, col)]
                    if not subset.empty:
                        sample = subset
                prob = (sample.hit.sum() + 1) / (len(sample) + 2)
                stop_prob = (sample.open_stop.sum() + 1) / (len(sample) + 2)
                scores.append(
                    dict(
                        method=mode,
                        model=name,
                        session=r.session,
                        n=len(sample),
                        prob=prob,
                        hit=r.hit,
                        error=(prob - r.hit) ** 2,
                        open_stop_prob=stop_prob,
                        open_stop=r.open_stop,
                        open_stop_error=(stop_prob - r.open_stop) ** 2,
                    )
                )
    sc = pd.DataFrame(scores)
    assert sc.groupby(["method", "model"]).size().eq(31).all()
    save(sc, "scores")
    print(sc.groupby(["method", "model"])[["error", "open_stop_error"]].mean())
    print(valid.query("period=='Q4'").groupby("pre_dir").remaining.agg(["mean", "median", "size"]))
    print(df.loc[df.day_dir != df.open_day_dir, ["session", "day", "open_day", "pre", "hit"]])


if __name__ == "__main__":
    main()
