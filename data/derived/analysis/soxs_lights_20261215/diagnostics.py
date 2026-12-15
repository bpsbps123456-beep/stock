"""Additional diagnostics only. Neither these scores nor the alternatives select orders."""

import json
import numpy as np
import pandas as pd

from base import HERE, read, save
from gbrc import overfit


def scores(events):
    """Predict a negative remaining return, using only trades closed before the month."""
    rows = []
    ev = events.copy()
    ev["end"] = (
        pd.to_datetime(ev.end_kst).dt.tz_localize("Asia/Seoul").dt.tz_convert("America/New_York")
    )
    ev["side"] = np.where(ev.pre < 0, "down", np.where(ev.pre.notna(), "up", "na"))
    ev["loss"] = ev.remaining < -1e-10
    observed = ev[ev.reason != "mark"]
    for r in ev.loc[ev.window == "Q4"].itertuples():
        assert r.reason != "mark"
        for method in ("fixed", "rolling"):
            cut = pd.Timestamp(
                "2026-10-01" if method == "fixed" else r.date[:7] + "-01", tz="America/New_York"
            )
            start = (cut - pd.DateOffset(months=3 if method == "fixed" else 2)).strftime("%Y-%m-%d")
            sample = observed[
                (observed.rule == r.rule)
                & (observed.kind == r.kind)
                & (observed.date >= start)
                & (observed.end < cut)
            ]
            assert len(sample) and (sample.date < r.date).all()
            evidence = "all"
            for model in ("all", "pre", "light"):
                if model == "pre" and r.side != "na":
                    subset = sample[sample.side == r.side]
                elif model == "light" and r.color != "gray":
                    subset = sample[sample.color == r.color]
                else:
                    subset = sample.iloc[:0]
                if len(subset):
                    sample = subset
                    evidence = model
                n, k = len(sample), int(sample.loss.sum())
                prob = (k + 1) / (n + 2)
                rows.append(
                    dict(
                        rule=r.rule,
                        kind=r.kind,
                        date=r.date,
                        plan_kst=r.plan_kst,
                        method=method,
                        model=model,
                        evidence=evidence,
                        color=r.color,
                        start=start,
                        cut=cut.strftime("%Y-%m-%d"),
                        n=n,
                        losses=k,
                        prob=prob,
                        loss=int(r.loss),
                        squared_error=(prob - int(r.loss)) ** 2,
                    )
                )
    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["rule", "method", "model"])
        .agg(n=("loss", "size"), losses=("loss", "sum"), brier=("squared_error", "mean"))
        .reset_index()
    )
    assert len(df) == 6 * len(ev[ev.window == "Q4"])
    save(df, "probabilities")
    save(summary, "scores")
    print(summary.pivot(index="rule", columns=["method", "model"], values="brier").round(4))


def bias():
    """Include execution variants for a conservative tally of prior reuse."""
    df = read(HERE / "daily.csv")
    q = df.loc[df.window == "Q4"].copy()
    q["key"] = q.rule + "_" + q.test + "_" + q.policy
    panel = q.pivot(index="date", columns="key", values="ret").reindex(columns=q.key.unique())
    assert panel.shape == (51, 110) and np.isfinite(panel).all().all()
    basic = q[(q.test == "main") & ~q.policy.isin(["fixed", "moving"])].key.unique()
    assert len(basic) == 20
    notes = {}
    for name, arr in [("basic", panel[basic]), ("all", panel)]:
        winner = int(np.argmax((1 + arr).prod().to_numpy()))
        line = overfit.report_line(arr, chosen=winner, generation=19)
        notes[name] = dict(
            report=line,
            best_return=arr.columns[winner],
            distinct=int(len(arr.T.round(11).drop_duplicates())),
            pbo_return=overfit.cscv_pbo(arr, metric="return"),
        )
        print(name, notes[name])
    (HERE / "bias.json").write_text(
        json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    scores(read(HERE / "opportunities.csv"))
    bias()
