"""Re-rank existing daily-screen accounts. No new trading rules or orders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE.parent / "desk_profit_20261214"
W = HERE.parent / "desk_exit_frequency_20261214"
sys.path[:0] = [str(P), str(HERE.parents[3])]

MODELS = ("pair5", "sector5")
MODES = ("quote", "open")
CASES = {("defense", p): p for p in ("H2", "Q4", "Nov+", "Nov", "Dec")}
CASES.update({("fresh", "new11"): "cash11", ("enable", "Nov+"): "enable11"})
WINDOWS = {"H2": 7, "Q4": 10, "Nov+": 11, "Nov": 11, "Dec": 12}


def files():
    from gbrc import manifest

    sources = [P / (s + "_" + m + ".csv") for m in MODES for s in ("grid", "defense")]
    sources += [P / "rules.csv", W / "bid_results.csv", W / "targets.csv"]
    path = HERE / "inputs_manifest.json"
    if not path.exists():
        manifest.write(path, sources, provider="GBRC 23·27세대 매일 순위 점검 모의 계좌")
    before = manifest.verify(path)
    assert before["combined_sha256"] == manifest.build(sources)["combined_sha256"]
    return manifest.sha12(before)


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def rank(x):
    return x.round(10).rank(ascending=False, method="min").astype(int)


def series(mode, rules):
    df = read(P / f"defense_{mode}.csv")
    days = df[df.clock == 5].day.to_numpy()
    assert len(days) == len(set(days)) == 115 and sorted(days) == list(days)
    assert np.array_equal(df.day, np.tile(days, 3))
    assert np.array_equal(df.clock, np.repeat([5, 15, 25], 115))
    a = {m: df[[m + "__" + r for r in rules]].to_numpy().reshape(3, 115, -1) for m in MODELS}
    return days, a | {"mean": np.concatenate(list(a.values()))}


def paths(days, returns, rules, lo, hi=13):
    # Normalize each clock/model at the window boundary, leaving the held stocks intact.
    months = pd.DatetimeIndex(days).month.to_numpy()
    mask = (months >= lo) & (months < hi)
    nav = np.cumprod(1 + returns[:, mask], axis=1)
    peak = np.maximum(1, np.maximum.accumulate(nav, axis=1))
    drawdown = (nav / peak - 1).min(axis=1).mean(axis=0)
    mean = nav.mean(axis=0)
    daily = pd.DataFrame(
        mean / np.vstack((np.ones_like(mean[:1]), mean[:-1])) - 1, index=days[mask], columns=rules
    )
    return daily, pd.Series(mean[-1] - 1, index=rules), nav[:, -1] - 1, drawdown


def recheck(mode, rules, bias, walks):
    from bias23 import measure

    grid = read(P / f"grid_{mode}.csv")
    days, a = series(mode, rules)
    out = []
    for (case, period), tag in CASES.items():
        g = grid[(grid.case == case) & (grid.period == period) & grid.model.isin(MODELS)]
        assert len(g) == 298 and not g.duplicated(["rule", "model"]).any()
        z = pd.DataFrame(index=rules)
        for model in MODELS:
            m = g[g.model == model].set_index("rule").loc[rules]
            for col in ("ret", "dd", "exits", "fee10", "fee25", "m5", "m15", "m25"):
                z[model + "_" + col] = m[col]
        for col in ("ret", "fee10", "fee25", "m5", "m15", "m25"):
            z["mean_" + col] = (z["pair5_" + col] + z["sector5_" + col]) / 2
        for model, y in a.items():
            v = z[model + "_ret"]
            z[model + "_rank"] = rank(v)
            if tag in WINDOWS:
                daily, check, by_clock, drawdown = paths(
                    days, y, rules, WINDOWS[tag], 12 if tag == "Nov" else 13
                )
                np.testing.assert_allclose(v, check, atol=2e-11, rtol=0)
                if model in MODELS:
                    np.testing.assert_allclose(z[model + "_dd"], drawdown, atol=2e-11, rtol=0)
                t = z[[model + "_m" + str(k) for k in (5, 15, 25)]].to_numpy().T
                np.testing.assert_allclose(
                    t, by_clock.reshape(-1, 3, len(rules)).mean(axis=0), atol=2e-11, rtol=0
                )
                if tag in ("H2", "Q4", "Nov+"):
                    bias[mode + "_" + tag + "_" + model] = measure(daily, "V1", 29)
        z["mode"], z["period"] = mode, tag
        out.append(z.rename_axis("rule").reset_index())
    for month in (9, 10, 11, 12):
        for model, y in a.items():
            past, r, *_ = paths(days, y, rules, month - 2, month)
            test, q, *_ = paths(days, y, rules, month, month + 1)
            assert past.index[-1] < test.index[0]
            winners = rank(r).eq(1)
            walks.append(
                dict(
                    mode=mode,
                    model=model,
                    known=past.index[-1],
                    first=test.index[0],
                    last=test.index[-1],
                    n=len(test),
                    past_v1_rank=rank(r)["V1"],
                    past_top="|".join(r.index[winners]),
                    next_top_mean=q[winners].mean(),
                    next_v1=q["V1"],
                    next_v1_rank=rank(q)["V1"],
                    next_hold=q["hold"],
                )
            )
    return pd.concat(out, ignore_index=True)


def main():
    sha = files()
    rules = read(P / "rules.csv").rule.tolist()
    assert len(set(rules)) == len(rules) == 149
    bias, walks = {}, []
    result = pd.concat([recheck(m, rules, bias, walks) for m in MODES], ignore_index=True)
    target = read(W / "targets.csv")
    target = target[target.day >= "2026-11-02"]
    assert (target.known < target.day).all() and target.groupby("model").size().eq(145).all()
    np.testing.assert_allclose(target.v1, np.clip(target.vol, 0.01, 0.12), atol=1e-11)
    print(sha, target.groupby("model").v1.median().to_dict())
    b = read(W / "bid_results.csv")
    b = b[(b["mode"] == "quote") & b.code.str.contains(".fixed.fixed.", regex=False)].copy()
    b["rule"] = b.code.str.split(".").str[-1]
    b["model"] = b.code.str.split(".").str[0]
    t = b.pivot(index="rule", columns=["model", "policy"], values="ret")
    assert t.shape == (6, 6) and t.notna().all().all()
    nov = result[(result["mode"] == "quote") & (result.period == "Nov+")].set_index("rule")
    for m in MODELS:
        np.testing.assert_allclose(
            t[m, "reported"], nov.loc[t.index, m + "_ret"], atol=1e-11, rtol=0
        )
    print(t.to_string(), bias["quote_H2_mean"]["line"], bias["quote_Nov+_mean"]["line"], sep="\n")
    for name, df in [("ranks", result), ("windows", pd.DataFrame(walks))]:
        df.to_csv(HERE / (name + ".csv"), index=False, float_format="%.13g", lineterminator="\n")
    (HERE / "bias.json").write_bytes(
        (json.dumps(bias, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    )


if __name__ == "__main__":
    main()
