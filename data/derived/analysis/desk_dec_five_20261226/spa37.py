"""Joint diagnostics on existing paths, without selecting a new rule.

Requires arch==9.0.0 for its bootstrap-sample studentization.
"""

import numpy as np
import pandas as pd
import arch
from arch.bootstrap import SPA
from common37 import (
    HERE,
    Book,
    KEYS,
    BASE,
    FIRST,
    NOV,
    END,
    factors,
    fixed,
    verify_all,
    read,
    save,
    describe,
)
from study37 import mix

SEEDS = (37, 20261201, 20261224, 20261226)
BLOCKS = (2, 5, 10)
REPS = 2500


def joint():
    m = Book()
    daily = pd.DataFrame({k: mix(m, fixed(r)) for k, r in factors().items()})
    x = pd.concat(
        [read("quotes_daily33"), read("quotes_daily35"), daily], axis=1, keys=[33, 35, 37]
    )
    assert x.shape == (124, 855) and x.index[-1] == END and np.isfinite(x).all().all()
    base = x[33, BASE.key]
    for gen, k in ((35, BASE.key), (37, "5_25_0_all")):
        np.testing.assert_allclose(base, x[gen, k], rtol=0, atol=1e-11)
    frame = pd.read_csv(HERE / "daily.csv", index_col=0, float_precision="round_trip")
    assert frame.index.equals(base.index)
    np.testing.assert_allclose(base, frame.live, rtol=0, atol=1e-11)
    return x, frame.loc[FIRST:]


def unique_diffs(d):
    assert np.isfinite(d).all().all()
    d = d.loc[:, d.abs().max() > 1e-11]
    d = d.loc[:, ~d.T.round(9).duplicated().to_numpy()]
    assert (d.std() > 1e-11).all()
    return np.ascontiguousarray(d, dtype=float)


def test(d, b, seed, reps=REPS):
    s = SPA(
        np.zeros(len(d)),
        -d,
        block_size=b,
        reps=reps,
        bootstrap="stationary",
        studentize=True,
        nested=False,
        seed=seed,
    )
    s.compute()
    p = s.pvalues
    assert 0 <= p.lower <= p.consistent <= p.upper <= 1
    return p.to_numpy()


def families(x, frame):
    for name, start in (("H2", "2026-07-01"), ("NovPlus", NOV), ("Dec", FIRST)):
        z = x.loc[start:]
        yield "fixed", name, np.log1p(z).sub(np.log1p(z[33, BASE.key]), axis=0)
    for match in (False, True):
        yield (
            "matched" if match else "continuous",
            "Dec",
            pd.DataFrame(
                {
                    k: np.log1p(frame["raw" + k])
                    - np.log1p(frame["match" + k if match else "live"])
                    for k in "ABCDEF"
                }
            ),
        )


def combined_bias(x):
    lines = []
    for name, start in (("H2", "2026-07-01"), ("NovPlus", NOV), ("Dec", FIRST)):
        p = x.loc[start:]
        for basis in ("absolute", "excess"):
            z = p
            if basis == "excess":
                z = (1 + p).div(1 + p[33, BASE.key], axis=0) - 1
                z = z.loc[:, z.abs().max() > 1e-11]
            # As in study37, count the entire family, including duplicate hypotheses.
            for rule in ("A", "B", "C", "D"):
                gen = 33 if rule in ("A", "B") else 35
                report = describe(z.to_numpy(), z.columns.get_loc((gen, KEYS[rule])), 37)
                lines.append((name, basis, rule, len(z), z.shape[1], report))
    save(
        pd.DataFrame(lines, columns="period basis rule days trials report".split()),
        "joint_bias",
        False,
    )


def main():
    assert arch.__version__ == "9.0.0", "Use arch==9.0.0 to reproduce the same studentization."
    print(verify_all())
    x, frame = joint()
    combined_bias(x)
    results = []
    for family, period, df in families(x, frame):
        d = unique_diffs(df)
        for b in BLOCKS:
            values = np.array([test(d, b, seed) for seed in SEEDS])
            results.append(
                (
                    family,
                    period,
                    len(d),
                    df.shape[1],
                    d.shape[1],
                    b,
                    len(SEEDS) * REPS,
                    *values.mean(axis=0),
                    values[:, 1].min(),
                    values[:, 1].max(),
                )
            )
            print(family, period, d.shape, b, values.mean(axis=0))
    save(
        pd.DataFrame(
            results,
            columns="family period days raw distinct block reps lower consistent upper seed_min seed_max".split(),
        ),
        "spa",
        False,
    )


if __name__ == "__main__":
    main()
