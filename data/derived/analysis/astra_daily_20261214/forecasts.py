"""Forecasts are committed separately from their outcomes. Run prior to grading."""

from dataclasses import dataclass
import json
import sys
import numpy as np
import pandas as pd
from market import MIN, DAY, MONDAY, END, HERE, LOCK, prior, tradable, save, seal
from blind import snapshots, SNAP, CALLS
from gbrc import manifest

STATS = HERE / "stat_manifest.json"
INPUTS = HERE / "forecast_inputs_manifest.json"
CHAT = HERE / "chat_manifest.json"
MODELS = ("chat", "gemma", "logit", "freq", "score", "hour", "always")


def parameters(packet):
    d = json.loads(packet) if isinstance(packet, str) else packet
    c = d["recent5_return_body_location_upperwick_relvolume"][-1]
    return np.array(
        [
            d["scores"][0] - d["scores"][1],
            d["htf"],
            d["rsi"],
            d["adx"],
            d["vol_percentile"],
            d["last_hour_pct"],
            d["last_four_hours_pct"],
            d["previous_close"],
            c[2],
            c[3],
        ],
        float,
    )


def fit_predict(x, y, next_x):
    """Standardize inside window and optimize penalized logistic log-likelihood, no intercept penalty."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    assert len(y) >= 20 and len(y) == len(x)
    if len(np.unique(y)) == 1:
        return float(y.mean())
    sd = x.std(axis=0)
    scale = np.where(sd > 1e-9, sd, 1.0)
    mu = x.mean(axis=0)
    design = np.column_stack([np.ones(len(x)), (x - mu) / scale])
    penalty = np.diag([0.0] + [10.0] * len(scale))
    beta = np.zeros(len(scale) + 1)

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

    for _ in range(50):
        p = sigmoid(design @ beta)
        direction = design.T @ (y - p) - penalty @ beta
        step = np.linalg.solve((design.T * (p * (1 - p))) @ design + penalty, direction)
        beta += step
        if abs(step).max() < 1e-10:
            break
    assert abs(step).max() < 1e-7
    return float(sigmoid(np.r_[1, (next_x - mu) / scale] @ beta))


def prices(m, t):
    i = m.first_open(t + 5 * MIN)
    when = t + 570 * MIN
    j = m.first_open(when, wait=1)
    if min(i, j) < 0:
        return None
    assert m.t[i] < when == m.t[j] and tradable(m.t[i]) and tradable(m.t[j])
    return i, j


def predictions(m, snap):
    done = []
    out = []
    for x in snap[(snap.kind == "daily") & snap.ready].sort_values("cutoff").itertuples():
        t = x.cutoff
        vec = parameters(x.packet)
        past = [s for s in done if s[0] < t][-60:]
        p = freq = 0.5
        latest = 0
        if len(past) >= 20:
            y = [v[2] for v in past]
            p = fit_predict([v[1] for v in past], y, vec)
            latest = past[-1][0]
            freq = np.mean(y)
        out.append(
            dict(
                id=x.id,
                cutoff=t,
                logit=p * 100,
                freq=freq * 100,
                hour=50 + 10 * np.sign(vec[5]),
                score=50 + 10 * np.sign(vec[0]),
                always=100,
                training=len(past),
                last_label=latest,
            )
        )
        if t >= MONDAY:
            continue
        ix = prices(m, t)
        if ix is not None:
            i, j = ix
            done.append((m.t[j] + MIN, vec, float(m.o[j] > m.o[i])))
    df = pd.DataFrame(out)
    assert len(df) == 114 and (df.last_label < df.cutoff).all()
    return df


def statistical():
    snap = snapshots()
    manifest.verify(CHAT)
    if not STATS.exists():
        save(predictions(prior.tape("SOXS"), snap), "stat_daily.csv")
    seal(
        STATS,
        [LOCK, SNAP, HERE / "CHECKS.md", HERE / "stat_daily.csv"],
        "At most 60 complete past midnight-to-open labels and anonymous features. No outcome fields in forecasts.",
    )
    return snap


def locked():
    df = statistical()
    manifest.verify(CALLS)
    files = [
        HERE / n
        for n in (
            "chat_daily.csv",
            "gemma_daily.csv",
            "gemma_signal.csv",
            "stat_daily.csv",
            "packets.csv",
            "prompt.json",
            "masked.csv",
            "picks.json",
            "CHECKS.md",
        )
    ]
    seal(
        INPUTS,
        [LOCK, SNAP, STATS, CALLS, CHAT, *files],
        "All forecasts and assignment rules frozen before evaluation.",
    )

    def load(name):
        return pd.read_csv(
            HERE / f"{name}.csv", dtype={"id": str}, float_precision="round_trip"
        ).set_index("id")

    daily = df[(df.kind == "daily") & df.ready].set_index("id").sort_values("cutoff")
    signals = df[(df.kind == "signal") & df.ready].set_index("id").sort_values("cutoff")
    stats = load("stat_daily")
    np.testing.assert_array_equal(daily.cutoff, stats.loc[daily.index, "cutoff"])
    daily = daily.join(stats.drop(columns=["cutoff"]), validate="one_to_one")
    for key, subset, name in (
        ("chat", daily, "chat_daily"),
        ("gemma", daily, "gemma_daily"),
        ("gemma", signals, "gemma_signal"),
    ):
        d = load(name).loc[:, ["up", "factor"]]
        assert d.index.is_unique and set(d.index) == set(subset.index)
        subset[key] = d.up
        subset[key + "_factor"] = d.factor
    assert daily[list(MODELS)].notna().all().all() and daily.cutoff.max() == MONDAY
    assert signals.gemma.notna().all()
    return daily.reset_index(), signals.reset_index()


def classify(p):
    return 1 if p >= 55 else -1 if p <= 45 else 0


@dataclass
class Decisions:
    starts: np.ndarray
    values: np.ndarray
    event: bool = False

    @classmethod
    def from_table(cls, df, key, event=False):
        return cls(df.cutoff.to_numpy() + (0 if event else 5 * MIN), df[key].to_numpy(), event)

    def at(self, t):
        i = self.starts.searchsorted(t, "right") - 1
        if i < 0 or t - self.starts[i] >= (1 if self.event else DAY):
            return None
        return self.values[i]

    def exits(self, m):
        if self.event:
            return None
        return np.asarray(
            [
                i
                for t, p in zip(self.starts, self.values)
                if p <= 45 and t < END and (i := m.first_open(t)) >= 0 and tradable(m.t[i])
            ],
            int,
        )

    def options(self, spec, mode, m):
        def manage(t):
            p = self.at(t)
            if p is None:
                return spec.sl, spec.tp
            s = classify(p)
            if mode in ("gate", "review") and s != 1:
                return None
            if mode == "veto" and s < 0:
                return None
            if mode == "stop" and s != 0:
                return (3.0 if s > 0 else 0.75), spec.tp
            if mode == "widen" and s > 0:
                return 3.0, spec.tp
            return spec.sl, spec.tp

        return dict(manage=manage, force=self.exits(m) if mode in ("review", "exit") else None)


if __name__ == "__main__":
    if "lock" in sys.argv:
        locked()
    else:
        statistical()
