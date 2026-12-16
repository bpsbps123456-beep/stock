"""Audit numerical exports, frozen-time inputs, and optionally PineTS replay."""

from argparse import ArgumentParser
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd

from study_atr import HERE, MIN, WIDTH, RULES, read, verify, prior, volatility, tradable, widths


def prefix_test(m):
    # Deliberately break inside a 15-minute group. Use SOXS minutes strictly before
    # this minute, and check the provisional ATR using only those prior prints.
    z = prior.bars(m, 15)
    for text in ("2026-10-08 22:31", "2026-11-09 23:31", "2026-11-19 23:45", "2026-12-10 15:21"):
        stamp = pd.Timestamp(text, tz="Asia/Seoul").value
        j = m.t.searchsorted(stamp)
        assert m.t[j] == stamp
        prefix = copy.copy(m)
        for field in ("t", "wall", "o", "h", "l", "c", "v"):
            setattr(prefix, field, getattr(m, field)[:j])
        now = prior.bars(prefix, 15)
        known = now[now.index <= stamp]
        np.testing.assert_array_equal(known.index, z.index[z.index <= stamp])
        assert abs(prior.features(known).atr.iloc[-1] - m.atr[j]) < 1e-10
        assert abs(prior.features(now).atr.iloc[-1] - m.partial[j]) < 1e-10
    print("Four truncated tapes matched confirmed and developing ATR")


def tables():
    s = read(HERE / "results.csv")
    ledger = read(HERE / "ledger.csv")
    assert (ledger.atr_close_kst <= ledger.entry_kst).all()
    assert (ledger.plan_kst < ledger.entry_kst).all()
    assert ledger.loc[ledger.policy == "raise", "lowered"].eq(0).all()
    assert ledger.loc[ledger.policy == "entry", "revisions"].eq(0).all()
    q = s.query("window=='Q4'")
    assert len(q.query("case=='main' and policy not in ['percent','fixed','rolling']")) == 31
    daily = read(HERE / "daily.csv").set_index("date")
    assert daily.shape == (51, 141) and daily.index.is_monotonic_increasing
    for r in q.itertuples():
        df = ledger[
            (ledger.rule == r.rule) & (ledger.case == r.case) & (ledger.strategy == r.policy)
        ]
        assert len(df) == r.n and df.id.is_unique
        assert all(x <= y for x, y in zip(df.exit_kst, df.plan_kst.iloc[1:]))
        np.testing.assert_allclose((df.ret + 1).prod(), 1 + r.cum, atol=1e-10, rtol=0)
        series = daily[f"{r.rule}_{r.case}_{r.policy}"]
        np.testing.assert_allclose((1 + series).prod(), 1 + r.cum, atol=1e-10, rtol=0)
    for f, prefix in (("r1_chart", "r1_chart"), ("r1_timing", "r1_sensitivity"), ("asks", "ask")):
        for r in read(HERE / (f + ".csv")).query("window=='Q4'").itertuples():
            if f == "r1_chart":
                tag, ret = f"{prefix}_{r.policy}", r.ret
            elif f == "r1_timing":
                tag, ret = f"{prefix}_{r.lag}_{r.signals}_{r.policy}", r.cum
            else:
                tag, ret = f"{r.rule}_{prefix}{r.lag}_{r.policy}", r.cum
            np.testing.assert_allclose((1 + daily[tag]).prod(), 1 + ret, rtol=0, atol=1e-10)
    for key in RULES:
        base = q.query("case=='main' and rule==@key").set_index("policy").cum
        assert base["base"] > base.entry
    html = (HERE / "compare.html").read_text(encoding="utf8")
    info = json.JSONDecoder().raw_decode(html.split("const {data,examples,script}=", 1)[1])[0]
    assert info["script"] == (HERE / "soxs_atr_preview.pine").read_text(encoding="utf8")
    assert len(info["examples"]) == 12
    assert sum(x["close"] > 0 for x in info["examples"]) == 3
    assert sum(x["close"] < x["filled"] for x in info["examples"]) == 6
    assert all(len(x["prices"]) == len(x["dynamic"]) == 390 for x in info["examples"])
    for r in s.query("case=='main'").itertuples():
        assert info["data"][f"{r.window}-{r.rule}-{r.policy}"] == [r.n, r.cum, r.mdd]
    print("51 days x 141 series, ledgers, 12 examples and embedded Pine agree")


def pine_test(m):
    first = pd.Timestamp("2026-11-19 20:01", tz="Asia/Seoul").value
    end = first + 1000 * MIN
    ix = np.flatnonzero((m.t >= first - 90 * MIN) & (m.t < end))
    one = [[int(m.t[i] // 1_000_000), m.o[i], m.h[i], m.l[i], m.c[i], int(m.v[i])] for i in ix]
    z = prior.bars(m, 15)
    z = z[(z.index > first - 11 * 1440 * MIN) & (z.index <= end + 15 * MIN)]
    tf = [[(int(r.Index) - 15 * MIN) // 1_000_000, r.o, r.h, r.l, r.c, r.v] for r in z.itertuples()]
    sample = dict(anchor=first // 1_000_000, one=one, fifteen=tf)
    with tempfile.TemporaryDirectory(prefix="atr_pine_") as folder:
        p = Path(folder)
        sample_file, answer = p / "sample.json", p / "answer.json"
        sample_file.write_text(json.dumps(sample), encoding="utf8")
        subprocess.run(
            ["node", str(HERE / "check_pine.cjs"), str(sample_file), str(answer)],
            check=True,
            timeout=90,
            env=os.environ.copy(),
        )
        result = json.loads(answer.read_bytes())
    assert set(result) == {"R1", "쉬었다 간다", "안죽었다", "속지마", "오늘도 간다"}
    for label, rule in zip(("R1", "쉬었다 간다", "안죽었다", "속지마", "오늘도 간다"), RULES):
        rows = np.array(result[label], dtype=float)
        assert np.isnan(rows[:90, 1:]).all()
        t = rows[90:, 0].astype(np.int64) * 1_000_000
        i = m.t.searchsorted(t)
        np.testing.assert_array_equal(m.t[i], np.arange(first, end, MIN))
        p = m.o[i[0]]
        vol = m.atr[i]
        old = widths(rule, "base", p, vol[0], 1, vol, (t - first) // MIN, tradable(t))
        old = p * (1 - old) if rule in WIDTH else np.full(len(t), np.nan)
        rolling = p - 3 * vol[np.maximum.accumulate(np.where(tradable(t), np.arange(len(t)), 0))]
        expected = np.c_[np.full(len(t), p), np.full(len(t), p - 3 * vol[0]), old, rolling]
        np.testing.assert_allclose(rows[90:, 1:], expected, rtol=0, atol=1e-7, equal_nan=True)
    print("5 Pine settings x 1,000 active minutes matched including the overnight freeze")


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--pine", action="store_true")
    opt = cli.parse_args()
    digest = verify()
    checks = json.loads((HERE / "checks.json").read_bytes())
    assert checks["input"] == digest
    assert sum(v for k, v in checks["baseline"].items() if k.endswith("_main")) == 371
    tape = prior.tape("SOXS")
    assert volatility(tape) == checks["bars"]
    prefix_test(tape)
    tables()
    if opt.pine:
        pine_test(tape)
