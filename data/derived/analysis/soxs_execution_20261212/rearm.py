"""원 신호를 다시 받을 때의 지표 내부 상태 차이. 외부 선별과 섞지 않는다."""

from dataclasses import replace
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from sources import JUL, END, HERE, WINDOWS, RESULTS, Tape, scratch, inputs
from replay import features, book, candidates, SCENARIOS
from account import interval, Clock, numbers
from outputs import write, make_daily, fit_diagnostic, desc

CHECKS = (("b50", "all"), ("b50", "down60"), ("r1", "all"), ("r1", "agree"), ("low", "all"))


def recover(temp):
    env = dict(
        os.environ, SOXS_STUDY_TEMP=str(temp), PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(temp / "jit")
    )
    for r in ("b50", "r1", "low"):
        subprocess.run([sys.executable, "-B", str(HERE / "triggers.py"), r], check=True, env=env)


def reopened(temp, baseline):
    events, check = [], []
    for r in ("b50", "r1", "low"):
        frame = pd.read_csv(temp / f"raw_{r}.csv", float_precision="round_trip")
        assert frame.entry.ge(JUL).all() and frame.entry.lt(END).all()
        chosen = []
        free = -1
        for x in frame.itertuples():
            if x.signal >= free:
                chosen.append(x.Index)
                free = x.ready
        frame["visible"] = frame.index.isin(chosen)
        seen = frame.loc[chosen]
        fixed = baseline[baseline.rule == r]
        assert len(seen) == len(fixed), (r, len(seen), len(fixed))
        for name in ("entry", "exit"):
            assert np.array_equal(seen[name].values, fixed[name].values), (r, name)
        for name in ("entry_px", "ret"):
            np.testing.assert_allclose(seen[name], fixed[name], rtol=0, atol=1e-9, equal_nan=True)
        assert (seen.reason.str.lower().values == fixed.reason.str.lower().values).all()
        events.append(frame)
        check.append(dict(rule=r, all=len(frame), visible=len(seen), hidden=len(frame) - len(seen)))
    raw = pd.concat(events).sort_values(["signal", "entry", "rule"], kind="stable").reset_index(drop=True)
    raw["id"] = raw.index
    return raw, check


def evaluate(temp, d, m, x, clock, cal, info, dest):
    raw, records = reopened(temp, d)
    print("원 신호·기본 진입 대조", records)
    write(dest, "recovered", records)
    data = features(raw, m, x, peers=d)
    events, results, daily = [], [], {}
    for label in ("lag1", "lag5", "regular", "manual"):
        stream, _ = candidates(raw, m, **SCENARIOS[label])
        # 진입 가능 여부는 신호가 난 순간부터 적용하며, 장세·중복은 예정 진입 시각에 판정한다.
        stream = [replace(e, plan=int(raw.at[e.id, "signal"])) for e in stream]
        old, _ = candidates(d, m, **SCENARIOS[label])
        for r, key in CHECKS:
            a = book(old, info, r, lambda _: key)[0]
            b = book(stream, data, r, lambda _: key)[0]
            daily[f"new_{r}_{key}_{label}"] = clock.curve(b)[0]
            for e in b:
                events.append(
                    dict(
                        screen=key,
                        old_visible=raw.at[e.id, "visible"],
                        scheduled=raw.at[e.id, "entry"],
                        **desc(e, m, label),
                    )
                )
            for win, (start, end) in WINDOWS.items():
                same, changed = interval(a, start, end), interval(b, start, end)
                before, after = [{e.entry for e in bag} for bag in (same, changed)]
                results.append(
                    dict(
                        scenario=label,
                        rule=r,
                        screen=key,
                        window=win,
                        added=len(after - before),
                        lost=len(before - after),
                        **{"screen_" + k: v for k, v in numbers(same, m, start, end).items()},
                        **{"new_" + k: v for k, v in numbers(changed, m, start, end).items()},
                    )
                )
    write(dest, "rearm_ledger", events)
    write(dest, "rearm", results)
    write(dest, "raw_signals", raw)
    table = make_daily(clock, cal, daily)
    write(dest, "daily_rearm", table)
    for f in ("daily_alerts", "daily_stress", "daily"):
        source = pd.read_csv(dest / (f + ".csv"))
        table = source.merge(table, on="session", validate="one_to_one")
    assert table.shape == (115, 148)
    path = dest / "bias.json"
    diag = json.loads(path.read_text(encoding="utf-8"))
    diag["with_rearm_147"] = fit_diagnostic(table)
    path.write_text(json.dumps(diag, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(diag["with_rearm_147"])


if __name__ == "__main__":
    temp = scratch()
    d, _, cal = inputs(temp)
    m, x = Tape("SOXS", temp, cal), Tape("SOXX", temp, cal)
    recover(temp)
    evaluate(temp, d, m, x, Clock(m), cal, features(d, m, x), RESULTS)
