"""Build a portable Korean viewer. Neither the viewer nor the Pine code sends orders."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from study_atr import HERE, MIN, read, prior, tradable, verify, volatility


def build(m):
    stats = read(HERE / "results.csv")
    stats = stats[stats.case == "main"]
    outcomes = {}
    for r in stats.itertuples():
        outcomes[f"{r.window}-{r.rule}-{r.policy}"] = [r.n, r.cum, r.mdd]
    # All twelve changed trades for 오늘도 간다. These paths describe what the
    # stock did after a stop, not the proceeds of a second position.
    pairs = read(HERE / "paired.csv").query(
        "rule=='day' and policy=='entry' and window=='Q4' and changed"
    )
    cases = []
    for r in pairs.itertuples():
        begin, finish, hit = [
            pd.Timestamp(t, tz="Asia/Seoul").value
            for t in (r.entry_kst, r.base_exit_kst, r.exit_kst)
        ]
        i, j = m.t.searchsorted([begin, finish])
        assert m.t[i] == begin and m.t[j] == finish and m.o[i] == r.entry
        assert (np.diff(m.t[i : j + 1]) == MIN).all()
        px = np.r_[m.o[i], m.c[i : j - 1], m.auction_px(finish)]
        ix = np.arange(i, j + 1)
        last = np.maximum.accumulate(np.where(tradable(m.t[ix]) & m.ok[ix], ix, i))
        dynamic = r.entry - 3 * m.atr[last]
        assert abs(px[-1] / px[0] - 1 - r.base_ret) < 1e-9
        assert abs(dynamic[0] / px[0] - 1 + r.initial) < 1e-9
        cases.append(
            dict(
                date=r.entry_kst[5:10].replace("-", "/"),
                start=r.entry_kst[-5:],
                entry=r.entry,
                atr=r.atr,
                stop=-r.initial,
                hit=int((hit - begin) // MIN),
                filled=r.ret,
                close=r.base_ret,
                prices=px.round(6).tolist(),
                dynamic=dynamic.round(6).tolist(),
            )
        )
    assert len(cases) == 12
    pine = (HERE / "soxs_atr_preview.pine").read_text(encoding="utf8")
    payload = json.dumps(
        dict(data=outcomes, examples=cases, script=pine),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    template = (Path(__file__).parent / "compare.html.in").read_text(encoding="utf8")
    assert "</script" not in payload and template.count("__DATA__") == 1
    out = template.replace("__DATA__", payload)
    (HERE / "compare.html").write_bytes(out.encode())


if __name__ == "__main__":
    verify()
    tape = prior.tape("SOXS")
    volatility(tape)
    build(tape)
