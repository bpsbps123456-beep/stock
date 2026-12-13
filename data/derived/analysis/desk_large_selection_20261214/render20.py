"""Self-contained Korean return matrix, three independent quote paths and matching benchmarks."""

from __future__ import annotations

from base64 import b64encode
import json

import numpy as np
import pandas as pd

import history as h
import largecap as c
import grid20 as g

COMPARE = {
    "time5": "TIME 상대강도 5개",
    "monthly": "기존 월초 방어",
    "pair6": "기존 거래량 결합 6개",
    "SPY": "SPY",
    "RSP": "RSP",
    "QQQ": "QQQ",
    "USMV": "USMV",
    "SPLV": "SPLV",
    "cash": "달러 현금",
}

FIELDS = ("ret", "dd", "usd", "turn", "trades", "fee10", "fee25", "low", "active")
SCALES = [10**6, 10**6, 10**6, 10**3, 10**3, 10**6, 10**6, 10**6, 10**3]
MODES = ("open", "quote", "lag")
LABELS = {
    "new11": "11월 신규",
    "Q4": "4분기 연속",
    "new12": "12월 신규",
    "Nov+": "11월 이후 연속",
    "first11": "11월 신규 · 11월만",
    "from11": "11월 신규 · 12월만",
    "Dec": "12월 연속",
    "Q3": "3분기 연속",
    "H2": "하반기 연속",
}
GROUPS = ("carry", "fresh11", "fresh12")


def number(x, dtype):
    check = np.asarray(x, dtype=dtype)
    assert np.array_equal(check, x)
    return b64encode(check.tobytes(order="C")).decode("ascii")


def assemble(p):
    specs = h.read("specs")
    names = specs.name.to_list()
    ids = names + list(COMPARE)
    focus = h.read("focus")
    controls = focus[focus.name.isin(COMPARE) & focus.group.isin(GROUPS)]
    curves = h.read("curves")
    slots = list(g.sw.scenarios(p).items())
    dates = {GROUPS[j]: list(p.days[start or p.july :]) for j, (start, _) in enumerate(slots)}
    frames = {}
    for j, (start, spans) in enumerate(slots):
        for key, (lo, hi) in spans.items():
            frames[key] = dict(
                label=LABELS[key],
                group=GROUPS[j],
                start=lo - (start or p.july),
                stop=hi - (start or p.july),
            )
    assert set(frames) == set(LABELS)
    metadata = {
        "N": len(ids),
        "specs": names,
        "bench": COMPARE,
        "signals": c.ALL,
        "sizes": c.SIZES,
        "modes": MODES,
        "date": dates,
        "periods": {k: frames[k] for k in LABELS},
        "fields": FIELDS,
        "scale": SCALES,
        "digest": p.generation20,
        "baseline": c.A.name,
        "main": c.MAIN.name,
        "price": c.PRICE_MAIN.name,
        "picks": {str(k): {name: v["name"] for name, v in g.info(k).items()} for k in (20, 21)},
        "values": {},
        "paths": {},
    }
    worst = 0.0
    for mode in MODES:
        records = h.read("grid_" + mode)
        q = controls[controls.method == mode]
        records = pd.concat([records, q], ignore_index=True)
        records = records.set_index(["period", "name"]).sort_index()
        if mode != "open":
            logs = h.read("wealth_" + mode)
            assert list(logs.columns[3:]) == names
        metadata["values"][mode] = {}
        metadata["paths"][mode] = {}
        for j, (start, spans) in enumerate(slots):
            src = GROUPS[j]
            date = p.days[start or p.july :]
            if mode == "open":
                raw = h.read("daily" if j == 0 else src).set_index("day")
                assert list(raw.index) == list(date) and list(raw.columns) == names
                values = np.log1p(raw.to_numpy()).cumsum(axis=0)[None, :, :]
                keys = ["open"]
            else:
                keys = ["m5", "m15", "m25"] if mode == "quote" else ["lag"]
                block = logs[logs.start == date[0]]
                assert list(block.day) == list(date) * len(keys)
                assert (
                    list(block.minute)
                    == np.repeat(h.T.CLOCKS if mode == "quote" else [0], len(date)).tolist()
                )
                values = block[names].to_numpy().reshape(len(keys), len(date), len(names)) / 1e6
            parts = curves[curves.group == src]
            controls_paths = np.stack(
                [
                    np.log1p(
                        parts.pivot(index="day", columns="name", values=k)
                        .loc[date, list(COMPARE)]
                        .to_numpy()
                    ).cumsum(axis=0)
                    for k in keys
                ]
            )
            actual = np.concatenate([values, controls_paths], axis=2)
            # Delta encoding keeps the standalone document small and each point
            # independent of earlier rounding error.
            unit = 100000
            while True:
                cum = np.rint(actual * unit)
                delta = np.diff(cum, axis=1, prepend=np.zeros_like(cum[:, :1, :]))
                if np.max(np.abs(delta)) < 32768:
                    break
                unit //= 2
            buf = number(delta.transpose(2, 0, 1), "<i2")
            assert unit >= 12500
            metadata["paths"][mode][src] = [unit, buf]
            for period in spans:
                info = frames[period]
                a, b = info["start"], info["stop"]
                ref = records.loc[period].loc[ids, list(FIELDS)].to_numpy()
                assert np.isfinite(ref).all()
                metadata["values"][mode][period] = number(np.rint(ref * SCALES), "<i4")
                seq = np.concatenate([np.zeros_like(cum[:, :1, :]), cum], axis=1) / unit
                nav = np.exp(seq[:, a : b + 1, :] - seq[:, a : a + 1, :])
                dd = (nav / np.maximum.accumulate(nav, axis=1) - 1).min(axis=1).mean(axis=0)
                err = np.abs(nav[:, -1].mean(axis=0) - 1 - ref[:, 0])
                worst = max(worst, float(err.max()), float(np.max(np.abs(dd - ref[:, 1]))))
                assert worst < 0.0001, (period, mode, worst)
    keycols = ["name", "method", "period", "ret", "dd", "trades"]
    metadata["switch"] = focus[
        (focus.group == "switch") & focus.period.isin(["H2", "Q4", "Nov+", "Dec"])
    ][keycols].values.tolist()
    walk = focus[focus.group.isin(["fresh9", "fresh10"]) & focus.period.isin(["Q4", "Nov+", "Dec"])]
    metadata["walk"] = walk[["group", *keycols]].values.tolist()
    gates = h.read("gate_open")
    metadata["pass"] = gates[(gates.name != c.A.name) & gates.passed].name.tolist()
    print("chart", len(ids) * len(frames) * len(MODES), "max difference", worst, flush=True)
    return metadata


def build():
    data = assemble(h.market(with_quotes=False))
    # Verify the complete lock immediately before publishing quote results.
    data["digest"] = h.lock()
    tpl = (h.HERE / "chart.html.in").read_text(encoding="utf-8")
    assert tpl.count("__PAYLOAD__") == 1
    doc = tpl.replace(
        "__PAYLOAD__", json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    output = h.TARGET / "compare.html"
    encoded = doc.encode("utf-8")
    assert len(encoded) < 10_000_000
    output.write_bytes(encoded)
    print("offline bytes", len(encoded), flush=True)


if __name__ == "__main__":
    build()
