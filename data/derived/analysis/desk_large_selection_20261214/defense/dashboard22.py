"""Render a portable risk and return comparison for desk substitutions."""

from pathlib import Path
import json
import argparse
import tempfile
import regime22 as reg
from regime22 import np, c, read, HERE, ROOT, MODES, PERIODS, NAMES, CONTROLS, ANCHOR, BASE

FIELDS = [
    "ret",
    "dd",
    "trades",
    "turn",
    "low",
    "fee10",
    "fee25",
    "usd",
    "active",
    "m5",
    "m15",
    "m25",
]
SCALE = [
    1000000,
    1000000,
    100,
    10000,
    1000000,
    1000000,
    1000000,
    1000000,
    100,
    1000000,
    1000000,
    1000000,
]


def data():
    digest = reg.lock()
    meta = read("screen")
    assert meta.name.tolist() == NAMES
    names = NAMES + CONTROLS
    candles = {}
    errors = []
    for m in MODES:
        candles[m] = {}
        z = read(m)
        cols = FIELDS if m == "quote" else FIELDS[:9]
        for key in PERIODS:
            a = z[z.period == key].set_index("name").loc[names, cols].to_numpy()
            scale = np.array(SCALE[: len(cols)])
            assert a.shape == (1970, len(cols)) and np.isfinite(a).all()
            rounded = np.rint(a * scale).astype(int)
            err = np.abs(rounded / scale - a)
            assert np.all(err <= 0.501 / scale)
            errors.append(np.max(err[:, [0, 1, 4, 5, 6, 7]]))
            candles[m][key] = rounded.tolist()
    span = read("eligibility", ROOT)
    assert span.day.iloc[-1] == "2026-12-11"
    labels = {
        "H2": ("하반기", "2026-07-01", "2026-12-11"),
        "Q3": ("3분기", "2026-07-01", "2026-09-30"),
        "Q4": ("4분기", "2026-10-01", "2026-12-11"),
        "Nov+": ("11월 이후", "2026-11-02", "2026-12-11"),
        "Dec": ("12월", "2026-12-01", "2026-12-11"),
        "Nov": ("11월만", "2026-11-02", "2026-11-30"),
        "Oct": ("10월", "2026-10-01", "2026-10-30"),
    }
    for k, (label, start, end) in labels.items():
        q = span[span.day.between(start, end)]
        labels[k] = [label, start, end, len(q), int(q.off.sum())]
    passed = {m: meta.loc[meta[m], "name"].to_list() for m in [*MODES, "both", "three"]}
    print(
        "risk points",
        len(names) * len(PERIODS) * len(MODES),
        "max return or DD rounding",
        max(errors),
    )
    return dict(
        digest=digest,
        labels=labels,
        signals=c.ALL,
        names=names,
        fields=FIELDS,
        scales=SCALE,
        sizes=c.SIZES,
        anchor=ANCHOR,
        base=BASE,
        grid=candles,
        passed=passed,
    )


def render(root):
    template = (HERE / "board.html.in").read_text(encoding="utf-8")
    assert template.count("__BOARD__") == 1
    doc = template.replace(
        "__BOARD__", json.dumps(data(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    out = root / "compare.html"
    out.write_bytes(doc.encode())
    assert out.stat().st_size < 10_000_000
    print("offline bytes", out.stat().st_size, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    if p.parse_args().write:
        render(HERE)
    else:
        with tempfile.TemporaryDirectory(prefix="gbrc_compare22_") as folder:
            render(Path(folder))
            reg.compare(Path(folder), ["compare.html"])
