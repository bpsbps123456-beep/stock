"""Assemble an offline dashboard. Every point is the average wealth of three separate accounts."""

from __future__ import annotations
import json
import source23 as src
import numpy as np
from controls23 import NAMES, seal
from review23 import daily, grid, ALL
from rules23 import RULES
from sweep23 import command, MODES
from proof23 import seal as bidseal
from range23 import seal as rangeseal

VIEWS = {
    "carry": ("11월 이후 · 보유분 유지", "defense", "Nov+", "11-02", "12-11"),
    "enable": ("11월부터 익절만 켜기", "enable", "Nov+", "11-02", "12-11"),
    "fresh": ("11월 2일 현금 출발", "fresh", "new11", "11-02", "12-11"),
    "nov": ("11월 한 달", "defense", "Nov", "11-02", "11-30"),
    "dec": ("12월 · 보유분 유지", "defense", "Dec", "12-01", "12-11"),
    "new12": ("12월 1일 현금 출발", "december", "new12", "12-01", "12-11"),
    "q4": ("4분기", "defense", "Q4", "10-01", "12-11"),
    "q3": ("3분기", "defense", "Q3", "07-01", "09-30"),
    "h2": ("하반기", "defense", "H2", "07-01", "12-11"),
    "all": ("전환 없이 상시 · 하반기", "always", "H2", "07-01", "12-11"),
}
COLUMNS = "ret dd low worst fee10 fee25 usd exposure m5 m15 m25".split()
SCALE = 10000000


def build(root):
    seal()
    bidseal()
    rangeseal()
    pack = dict(
        titles=src.LABELS | NAMES,
        scale=SCALE,
        options={k: v[0] for k, v in VIEWS.items()},
        rules=[x.describe() for x in RULES.values()],
        series={},
        dates={},
        flags={},
        walk={},
        probes={},
    )
    screen = src.read("screen")
    lag = src.read("levels")
    lag = lag[(lag["mode"] == "lag") & lag.period.eq("Nov+") & lag.ratio.eq(1)]
    proof = src.read("bid_replay")
    walk = src.read("walk")
    for m in ALL:
        a = screen[screen.model.eq(m)].set_index("rule").loc[list(RULES)]
        pack["flags"][m] = [int(b) + 2 * int(q) for b, q in zip(a.open, a["quote"], strict=True)]
    for mode in MODES:
        rows = grid(mode).set_index(["model", "case", "period", "rule"])
        series = {}
        cache = {}
        for key, (title, case, period, lo, hi) in VIEWS.items():
            points = {}
            for model in ALL:
                extra = model not in src.SPECS
                if extra and case not in ("defense", "fresh"):
                    continue
                if (case, extra) not in cache:
                    cache[case, extra] = daily(case, mode, extra)
                panel = cache[case, extra]
                part = panel[panel.day.between("2026-" + lo, "2026-" + hi)]
                days = part[part.clock.eq(5)].day.str.slice(5).to_list()
                assert days == pack["dates"].setdefault(key, days)
                mat = (
                    part[[model + "__" + rule for rule in RULES]]
                    .to_numpy()
                    .reshape((3, len(days), -1))
                )
                wealth = np.cumprod(1 + mat, axis=1).mean(axis=0) - 1
                b = rows.loc[[(model, case, period, r) for r in RULES]]
                np.testing.assert_allclose(wealth[-1], b.ret, atol=1e-10, rtol=1e-11)
                a = np.rint(b[COLUMNS].to_numpy() * SCALE).astype(int).tolist()
                c = np.round(b[["trades", "exits", "atloss", "turn"]].to_numpy(), 4).tolist()
                d = np.rint(wealth.T * SCALE).astype(int).tolist()
                points[model] = [i + j + [k] for i, j, k in zip(a, c, d, strict=True)]
            series[key] = points
        pack["series"][mode] = series
        pack["walk"][mode] = {}
        for model in ALL:
            a = walk[(walk["mode"] == mode) & walk.model.eq(model) & walk.period.eq("Nov+")]
            choices = src.load(("" if model in src.SPECS else "control_") + "choices")[model]
            pack["walk"][mode][model] = [
                choices["fit11"],
                choices["fit12"],
                *[round(SCALE * a.loc[a.method.eq(k), "ret"].item()) for k in ("nov", "walk")],
            ]
        for r in proof[proof["mode"].eq(mode) & proof.policy.eq("first")].itertuples():
            pack["probes"].setdefault(r.model + "__" + r.rule, {})[mode] = round(SCALE * r.ret)
    for r in lag.itertuples():
        pack["probes"].setdefault(r.model + "__" + r.rule, {})["lag"] = [
            round(SCALE * r.ret),
            round(SCALE * r.original),
        ]
    raw = json.dumps(pack, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert "</" not in raw and "C:\\Users" not in raw
    html = (src.HERE / "compare.html.in").read_text(encoding="utf8")
    assert html.count("@@CONTENT@@") == 1
    path = root / "compare.html"
    path.write_bytes(html.replace("@@CONTENT@@", raw).encode())
    assert path.stat().st_size < 10000000
    print(path.name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    command(__doc__, build)
