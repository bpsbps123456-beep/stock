"""여섯 SOXS 지표와 SOXL판(거울)을 12/24까지 재생한다. 기존 연구 모듈은 고치지 않고 끝 시각과 테이프만 바꿔 쓴다.

거울: SOXS와 SOXL 테이프를 맞바꾸고 SOXX를 1/가격으로 뒤집는다. 규칙의 숫자는 그대로다.
사용: py -B engine.py   (results/trades.csv, results/check.json)
"""
import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
A, ROOT = OUT.parent, OUT.parents[3]
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "numba_soxs_flow"))
sys.path[:0] = [str(A / p) for p in ("soxs_step_20261216", "soxs_slot_20261216", "soxs_atr_20261216",
                                      "astra_vol_20261216")] + [str(ROOT)]
import exchange_calendars as xc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lock  # noqa: E402
import model as astra  # noqa: E402

ET = astra.ET
OLD_LAST = astra.LAST                                   # 12/15 20:00 ET
NEW = pd.Timestamp("2026-12-24 17:00", tz=ET).value     # 반일장 시간외 끝
OLD_SOXS = astra.tape()                                 # 12/15까지 검증된 테이프
astra.LAST = NEW                                        # sealed를 불러오기 전에 바꿔야 한다
import sealed  # noqa: E402

base, MIN = sealed.base, sealed.MIN
OLD = {"SOXS": OLD_SOXS, "SOXL": sealed.full("SOXL"), "SOXX": sealed.full("SOXX")}
SCHED = xc.get_calendar("XNYS").schedule.loc["2025-01-02":"2026-12-31", ["open", "close"]]
OPENS, CLOSES = (pd.DatetimeIndex(SCHED[k]).as_unit("ns").asi8 for k in ("open", "close"))
TAIL = pd.read_csv(OUT / "tail.csv", float_precision="round_trip")


def finish(m):
    m.opens, m.closes = OPENS, CLOSES
    i = OPENS.searchsorted(m.t, "right") - 1
    m.rth = (i >= 0) & (m.t < CLOSES[i])
    m.auction = np.isin(m.t, CLOSES)
    m.available = np.flatnonzero(base.tradable(m.t) & m.ok)
    return m


def grow(sym):
    old = OLD[sym]
    d = TAIL[TAIL.symbol == sym]
    both = d[d.t <= old.t[-1]]
    ix = old.t.searchsorted(both.t)
    assert np.array_equal(old.t[ix], both.t), sym
    gap = max(np.abs(getattr(old, k)[ix] / both[k].to_numpy() - 1).max() for k in "ohlc")
    m = astra.mk.extend(old, d[d.t > old.t[-1]])
    return finish(m), float(gap)


TAPES, GAPS = {}, {}
for s in OLD:
    TAPES[s], GAPS[s] = grow(s)


def flip(m):
    x = copy.copy(m)
    x.o, x.h, x.l, x.c = 1 / m.o, 1 / m.l, 1 / m.h, 1 / m.c
    return x


WORLD = {
    "S": {"SOXS": TAPES["SOXS"], "SOXL": TAPES["SOXL"], "SOXX": TAPES["SOXX"]},
    "L": {"SOXS": TAPES["SOXL"], "SOXL": TAPES["SOXS"], "SOXX": flip(TAPES["SOXX"])},
}
sealed.full = lambda sym: WORLD["S"][sym]
import lab  # noqa: E402
import slot_signals as sig  # noqa: E402
import slot_stress as stress  # noqa: E402
import study_step as step  # noqa: E402

assert lab.LAST == sig.LAST == stress.LAST == step.LAST == NEW
RULES = ("r1", "v3", "low", "gap", "day", "astra")
NAME = dict(r1="R1", v3="쉬었다 간다", low="안죽었다", gap="속지마", day="오늘도 간다", astra="아스트라")
JUL = base.JUL
LOAD = sig.load_r1


def mirror_r1(name):
    """R1만 5분봉 원본을 따로 읽는다. 거울에서는 원본을 읽는 두 함수만 바꾼다."""
    z = LOAD(name)
    if name == "market":
        five, daily = z.raw_five, z.daily_premise
        swap = {"SOXS": "SOXL", "SOXL": "SOXS"}
        z.raw_five = lambda symbol, pine, extended: five(swap[symbol], pine, extended)

        def premise(length, extended):
            known, below = daily(length, extended)
            return known, ~below

        z.daily_premise = premise
    return z


def shown(L):
    """적용 중인 Pine의 매매 상태(롱·숏 한 자리)대로, 화면에 LONG이 실제로 뜨는 봉."""
    side, stop, goal, seen = 0, np.nan, np.nan, set()
    for x, k in zip(L.z.itertuples(), L.mult["slot_half"]):
        if side and (x.l <= stop or x.h >= goal if side > 0 else x.h >= stop or x.l <= goal):
            side = 0
        if x.buy and side != 1:
            side, stop, goal = 1, x.close - k * x.atr, x.close + 4.5 * x.atr
            seen.add(x.Index)
        elif x.sell and side != -1:
            side, stop, goal = -1, x.close + 1.5 * x.atr, x.close - 4.5 * x.atr
    return seen


def play(world):
    t = WORLD[world]
    m, x, other = t["SOXS"], t["SOXX"], t["SOXL"]
    lab.volatility(m)
    out = {}
    with patch.object(base, "END", NEW), patch.object(sig, "load_r1", mirror_r1 if world == "L" else LOAD):
        real = WORLD["S"]
        red = sig.red({k: real[k] for k in ("SOXS", "SOXX", "SOXL")}, lambda bt, run: stress.red_plays(m, bt, run))
        chart = {"r1": red["r1", "base"]}
        two = step.replay(m, x, 2.0, end=NEW)
        chart["v3"] = two["chart"]

        def filled(tape, s):
            return stress.minute_trade(tape, s, "base", lab.one)

        rows = sig.session_signals(m, other, filled)
        chart["low"] = rows["low"]
        for r in ("gap", "day"):
            chart[r] = [stress.timed(m, row, "base") for row in rows[r]]
        for r, xs in chart.items():
            out["chart", r] = xs
            if r == "v3":
                out["lag1", r] = base.book(two["lag1"], JUL, NEW)
                continue
            s = lab.orders(m, [(r, q.plan, q.exit) for q in xs], 1)[r]
            out["lag1", r] = base.book([lab.one(m, k, "base", "main") for k in s], JUL, NEW)
        L = astra.Lab(m)
        out["lag1", "astra"] = L.run("slot_half_entry", lo=JUL, hi=NEW)
        L.visible = shown(L)
        out["shown", "astra"] = L.run("slot_half_entry", "visible", lo=JUL, hi=NEW)
    return m, out, L


def frame(world, m, out):
    rows = []
    for (case, r), xs in out.items():
        for q in xs:
            if q.entry < JUL:
                continue
            done = q.exit <= NEW
            rows.append(dict(world=world, rule=r, case=case, plan=q.plan, entry=q.entry, exit=q.exit if done else 0,
                             paid=q.paid, sold=q.sold if done else m.mark(NEW), why=q.why if done else "open",
                             ret=q.ret(m, NEW), entry_kst=base.kst(q.entry), exit_kst=base.kst(q.exit) if done else ""))
    return rows


def check(m, out):
    """12/15 20:00 ET까지 기존 원장과 한 건씩 대조한다."""
    seen = {}
    cut = OLD_LAST
    old = base.read(A / "soxs_slot_20261216/ledger.csv").query("policy=='base'")
    for r in ("r1", "low", "gap", "day"):
        a = pd.concat([old[(old.rule == r) & (old.window == w)] for w in ("Q3", "Q4")])
        b = [q for q in out["lag1", r] if q.entry < cut]
        assert [base.kst(q.entry) for q in b] == a.entry_kst.tolist(), r
        np.testing.assert_allclose([q.paid for q in b], a.paid, atol=1e-8, rtol=0)
        done = a.exit_kst.fillna("").ne("").to_numpy()
        np.testing.assert_allclose([q.sold for q, k in zip(b, done) if k], a.price[done], atol=1e-8, rtol=0)
        assert [base.kst(q.exit) for q, k in zip(b, done) if k] == a.exit_kst[done].tolist()
        seen[r] = [len(b), int((~done).sum())]
    old = base.read(A / "soxs_step_20261216/ledger.csv").query("k==2 and case=='lag1' and window=='H2'")
    b = [q for q in out["lag1", "v3"] if q.entry < cut]
    assert [base.kst(q.entry) for q in b] == old.entry_kst.tolist()
    np.testing.assert_allclose([q.paid for q in b], old.paid, atol=1e-8, rtol=0)
    seen["v3"] = [len(b), int(old.exit_kst.isna().sum())]
    grid = base.read(A / "astra_vol_20261216/grid.csv")
    seen["astra_grid_cols"] = grid.columns.tolist()
    return seen


def main():
    print("입력 해시", lock.check())
    print("겹치는 12/15 가격 최대 차이", GAPS)
    rows, info = [], {"overlap_gap": GAPS}
    for w in WORLD:
        m, out, L = play(w)
        rows += frame(w, m, out)
        if w == "S":
            info["ledger"] = check(m, out)
            print(info["ledger"])
        print(w, {k: len(v) for k, v in out.items()}, flush=True)
    d = pd.DataFrame(rows).sort_values(["world", "case", "rule", "entry"])
    (OUT / "results/trades.csv").write_bytes(d.to_csv(index=False, lineterminator="\n", float_format="%.12g").encode())
    (OUT / "results/check.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=1) + "\n").encode())


if __name__ == "__main__":
    main()
