"""Generations 20 and 21. Each row of a signal is dated at the prior close."""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
from itertools import product
import numpy as np
import pandas as pd
import history as h
from scores import Liquid, industry, row_rank
from selection import cap_budget

SIGNALS = {
    "rv": "하루 상대거래량",
    "pulse": "3일 상대거래량",
    "pair": "하루·3일 상대거래량",
    "sector": "업종 대비 거래량",
    "regular": "정규장 거래량",
    "prints": "체결 건수",
    "money": "거래대금",
    "early": "첫 한 시간 거래량",
    "middle": "장 중반 거래량",
    "late": "끝 한 시간 거래량",
    "steady": "세 구간 최솟값",
    "confirm": "하루 거래량·건수·막판 거래량",
    "busy": "정규장 거래량·건수·막판 건수",
    "lots": "하루 거래량·건당 거래대금",
    "fresh": "최근 5일 대비 새 거래 급증",
    "triple": "하루·3일 거래량과 체결 건수",
    "lift": "거래 급증·장중 강세",
    "fade": "거래 급증·장중 약세",
    "recover": "초반 약세·막판 회복",
    "calm": "거래 급증·작은 등락",
    "high": "거래 급증·고점 근접",
    "pull": "업종 초과 추세·단기 조정",
    "drift": "장중 추세·밤사이 위험 억제",
    "finish": "체결 건수·업종 대비 막판 강세",
}
PRICE = {
    "down": "나스닥 하락일 상대강도",
    "protect": "시장 하락일 손실 억제",
    "hedge": "반도체 동조성 억제",
    "smooth": "일관된 상승",
    "reverse": "단기 되돌림",
    "residual": "시장 영향 제거 추세",
    "depth": "고점 이탈 억제",
    "strong": "강한 업종 선도주",
    "weak": "약한 업종 선도주",
    "night": "밤사이 상승",
    "closing": "막판 상승 지속",
    "balance": "하락 방어와 추세",
}
NAMES = tuple(SIGNALS)
ALL = SIGNALS | PRICE
SIZES = (*range(4, 13), 14, 16, 20, 25, 30)
RULES = ("D", "A", "B")


@dataclass(frozen=True)
class Spec:
    signal: str
    rule: str
    n: int
    control: str = "main"

    @property
    def generation(self):
        return 21 if self.signal in PRICE else 20

    @property
    def name(self):
        return f"{self.signal}.{self.rule}.{self.n:02d}.{self.control}"

    @property
    def cap(self):
        return 2 if self.control == "two" else (self.n + 3) // 4

    @property
    def limits(self):
        unit = 5 if self.control == "fixed" else self.n
        if self.rule == "B":
            return 7 * unit, 3 * unit, (4 * self.n + 4) // 5
        return 5 * unit, 5 * unit, 0 if self.rule == "D" else (3 * self.n + 4) // 5

    @property
    def adjacent(self):
        j = SIZES.index(self.n)
        assert self.control == "main" and 0 < j < len(SIZES) - 1
        return tuple(replace(self, n=m).name for m in SIZES[j - 1 : j + 2])

    def description(self):
        return dict(
            name=self.name,
            generation=self.generation,
            signal=self.signal,
            rule=self.rule,
            n=self.n,
            control=self.control,
            sector_cap=self.cap,
            trigger=self.limits[0],
            retain=self.limits[1],
            miss=self.limits[2],
        )

    @classmethod
    def parse(cls, name):
        a, b, c, d = name.split(".")
        return cls(a, b, int(c), d)


A = Spec("rv", "A", 5)
B = Spec("rv", "B", 5)
D = Spec("rv", "D", 5)
MAIN = Spec("confirm", "A", 6)
MAIN4 = (A, replace(A, n=6), replace(MAIN, n=5), MAIN)
PRICE_MAIN = Spec("balance", "A", 7)
PRICE4 = (A, replace(A, n=7), replace(PRICE_MAIN, n=5), PRICE_MAIN)


def designs():
    yield from (Spec(*z) for z in product(NAMES, RULES, SIZES))
    yield from (Spec(*z, "fixed") for z in product(NAMES, ("A", "B"), SIZES[:9]) if z[2] != 5)
    yield from (Spec(s, r, 4, "two") for s, r in product(NAMES, RULES))
    yield from (Spec(*z) for z in product(PRICE, RULES, SIZES))


def matrix(p, table=None):
    if table is None:
        table = pd.concat([h.read(key) for key in h.PANELS[:3]], ignore_index=True)
    i = p.days.get_indexer(table.day)
    j = p.tickers.get_indexer(table.symbol)
    assert i.min() == p.july - 26 and i.max() == p.t - 2 and min(j) >= 0
    assert len(table) == np.isfinite(p.cl[p.july - 26 : p.t - 1, : p.n][:, p.large]).sum()
    assert not table.duplicated(["day", "symbol"]).any()
    assert p.large[j].all() and np.isfinite(p.cl[i, j]).all()
    result = {}
    for col in table.columns[2:]:
        values = np.full((p.t, p.n), np.nan)
        values[i, j] = table[col].to_numpy(float)
        result[col] = pd.DataFrame(values)
    return result


def ratio(frame):
    denominator = frame.shift().rolling(20).mean()
    return frame / denominator.where(denominator > 0)


def score_orders(p, raw, liquid):
    """Raw 30-minute paths are used only as lagged daily features."""
    valid = liquid.valid & p.large
    valid[-1] = False
    signals = {}
    missing = {}

    def put(label, values, decimals=11):
        values = np.asarray(values, dtype=float)
        ok = valid & np.isfinite(values)
        missing[label] = int((valid & ~ok).sum())
        score = np.where(ok, np.round(values, decimals), -np.inf)
        entry = {}
        for i in range(p.july - 1, p.t - 1):
            ids = np.flatnonzero(valid[i])
            entry[i] = ids[np.argsort(-score[i, ids], kind="stable")].tolist()
        signals[label] = entry

    def fuse(label, *keys):
        output = {}
        for i in range(p.july - 1, p.t - 1):
            values = np.zeros(p.n)
            for key in keys:
                seq = signals[key][i]
                values[seq] += 1 / (7 + np.arange(1, len(seq) + 1))
            ids = np.flatnonzero(valid[i])
            output[i] = ids[np.argsort(-np.round(values[ids], 12), kind="stable")].tolist()
        signals[label] = output

    def pct(value):
        val = row_rank(np.asarray(value), valid)
        return np.where(np.isfinite(val), val, 0.0)

    def relative(value):
        arr = np.asarray(value)
        return arr - industry(arr, valid, p.sector)

    # A constant applied before an ex-date cancels in the ratios. Spins change
    # price levels only. Use the original daily split factor for share volume.
    split = np.ones((p.t, p.n))
    for e in pd.read_csv(h.B / "actions.csv").itertuples():
        j = p.id[e.ticker]
        if j < p.n and e.event == "split" and e.day in p.days:
            split[: p.days.get_loc(e.day), j] *= e.factor
    bars = raw["slots"]
    full = raw["regular"]
    dvolume = full * split / bars
    ntrades = raw["prints"] / bars
    amount = full * raw["vw"]
    morning = raw["early"].where(raw["early_n"] > 0)
    late = raw["late"].where(raw["late_n"] > 0)
    mid = (full - raw["early"] - raw["late"]).where(raw["bars"] > raw["early_n"] + raw["late_n"])
    regular = ratio(dvolume)
    a0 = ratio(morning * split / 2)
    a1 = ratio(mid * split / (bars - 4))
    a2 = ratio(late * split / 2)
    vol = liquid.volume
    rt = liquid.rv
    put("rv", rt)
    put("pulse", vol.rolling(3).mean() / vol.shift(3).rolling(60).mean())
    fuse("pair", "rv", "pulse")
    put("sector", relative(np.log(np.where(valid, rt, np.nan))))
    put("regular", regular)
    put("prints", ratio(ntrades))
    put("money", ratio(amount / bars))
    put("early", a0)
    put("middle", a1)
    put("late", a2)
    put("steady", np.minimum(np.minimum(a0, a1), a2))
    fuse("confirm", "rv", "prints", "late")
    put("_late_count", ratio(raw["lprints"].where(raw["late_n"] > 0) / 2))
    fuse("busy", "regular", "prints", "_late_count")
    put("_lot", ratio(amount / raw["prints"]))
    fuse("lots", "rv", "_lot")
    put("_new", regular / regular.shift().rolling(5).max())
    fuse("fresh", "rv", "regular", "_new")
    fuse("triple", "rv", "pulse", "prints")

    c = liquid.price
    op = pd.DataFrame(p.op[:, : p.n])
    base = 2 * pct(rt)
    premium = raw["end_px"] / raw["vw"] - 1
    for label, sign in (("lift", 1), ("fade", -1)):
        put(label, base + pct(sign * raw["signed"]) + pct(sign * premium))
    put("recover", base + pct(-raw["first_r"]) + pct(raw["last_r"]))
    put("calm", base + pct(-liquid.ret.abs()) + pct(-raw["variation"]))
    loc = (raw["end_px"] - raw["lo"]) / (raw["hi"] - raw["lo"]).replace(0, np.nan)
    put("high", base + pct(c / c.rolling(20).max()) + pct(loc))
    put("pull", pct(relative(c / c.shift(20) - 1)) + pct(-relative(c / c.shift(3) - 1)))
    gap = (op / c.shift() - 1).clip(upper=0)
    put("drift", pct(np.log(c / op).rolling(20).sum()) + pct(-(gap**2).rolling(20).mean()))
    put("_end", relative(raw["last_r"]))
    fuse("finish", "prints", "_end")
    for label in ("_late_count", "_lot", "_new", "_end"):
        del signals[label]
    assert tuple(signals) == NAMES

    # Price-only controls have their own training pool. Estimate market sensitivity
    # in the 40 sessions strictly preceding the most recent 20, including an intercept.
    r = liquid.ret

    def daily(symbol):
        return pd.Series(p.cl[:, p.id[symbol]]).pct_change(fill_method=None)

    spy, qqq, soxx = [daily(k) for k in ("SPY", "QQQ", "SOXX")]
    down = r.sub(qqq, axis=0).mul(qqq.lt(0), axis=0).rolling(60).sum()
    protect = -(r.clip(upper=0) ** 2).mul(spy.lt(0), axis=0).rolling(60).sum()
    put("down", down)
    put("protect", protect)
    put("hedge", -r.rolling(60).corr(soxx))
    lr = np.log(c / c.shift())
    put("smooth", lr.rolling(20).sum() / lr.abs().rolling(20).sum())
    put("reverse", -(c / c.shift(3) - 1) / liquid.risk)
    cov = r.rolling(40).cov(spy)
    beta = cov.div(spy.rolling(40).var(), axis=0)
    alpha = r.rolling(40).mean() - beta.mul(spy.rolling(40).mean(), axis=0)
    sd = np.sqrt((r.rolling(40).var() - beta * cov).clip(lower=0))
    trend = (
        r.rolling(20).sum()
        - 20 * alpha.shift(20)
        - beta.shift(20).mul(spy.rolling(20).sum(), axis=0)
    )
    residual = trend / sd.shift(20)
    put("residual", residual)
    put("depth", -((c / c.rolling(40).max() - 1) ** 2).rolling(20).sum())
    for label, period, sign in (("strong", 20, 1), ("weak", 5, -1)):
        gain = (c / c.shift(period) - 1).to_numpy()
        sector = industry(gain, valid, p.sector)
        put(label, pct(sign * sector) + industry(gain, valid, p.sector, "rank"))
    put("night", np.log(op / c.shift()).rolling(20).sum())
    put("closing", np.log1p(raw["last_r"]).rolling(20).sum())
    put("balance", pct(down) + pct(protect) + pct(residual))
    assert tuple(signals) == tuple(ALL)
    return signals, missing


class Research:
    def __init__(self, p, raw=None):
        self.p = p
        self.x = Liquid(p)
        self.orders, self.missing = score_orders(p, matrix(p) if raw is None else raw, self.x)
        self.ranks = {
            (tag, i): {j: k for k, j in enumerate(seq, 1)}
            for tag, data in self.orders.items()
            for i, seq in data.items()
        }
        self.issuer = p.issuer.tolist()
        self.sector = p.sector.tolist()

    def plan(self, a, start=None, stop=None, *, switch=False, excluded=frozenset()):
        """Do not read the opening price when deciding membership or target weights."""
        p = self.p
        assert not switch or start is None
        out = p.attack.copy() if switch else {}
        first = p.july if start is None else start
        end = p.t if stop is None else stop
        trigger, remain, miss = a.limits
        positions = ()
        names = self.orders[a.signal]
        limit = a.cap
        bound = min(0.25, 0.5 / limit)
        for i in range(first, end):
            if switch and not p.off[i]:
                positions = ()
                continue
            seq = names[i - 1]
            rank = self.ranks[a.signal, i - 1]
            if excluded:
                seq = [j for j in seq if self.issuer[j] not in excluded]
                rank = {j: r for r, j in enumerate(seq, 1)}
            review = sum(rank.get(j, p.n + 1) > trigger for j in positions) >= miss
            selected = [j for j in positions if j in rank and (not review or rank[j] <= remain)]
            if len(selected) == a.n:
                continue
            used = {self.issuer[j] for j in selected}
            counts = Counter(self.sector[j] for j in selected)
            for j in seq:
                key, sector = self.issuer[j], self.sector[j]
                if key in used or counts[sector] >= limit:
                    continue
                used.add(key)
                counts[sector] += 1
                selected.append(j)
                if len(selected) == a.n:
                    break
            next_names = tuple(sorted(selected))
            assert len(next_names) == a.n
            if next_names != positions:
                if a.rule == "B" or a.n == 4:
                    out[i] = {j: 1 / a.n for j in next_names}
                else:
                    out[i] = cap_budget(next_names, 1 / self.x.risk[i - 1, list(next_names)], bound)
                positions = next_names
        return dict(sorted(out.items()))
