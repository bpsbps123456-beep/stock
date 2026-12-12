"""한 자리 원장, 같은 시각의 평가금액과 연도 내 두 종류 전방 검증."""

import numpy as np
import pandas as pd

from replay import FILTERS, book
from sources import MIN, JUL, OCT, END, ET, MONTHS, RULES


def interval(trades, start, end):
    return [x for x in trades if start <= x.entry < end]


def numbers(trades, m, start, end):
    """시작 뒤 신규 진입의 성적. 기간 안에 끝나지 않은 거래도 마지막 확정 가격으로 반영한다."""
    nav, peak, mdd, exposure = 1.0, 1.0, 0.0, 0
    rs, done, worst_mae = [], [], 0.0
    last = start
    for x in trades:
        assert start <= last <= x.entry < end and x.entry < x.exit and x.paid > 0
        a, b = m.ends.searchsorted(x.entry, "right"), m.ends.searchsorted(min(x.exit, end), "left")
        r = x.ret(m, end)
        p = np.r_[m.c[a:b] / x.paid, 1 + r]
        worst_mae = min(worst_mae, p.min() - 1)
        p *= nav
        tops = np.maximum(np.maximum.accumulate(p), peak)
        mdd = min(mdd, (p / tops - 1).min())
        peak = tops[-1]
        nav = p[-1]
        exposure += min(x.exit, end) - x.entry
        rs.append(r)
        if x.exit <= end:
            done.append(r)
        last = x.exit
    n, k = len(rs), len(done)
    return dict(
        n=n,
        pending=n - k,
        cum=nav - 1,
        mdd=mdd,
        closed=np.prod(1 + np.asarray(done)) - 1,
        win=np.mean(np.asarray(done) > 0) if k else np.nan,
        mean=np.mean(rs) if n else np.nan,
        med=np.median(rs) if n else np.nan,
        ex_best=nav / (1 + max(rs)) - 1 if n else 0.0,
        worst=min(rs) if n else np.nan,
        mae=worst_mae,
        held=exposure / (end - start),
        cost10=nav * (0.999 / 1.001) ** n - 1,
        cost25=nav * (0.9975 / 1.0025) ** n - 1,
    )


class Clock:
    """보유 자산은 확정된 1분 종가로만 갱신한다. 휴장 중에는 마지막 평가를 유지한다."""

    def __init__(self, m):
        self.m = m
        self.t = np.arange(JUL, END + MIN, MIN, dtype=np.int64)
        self.close = m.mark(self.t)
        self.weeks = pd.date_range("2026-07-06", "2026-12-11", freq="W-MON", tz=ET).as_unit("ns").asi8

    def index(self, t):
        assert JUL <= t <= END and t % MIN == 0
        return (t - JUL) // MIN

    def curve(self, trades):
        v = np.empty(len(self.t))
        active = np.zeros(len(self.t), dtype=np.int8)
        cash, prev = 1.0, 0
        for x in trades:
            a, b = self.index(x.entry), self.index(min(x.exit, END))
            assert prev <= a < b
            v[prev : a + 1] = cash
            v[a + 1 : b] = cash * self.close[a + 1 : b] / x.paid
            active[a:b] = 1
            cash *= 1 + x.ret(self.m)
            prev = b
        v[prev:] = cash
        return v, active

    def portfolio(self, sleeves):
        v, active = np.zeros(len(self.t)), np.zeros(len(self.t), dtype=np.int8)
        for sleeve in sleeves:
            z, k = self.curve(sleeve)
            v += z / len(sleeves)
            active += k
        return v, active

    def stats(self, path, start, end):
        a, b = self.index(start), self.index(end)
        v, active = path
        y = v[a : b + 1] / v[a]
        k = active[a:b]
        dd = y / np.maximum.accumulate(y) - 1
        wells = int(dd.argmin())
        peak = int(y[: wells + 1].argmax())
        return dict(
            cum=y[-1] - 1,
            mdd=dd[wells],
            peak_time=int(self.t[a + peak]),
            low_time=int(self.t[a + wells]),
            concurrent=int(k.max()),
            held=np.mean(k >= 1),
            many=np.mean(k >= 2),
            overlap=np.sum(k >= 2) / max(np.sum(k >= 1), 1),
        )

    def blocks(self, va, vb, start, end):
        times = np.r_[start, self.weeks[(self.weeks > start) & (self.weeks < end)], end]
        ix = (times - JUL) // MIN
        a, b = np.diff(np.log(va[ix])), np.diff(np.log(vb[ix]))
        return a, b, times

    def paired(self, va, vb, start, end):
        # 쌍을 유지한 미국 동부 월요일 경계 묶음. 월초·말의 부분 주도 그대로 둔다.
        a, b, times = self.blocks(va, vb, start, end)
        n = len(a)
        index = np.random.default_rng(20261212).integers(n, size=(2000, n))
        gap = np.exp(a[index].sum(axis=1)) - np.exp(b[index].sum(axis=1))
        lo, hi = np.quantile(gap, [0.025, 0.975])
        j = int(np.argmax(a - b))
        without = np.exp(a.sum() - a[j]) - np.exp(b.sum() - b[j])
        return dict(
            weeks=n,
            pos_weeks=int(np.sum(a > b + 1e-12)),
            neg_weeks=int(np.sum(a < b - 1e-12)),
            delta=np.exp(a.sum()) - np.exp(b.sum()),
            lo=lo,
            hi=hi,
            removed_week=int(times[j]),
            delta_ex_week=without,
        )


def train(pool, info, m, rule, a, b):
    trials = {}
    for name in FILTERS:
        picked, _ = book(pool, info, rule, lambda _: name, start=a, end=b)
        done = [x for x in picked if x.exit < b]
        if name == "all":
            minimum = max(5, (len(done) + 1) // 2)
        trials[name] = (len(done), float(np.prod([1 + x.ret(m, b) for x in done]) - 1))
    eligible = [k for k, (n, score) in trials.items() if n >= minimum]
    best = max(eligible, key=lambda k: round(trials[k][1], 12)) if eligible else "all"
    return best, [
        dict(
            rule=rule,
            start=a,
            end=b,
            screen=name,
            n=n,
            cum=cum,
            minimum=minimum,
            eligible=n >= minimum,
            selected=name == best,
        )
        for name, (n, cum) in trials.items()
    ]


def selections(pool, info, m, window):
    spans = (
        [(JUL, OCT, END)]
        if window == "q4"
        else [(MONTHS[i - 2], MONTHS[i], MONTHS[i + 1]) for i in range(2, 6)]
    )
    plans, logs = {}, []
    for r in RULES:
        seq = []
        for a, b, c in spans:
            which, trials = train(pool, info, m, r, a, b)
            logs.extend(dict(window=window, **row) for row in trials)
            seq.append((b, c, which))
        plans[r] = seq
    return plans, logs


def follow(pool, info, rule, seq):
    def policy(t):
        return next(choice for a, b, choice in seq if a <= t < b)

    return book(pool, info, rule, policy, start=seq[0][0], end=seq[-1][1])[0]


def verify_ledger(full, m, reference, windows):
    n = 0
    for x in reference.itertuples():
        a, b = windows[x.window]
        trades = interval([q for q in full if q.rule == x.rule], a, b)
        current = numbers(trades, m, a, b)
        for key in ("n", "pending", "cum", "mdd", "closed", "ex_best", "cost25", "worst"):
            assert np.isclose(current[key], getattr(x, key), atol=1e-9, rtol=0, equal_nan=True), (
                x,
                key,
                current[key],
            )
            n += 1
    assert n == 5 * 6 * 8
    return n
