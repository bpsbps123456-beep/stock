"""예정 진입 때 알 수 있던 정보로 걸러, 미리 고정한 신호 흐름을 실제 시간 순서로 재생한다."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sources import MIN, DAY, INF, END, arrivals, tradable

FILTERS = ("all", "ema", "down5", "avoid_up", "down60", "both", "agree", "alone", "no_red")
SCENARIOS = {
    "lag1": {},
    "lag0": dict(delay=0),
    "lag5": dict(delay=5),
    "lag10": dict(delay=10),
    "regular": dict(regular=True),
    "next_stop": dict(next_stop=True),
    "joint5": dict(delay=5, regular=True, next_stop=True),
    "manual": dict(manual=True),
}
ACCESS = {
    "target_only": dict(outside="tp"),
    "stop_only": dict(outside="sl"),
    "us_4_20": dict(outside="extended"),
    "hybrid": dict(outside="hybrid"),
    "hybrid_late": dict(outside="hybrid", reaction=1),
    "manual5": dict(manual=True, delay=5),
    "manual_late": dict(manual=True, reaction=1),
    "manual_both": dict(manual=True, delay=5, reaction=1),
}


def features(df, m, x, peers=None):
    if peers is None:
        peers = df
    out = []
    for a in df.itertuples():
        t = a.entry
        j = x.dates.searchsorted(t, "left") - 1
        assert j >= 5 and x.dates[j] < t
        now = x.ends.searchsorted(t, "right") - 1
        old = x.ends.searchsorted(t - 60 * MIN, "right") - 1
        assert x.ends[now] <= t and x.ends[old] <= t - 60 * MIN
        age, past_age = (t - x.ends[now]) // MIN, (t - 60 * MIN - x.ends[old]) // MIN
        r60 = x.c[now] / x.c[old] - 1 if max(age, past_age) <= 5 else np.nan
        ret5 = x.daily[j] / x.daily[j - 5] - 1
        ema = x.daily[j] / x.ema[j] - 1
        hot = ema > 0 and ret5 > 0
        other = peers.loc[(peers.entry < t) & (peers.exit > t) & (peers.rule != a.rule)]
        assert not other.rule.duplicated().any()
        active = sorted(other.rule)
        price = m.mark(t)
        losing = int((other.entry_px > price).sum())
        concurrent = int(((peers.entry == t) & (peers.rule != a.rule)).sum())
        out.append(
            dict(
                id=a.id,
                rule=a.rule,
                plan=a.entry,
                known_day=int(x.dates[j]),
                ema_gap=ema,
                ret5=ret5,
                ret60=r60,
                age_min=age,
                old_age_min=past_age,
                hot=bool(hot),
                other="|".join(active),
                n_other=len(active),
                red=losing,
                ties=concurrent,
                kst_ok=bool(tradable(t)),
                all=True,
                ema=ema < 0,
                down5=ret5 < 0,
                avoid_up=not hot,
                down60=r60 < 0,
                both=not hot and r60 < 0,
                agree=bool(active),
                alone=not active,
                no_red=losing == 0,
            )
        )
    return pd.DataFrame(out).set_index("id", drop=False)


@dataclass(frozen=True)
class Trade:
    id: int
    rule: str
    plan: int
    entry: int
    exit: int
    paid: float
    sold: float
    why: str
    tie: bool = False

    def ret(self, tape, cut=END):
        return (self.sold if self.exit <= cut else tape.mark(cut)) / self.paid - 1


def raw(df):
    return [
        Trade(x.id, x.rule, x.entry, x.entry, x.exit, x.entry_px, x.entry_px * (1 + x.ret), x.reason.lower())
        for x in df.itertuples()
    ]


def thresholds(rule, paid, tick=None):
    tp = paid * (1.05 if rule == "r1" else 1.02)
    if tick:
        tp = np.ceil(round(tp / tick, 7)) * tick
    touch = tp * (1 if rule == "low" else 1.0002)
    sl = paid * {"r1": 0.95, "low": 0.9, "b50": 0}[rule]
    return tp, touch, sl


def resolve(
    x, m, i, paid, *, regular=False, next_stop=False, manual=False, tick=None, outside="all", reaction=0
):
    t, r = int(m.t[i]), x.rule

    def sold(when, price, reason, tie=False):
        assert t < when and (when == INF or when <= END)
        return Trade(x.id, r, x.entry, t, int(when), float(paid), float(price), reason, bool(tie))

    if r == "gap":
        assert t < x.exit and (x.exit % MIN == 0)
        return sold(x.exit, m.mark(x.exit), "time")
    close = int(m.closes[m.closes.searchsorted(t, "right") + int(r != "day")])
    deadline = close
    if manual:
        # 한국 23:55는 UTC 14:55. 신규 진입이 이 시각 이상인 경우는 받지 않는다.
        deadline = ((t + 540 * MIN) // DAY) * DAY + 895 * MIN
        assert t < deadline <= close
    if r != "day":
        tp, touch, sl = thresholds(r, paid, tick)
        a = m.t.searchsorted(t + (5 if r == "r1" else 1) * MIN)
        b = m.t.searchsorted(deadline, "left")
        slc = slice(a, b)
        reg = regular or r == "low"
        if reg or outside != "all":
            # 끝 시각 시가에는 종가 경매만 쓴다. 같은 분의 애프터 고저는 제외한다.
            hit_sl = (m.rth[slc] & (m.l[slc] <= sl)) | (m.auction[slc] & (m.o[slc] <= sl))
            hit_tp = (m.rth[slc] & (m.h[slc] >= touch)) | (m.auction[slc] & (m.o[slc] >= touch))
            if not reg:
                if outside == "extended":
                    allow = (m.wall[slc] >= 240) & (m.wall[slc] < 1200)
                elif outside == "hybrid":
                    allow = tradable(m.t[slc]) & tradable(m.t[slc] + (1 + reaction) * MIN)
                else:
                    allow = True
                if outside != "tp":
                    hit_sl |= allow & (m.l[slc] <= sl)
                if outside != "sl":
                    hit_tp |= allow & (m.h[slc] >= touch)
        else:
            hit_sl = m.l[slc] <= sl
            hit_tp = m.h[slc] >= touch
        hits = np.flatnonzero(hit_sl | hit_tp)
        for p in hits:
            k = int(p)
            j = a + k
            tie = hit_sl[k] and hit_tp[k]
            auction = m.auction[j] and (
                reg or (outside != "all" and (m.o[j] <= sl if hit_sl[k] else m.o[j] >= touch))
            )
            when = int(m.t[j]) + (0 if auction else MIN)
            by_hand = outside == "hybrid" and not (auction or m.rth[j])
            if manual or by_hand or (hit_sl[k] and next_stop):
                # 다음 분 시가 대용. 정규장 전용이면 다음 정상 정규장 봉까지 기다린다.
                z = int(m.t.searchsorted(m.t[j] + (1 + reaction) * MIN))
                while z < b and ((reg and not m.rth[z]) or not m.ok[z]):
                    z += 1
                if by_hand and (z >= b or not tradable(m.t[z]) or m.t[z] >= when + (reaction + 5) * MIN):
                    continue
                if z < b:
                    return sold(m.t[z], m.o[z], "late_stop" if hit_sl[k] else "late_target", tie)
                break
            elif hit_sl[k]:
                return sold(when, min(sl, m.o[j]), "stop", tie)
            else:
                return sold(when, tp if r == "b50" else max(tp, m.o[j]), "target")
    if deadline >= END:
        return sold(INF, np.nan, "open")
    if manual:
        q = m.first_open(deadline)
        if q < 0 or not tradable(m.t[q]):
            raise ValueError("23:55 이후 자정 전 체결가 없음")
        return sold(m.t[q], m.o[q], "kst2355")
    return sold(close, m.auction_px(close), "close")


def candidates(df, m, *, delay=1, quotes=None, **opts):
    ids = arrivals(df, m, delay)
    out, reject = [], {}
    for x in df.itertuples():
        i = ids[x.id]
        if isinstance(i, str):
            reject[x.id] = i
            continue
        t = int(m.t[i])
        if opts.get("manual"):
            cut = ((t + 540 * MIN) // DAY) * DAY + 895 * MIN
            if t >= cut:
                reject[x.id] = "after_cut"
                continue
            if not m.rth_at(cut):
                reject[x.id] = "holiday_cut"
                continue
        paid, tick = m.o[i], None
        if quotes is not None:
            q = quotes.loc[t]
            if not np.isfinite(q.price):
                reject[x.id] = "no_quote"
                continue
            paid, tick = q.price, 0.01 * q.factor
        out.append(resolve(x, m, i, paid, tick=tick, **opts))
    assert len(out) + len(reject) == len(df)
    return out, reject


def book(pool, info, rule=None, choose=None, start=0, end=END, joint=False):
    """예정 시각 선별. 겹쳐 건너뛴 자리와 동시에 여러 개였던 경우도 기록한다."""
    pool = [x for x in pool if (rule is None or x.rule == rule) and start <= x.plan < end]
    chosen, skip = [], {}
    free = 0
    for x in pool:
        filt = choose(x.plan) if choose else "all"
        if not info.at[x.id, filt]:
            skip[x.id] = "screen"
        elif x.plan < free:
            skip[x.id] = "busy"
        elif joint and info.at[x.id, "ties"] > 0:
            skip[x.id] = "simultaneous"
        elif x.entry >= end:
            skip[x.id] = "pending_entry"
        else:
            chosen.append(x)
            free = x.exit
    assert all(a.exit <= b.plan <= b.entry for a, b in zip(chosen, chosen[1:]))
    return chosen, skip
