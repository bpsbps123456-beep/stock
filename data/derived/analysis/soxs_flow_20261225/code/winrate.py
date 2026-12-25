"""승률 하락의 크기, 물살과 지표의 몫, SOXL판 비교, 전에 같은 일이 있었던 날들. (engine.py 뒤에 실행. tide를 붙이면 무작위 날짜 대조만)"""
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

import engine as E
from engine import base, lab, astra, MIN, NEW, JUL, ET, RULES, NAME, OUT, WORLD, CLOSES

CUTS = [("7~9월", "2026-07-01", "2026-09-30"), ("10월", "2026-10-01", "2026-10-31"), ("11월", "2026-11-01", "2026-11-30"),
        ("12/1~15", "2026-12-01", "2026-12-15"), ("12/16~24", "2026-12-16", "2026-12-24")]
DAYS = [str(x.date()) for x in E.SCHED.index if "2026-07-01" <= str(x.date()) <= "2026-12-24"]
START = {d: (pd.Timestamp(d, tz=ET) - pd.Timedelta(hours=4)).value for d in DAYS}      # 전날 20:00 ET
rng = np.random.default_rng(20261225)


def session(t):
    x = pd.DatetimeIndex(np.asarray(t), tz="UTC").tz_convert(ET) + pd.Timedelta(hours=4)
    day = x.strftime("%Y-%m-%d").to_numpy()
    ix = np.searchsorted(DAYS, day)                    # 주말 시간외 진입은 다음 거래일
    return np.array([DAYS[min(i, len(DAYS) - 1)] for i in ix])


def label(day):
    return next(n for n, a, b in CUTS if a <= day <= b)


def load(case="lag1"):
    d = pd.read_csv(OUT / "results/trades.csv", float_precision="round_trip")
    if case == "shown":                                # 아스트라만 '화면에 뜬 LONG' 기준으로 바꾼다
        d = d[(d.case == "lag1") & (d.rule != "astra") | (d.case == "shown")].copy()
    else:
        d = d[d.case == case].copy()
    d["day"] = session(d.entry)
    d["win"] = d.day.map(label)
    d["ok"] = d.ret > 0
    return d.reset_index(drop=True)


class Any:
    """같은 시각, 아무 날짜에나 들어간 거래. 청산 규칙은 지표 그대로다."""

    def __init__(self, world):
        t = WORLD[world]
        self.m = m = t["SOXS"]
        lab.volatility(m)
        with patch.object(base, "END", NEW):
            self.L = astra.Lab(m)
        e = self.L.e
        ls, ss = e.scores(astra.BASE.weights)
        up = lambda s: (s >= 1400) & (np.r_[0, s[:-1]] < 1400)  # noqa: E731
        b, s = up(ls) & e.z.long_ok.values, up(ss) & e.z.short_ok.values
        self.cuts = e.t[s & ~b]
        self.memo = {}

    def ret(self, rule, off, day):
        key = rule, off, day
        if key not in self.memo:
            self.memo[key] = self._ret(rule, off, day)
        return self.memo[key]

    def _ret(self, rule, off, day):
        m = self.m
        i = m.first_open(START[day] + off * MIN)
        if i < 0 or not base.tradable(m.t[i]):
            return np.nan
        t = int(m.t[i])
        with patch.object(base, "END", NEW):
            if rule == "astra":
                k = self.L.t.searchsorted(t - MIN, "right") - 1
                t0 = self.L.t[k]
                nxt = self.cuts.searchsorted(t0, "right")
                opp = self.cuts[nxt] if nxt < len(self.cuts) else E.astra.INF
                if t >= opp:
                    return np.nan
                j = np.r_[m.available, m.n][m.available.searchsorted(m.t.searchsorted(min(opp, NEW) + MIN))]
                x = self.L.one((t0, i, j, self.L.atr[k], self.L.z.close.values[k]), "slot_half_entry")
            else:
                if rule == "gap":
                    k = m.opens.searchsorted(t)
                    until = m.opens[k] + 15 * MIN
                else:
                    until = m.closes[m.closes.searchsorted(t, "right") + int(rule != "day")]
                s = base.Signal(0, rule, t - MIN, i, int(until))
                x = lab.one(m, s, "double" if rule == "v3" else "base", "main")
        return np.nan if x is None else x.ret(m, NEW)


def tide(d):
    """실제와 '같은 시각·같은 구간의 아무 날'의 승률·평균."""
    rows = []
    for w in "SL":
        a = Any(w)
        q = d[d.world == w]
        off = ((q.entry - q.day.map(START)) // MIN).to_numpy()
        for name, lo, hi in CUTS + [("11월 이후", "2026-11-01", "2026-12-24"), ("12월", "2026-12-01", "2026-12-24"),
                                    ("7월 이후", "2026-07-01", "2026-12-24")]:
            days = [x for x in DAYS if lo <= x <= hi]
            keep = ((q.day >= lo) & (q.day <= hi)).to_numpy()
            z, o = q[keep], off[keep]
            pool = [np.array([v for v in (a.ret(r, k, x) for x in days) if np.isfinite(v)]) for r, k in zip(z.rule, o)]
            draws = np.stack([p[rng.integers(len(p), size=2000)] for p in pool])
            hit, avg = (draws > 0).mean(0), draws.mean(0)
            # 같은 날 거래는 함께 옮긴다(하루에 여러 지표가 같은 쪽으로 사므로 이쪽이 정직한 p)
            grid = np.array([[a.ret(r, k, x) for x in days] for r, k in zip(z.rule, o)])
            _, g = np.unique(z.day.to_numpy(), return_inverse=True)
            pick = grid[np.arange(len(z))[:, None], rng.integers(len(days), size=(g.max() + 1, 2000))[g]]
            some = np.isfinite(pick)
            dhit, davg = ((pick > 0) & some).sum(0) / some.sum(0), np.nansum(pick, 0) / some.sum(0)
            rows.append(dict(world=w, window=name, n=len(z), win=z.ok.mean(), any_win=np.mean([(p > 0).mean() for p in pool]),
                             ret=z.ret.mean(), any_ret=np.mean([p.mean() for p in pool]),
                             p_win=(hit >= z.ok.mean()).mean(), p_ret=(avg >= z.ret.mean()).mean(),
                             p_win_day=(dhit >= z.ok.mean()).mean(), p_ret_day=(davg >= z.ret.mean()).mean()))
    return pd.DataFrame(rows)


def mix(d):
    """7~11월 지표별 승률에 이번 구간의 건수를 곱한 기대 승률."""
    out = []
    for w in "SL":
        q = d[d.world == w]
        ref = q[q.day < "2026-12-01"].groupby("rule").ok.mean()
        avg = q[q.day < "2026-12-01"].groupby("rule").ret.mean()
        for name, lo, hi in CUTS:
            z = q[(q.day >= lo) & (q.day <= hi)]
            p = z.rule.map(ref)
            out.append(dict(world=w, window=name, n=len(z), win=z.ok.mean(), mix_win=p.mean(), ret=z.ret.mean(),
                            mix_ret=z.rule.map(avg).mean(), z=(z.ok.sum() - p.sum()) / np.sqrt((p * (1 - p)).sum())))
        # 11/30이 든 주는 11월 몫과 12월 몫으로 나눈다
        week = pd.to_datetime(q.day).dt.to_period("W-FRI").astype(str) + np.where(q.day >= "2026-12-01", " 12월", "")
        q = q.assign(week=week, gap=q.ok - q.rule.map(ref), rgap=q.ret - q.rule.map(avg))
        g = q.groupby("week").agg(gap=("gap", "sum"), rgap=("rgap", "sum"), n=("gap", "size"))
        dec = g.index.str.endswith("12월")
        stat = lambda k, v: v[k].sum() / g.n[k].sum() - v[~k].sum() / g.n[~k].sum()  # noqa: E731
        sims = np.array([[stat(k, g.gap), stat(k, g.rgap)] for k in (rng.permutation(dec) for _ in range(4000))])
        real = stat(dec, g.gap), stat(dec, g.rgap)
        out.append(dict(world=w, window="12월 대 7~11월(주 섞기)", n=int(g.n[dec].sum()), win=real[0], ret=real[1],
                        mix_win=(sims[:, 0] <= real[0]).mean(), mix_ret=(sims[:, 1] <= real[1]).mean()))
    return pd.DataFrame(out)


def closes():
    c = np.array([x for x in CLOSES if x <= NEW and x > pd.Timestamp("2026-05-01", tz=ET).value])
    f = pd.DataFrame({s: [E.TAPES[s].auction_px(x) for x in c] for s in ("SOXX", "SOXL", "SOXS")},
                     index=pd.DatetimeIndex(c, tz="UTC").tz_convert(ET).strftime("%Y-%m-%d"))
    f["close_ns"] = c
    return f


def by_tide(d, px):
    """SOXX가 오른 날·내린 날(그 거래일 종가 기준)에 들어간 거래의 승률. 사후 설명용."""
    r = px.SOXX.pct_change()
    q = d.assign(up=d.day.map(r) > 0)
    g = q.groupby(["world", "up"]).agg(n=("ok", "size"), win=("ok", "mean"), ret=("ret", "mean")).reset_index()
    wk = q.assign(week=pd.to_datetime(q.day).dt.to_period("W-FRI").astype(str))
    ww = wk.groupby(["world", "week"]).agg(n=("ok", "size"), win=("ok", "mean"), ret=("ret", "mean")).unstack("world")
    ww.columns = [f"{a}_{b}" for a, b in ww.columns]
    p = px.SOXX.copy()
    p.index = pd.to_datetime(p.index)
    last = p.groupby(p.index.to_period("W-FRI")).last().pct_change()
    last.index = last.index.astype(str)
    ww["soxx"] = last.reindex(ww.index)
    return g, ww


def episodes(d, px, n=20):
    q = d[(d.world == "S") & (d.exit > 0)].sort_values(["exit", "entry", "rule"])
    roll = q.ok.rolling(n).mean()
    m = q.ret.rolling(n).mean()
    ex = q.exit.to_numpy()
    rows = []
    for day, c in px.close_ns.items():
        if day < "2026-07-01":
            continue
        k = ex.searchsorted(c, "right") - 1
        rows.append(dict(day=day, win20=roll.iloc[k] if k >= 0 else np.nan, ret20=m.iloc[k] if k >= 0 else np.nan))
    s = pd.DataFrame(rows).set_index("day")
    s = s.join(px[["SOXX", "SOXL", "SOXS"]])
    for h in (5, 10):
        for a in ("SOXX", "SOXL", "SOXS"):
            s[f"{a}_f{h}"] = s[a].shift(-h) / s[a] - 1
        for w in "SL":
            z = d[d.world == w]
            nxt = []
            for i in range(len(s)):
                span = s.index[i + 1: i + 1 + h]
                y = z[z.day.isin(span)] if len(span) == h else z.iloc[:0]
                nxt.append((y.ok.mean(), y.ret.mean()) if len(y) else (np.nan, np.nan))
            s[f"{w}_win_f{h}"], s[f"{w}_ret_f{h}"] = map(list, zip(*nxt))
    return s


def main():
    d, c, v = load(), load("chart"), load("shown")
    px = closes()
    px.to_csv(OUT / "results/closes.csv", float_format="%.10g", lineterminator="\n")
    f = lambda x: x.round(4).to_string()  # noqa: E731
    for name, q in (("lag1", d), ("chart", c), ("shown", v)):
        g = q.groupby(["world", "rule", "win"]).agg(n=("ok", "size"), win=("ok", "mean"), ret=("ret", "mean"))
        g.rename_axis(["world", "rule", "window"]).to_csv(OUT / f"results/winrate_{name}.csv", float_format="%.6g", lineterminator="\n")
    if "tide" in sys.argv:
        t = tide(d)
        t.to_csv(OUT / "results/tide.csv", index=False, float_format="%.6g", lineterminator="\n")
        return print(f(t))
    x = mix(d)
    x.to_csv(OUT / "results/mix.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(f(x))
    g, ww = by_tide(d, px)
    ww.to_csv(OUT / "results/weekly.csv", float_format="%.6g", lineterminator="\n")
    print(f(g)); print(f(ww)); print(ww[["ret_S", "ret_L", "win_S", "win_L", "soxx"]].corr().round(2).to_string())
    s = episodes(d, px)
    s.to_csv(OUT / "results/rolling.csv", float_format="%.6g", lineterminator="\n")
    print(f(s[["win20", "ret20", "SOXX", "SOXX_f5", "SOXX_f10", "S_ret_f5", "L_ret_f5", "S_ret_f10", "L_ret_f10"]].iloc[8:]))


if __name__ == "__main__":
    main()
