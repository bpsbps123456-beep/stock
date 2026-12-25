"""winrate.py·engine.py를 부르지 않고 trades.csv와 원본 분봉만으로 승률·대조군·SOXL판을 다시 계산한다.
단순화: 아스트라의 '반대 신호' 청산은 빼고 손절·목표만 쓴다(최대 10일). 나머지 목표·손절·기한은 원 규칙과 같다.
사용: py -B code/verify/winrate.py"""
import json
import time
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

T0 = time.time()
OUT = Path(__file__).resolve().parents[2]
A = OUT.parent
ET, M = "America/New_York", 60_000_000_000
ns = lambda s: pd.Timestamp(s, tz=ET).value  # noqa: E731
END = ns("2026-12-24 17:00")
RULES = ["r1", "v3", "low", "gap", "day", "astra"]
CUTS = {"7~9월": ("2026-07-01", "2026-09-30"), "10월": ("2026-10-01", "2026-10-31"), "11월": ("2026-11-01", "2026-11-30"),
        "12/1~15": ("2026-12-01", "2026-12-15"), "12/16~24": ("2026-12-16", "2026-12-24")}
WIDE = {**CUTS, "11월 이후": ("2026-11-01", "2026-12-24"), "12월": ("2026-12-01", "2026-12-24"), "7월 이후": ("2026-07-01", "2026-12-24")}
sch = xc.get_calendar("XNYS").schedule.loc["2025-01-02":"2026-12-31"]
OPENS, CLOSES = (pd.DatetimeIndex(sch[k]).as_unit("ns").asi8 for k in ("open", "close"))
DAYS = [str(x.date()) for x in sch.index if "2026-07-01" <= str(x.date()) <= "2026-12-24"]
DN = np.array(DAYS)
START = np.array([(pd.Timestamp(d, tz=ET) - pd.Timedelta(hours=4)).value for d in DAYS])
kst_ok = lambda t: (t // M + 540) % 1440 >= 480  # noqa: E731
rng = np.random.default_rng(7)


class Tape:
    def __init__(self, sym):
        parts = []
        p = pd.read_parquet(A / f"soxs_minute_run_20261211/cache/m1_{sym}.parquet")
        if sym == "SOXS":
            p = pd.concat([p, pd.read_parquet(A / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet")])
        p = p.assign(t=p.start.dt.as_unit("ns").astype("int64"))
        parts.append(p.rename(columns=dict(open="o", high="h", low="l", close="c"))[["t", "o", "h", "l", "c", "feed"]])
        q = pd.read_csv(A / "astra_20261214/sip.csv", float_precision="round_trip").query("symbol==@sym")
        q = q.assign(t=pd.to_datetime(q.start, utc=True).dt.as_unit("ns").astype("int64"), feed="sip")
        parts.append(q.rename(columns=dict(open="o", high="h", low="l", close="c"))[["t", "o", "h", "l", "c", "feed"]])
        if sym == "SOXS":
            names = "before_open open_prices finish_prices carry_prices_12 carry_prices_14 carry_prices_17 carry_prices_20 carry_prices_2330 carry_prices_06".split()
            fs = [A / f"astra_daily_20261214/{n}.csv" for n in names] + [A / "astra_vol_20261216/dec15_close.csv"]
            parts += [pd.read_csv(f, float_precision="round_trip").assign(feed="sip") for f in fs]
        else:
            parts.append(pd.read_csv(A / "soxs_slot_20261216/tail.csv", float_precision="round_trip").query("symbol==@sym").assign(feed="sip"))
        parts.append(pd.read_csv(OUT / "tail.csv", float_precision="round_trip").query("symbol==@sym").assign(feed="sip"))
        d = pd.concat([x[["t", "o", "h", "l", "c", "feed"]] for x in parts])
        dup = d[d.duplicated("t", keep=False)].groupby("t")[["o", "h", "l", "c"]].agg(lambda x: x.max() - x.min())
        self.dups, self.dupgap = len(dup), float(dup.to_numpy().max()) if len(dup) else 0.0
        d = d.drop_duplicates("t").sort_values("t")
        self.t = d.t.to_numpy()
        self.o, self.h, self.l, self.c = (d[k].to_numpy(float, copy=True) for k in "ohlc")
        loc = pd.DatetimeIndex(self.t, tz="UTC").tz_convert(ET)
        self.wall = (loc.hour * 60 + loc.minute).to_numpy().astype("int64")
        # 12/6까지 04:00 ET 첫 SIP 봉은 튀는 값이라 원 연구와 같이 정리한다
        bad = (self.wall == 240) & (d.feed.to_numpy() == "sip") & (self.t < ns("2026-12-06 20:00"))
        bad[0] = False
        ii = np.flatnonzero(bad)
        use = ii[self.t[ii] - self.t[ii - 1] <= 30 * M]
        self.o[use] = self.c[use - 1]
        self.l[ii], self.h[ii] = np.minimum(self.o[ii], self.c[ii]), np.maximum(self.o[ii], self.c[ii])
        self.ok = ~bad
        k = OPENS.searchsorted(self.t, "right") - 1
        self.rth = (k >= 0) & (self.t < CLOSES[k])
        self.auc = np.isin(self.t, CLOSES)
        self.can = self.ok & kst_ok(self.t)

    def at(self, t):
        """t 이후 5분 안의 첫 봉"""
        i = int(self.t.searchsorted(t))
        while i < len(self.t) and not self.ok[i]:
            i += 1
        return i if i < len(self.t) and self.t[i] < t + 5 * M else -1

    def cross(self, t):
        i = self.t.searchsorted(t)
        return self.o[i] if i < len(self.t) and self.t[i] == t else self.c[i - 1]

    def last(self, t):
        return self.c[(self.t + M).searchsorted(t, "right") - 1]


def atr15(m):
    """15분봉(ET 벽시계) Wilder ATR14와 '같은 시각 직전 20개 중 지금 이하 비율'."""
    keep = m.t >= ns("2026-04-01")
    end = m.t[keep] + (15 - m.wall[keep] % 15) * M
    b = pd.DataFrame(dict(h=m.h[keep], l=m.l[keep], c=m.c[keep])).groupby(end).agg(dict(h="max", l="min", c="last"))
    pc = b.c.shift()
    tr = np.maximum(b.h - b.l, np.maximum((b.h - pc).abs(), (b.l - pc).abs())).to_numpy(copy=True)
    tr[0] = b.h.iloc[0] - b.l.iloc[0]
    a = np.full(len(tr), np.nan)
    a[13] = tr[:14].mean()
    for i in range(14, len(tr)):
        a[i] = a[i - 1] + (tr[i] - a[i - 1]) / 14
    f = a / b.c.to_numpy()
    loc = pd.DatetimeIndex(b.index, tz="UTC").tz_convert(ET)
    slot, seen, high = (loc.hour * 60 + loc.minute).to_numpy(), {}, np.zeros(len(f), bool)
    for i, (s, v) in enumerate(zip(slot, f)):
        if np.isfinite(v):
            q = seen.setdefault(s, [])
            high[i] = len(q) >= 20 and sum(x <= v for x in q[-20:]) >= 10
            q.append(v)
    return b.index.to_numpy(), a, high, b.c.to_numpy()


class Sim:
    def __init__(self, sym):
        self.m = Tape(sym)
        self.bt, self.atr, self.high, self.bc = atr15(self.m)

    def run(self, rule, i, plan=None):
        m, t = self.m, int(self.m.t[i])
        paid = m.o[i]
        if rule == "gap":
            until = OPENS[OPENS.searchsorted(t)] + 15 * M
            return m.last(until) / paid - 1 if until <= END else np.nan
        if rule == "day":
            return m.cross(CLOSES[CLOSES.searchsorted(t, "right")]) / paid - 1
        lim, wait, close = 1e9, 1, None
        if rule == "astra":
            k = self.bt.searchsorted((t - M) if plan is None else plan, "right") - 1
            a, base = self.atr[k], self.bc[k]
            sl, tp = base - (3 if self.high[k] else 1.5) * a, base + 4.5 * a
            touch = tp * 1.0002
            if not sl < paid < tp:
                return np.nan
            until = t + 14400 * M
        else:
            until = CLOSES[CLOSES.searchsorted(t, "right") + 1]
            tp = paid * (1.05 if rule == "r1" else 1.02)
            touch = tp * (1 if rule == "low" else 1.0002)
            sl = paid * dict(r1=0.95, low=0.9, v3=0.92)[rule]
            wait = 5 if rule == "r1" else 1
        a, b = m.t.searchsorted(t + wait * M), m.t.searchsorted(min(until, END + M))
        h, lo, o = m.h[a:b], m.l[a:b], m.o[a:b]
        if rule == "low":
            h = np.where(m.rth[a:b], h, np.where(m.auc[a:b], o, -np.inf))
            lo = np.where(m.rth[a:b], lo, np.where(m.auc[a:b], o, np.inf))
        line = np.full(b - a, sl)
        if rule == "v3":
            age = (m.t[a:b] - t) // M
            step = np.maximum.accumulate(np.where(m.can[a:b], (age >= 180) * 1 + (age >= 480), 0)) if b > a else np.zeros(0, int)
            mult = 2 if self.high[self.bt.searchsorted(t, "right") - 1] else 1
            line = paid * (1 - mult * np.array([0.08, 0.06, 0.04])[step])
        hit = (lo <= line) | (h >= touch)
        if hit.any():
            j = int(hit.argmax())
            if lo[j] <= line[j] and not (o[j] >= touch):
                return min(line[j], o[j]) / paid - 1
            return (tp if rule == "v3" else max(tp, o[j])) / paid - 1
        if rule == "astra" or until > END:
            return m.last(END) / paid - 1
        return m.cross(until) / paid - 1


def day_of(t):
    x = pd.DatetimeIndex(np.asarray(t), tz="UTC").tz_convert(ET) + pd.Timedelta(hours=4)
    return DN[np.minimum(np.searchsorted(DN, x.strftime("%Y-%m-%d").to_numpy()), len(DN) - 1)]


def cut(q, w):
    lo, hi = WIDE[w]
    return q[(q.day >= lo) & (q.day <= hi)]


r4 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 5)  # noqa: E731
raw = pd.read_csv(OUT / "results/trades.csv", float_precision="round_trip")
R = {"note": "win=ret>0. 비용 0%"}
raw["day"] = day_of(raw.entry)
raw["ok"] = raw.ret > 0
d = raw[raw.case == "lag1"].sort_values(["world", "entry", "rule"]).reset_index(drop=True)
sim = {"S": Sim("SOXS"), "L": Sim("SOXL")}
xx = Tape("SOXX")
R["tape"] = {s: dict(bars=len(m.t), dup_minutes=m.dups, dup_max_price_gap=m.dupgap) for s, m in (("SOXS", sim["S"].m), ("SOXL", sim["L"].m), ("SOXX", xx))}

# 1. 원장 무결성: 진입가=그 분 시가, 수익=매도/매수-1, 겹침 없음, 한국 08~24시
chk = {}
for w in "SL":
    m, q = sim[w].m, d[d.world == w]
    i = m.t.searchsorted(q.entry)
    chk[w] = dict(n=len(q), entry_bar_missing=int((m.t[i] != q.entry).sum()), paid_max_gap=float(np.abs(m.o[i] / q.paid - 1).max()),
                  ret_max_gap=float(np.abs(q.sold / q.paid - 1 - q.ret).max()), outside_kst=int((~kst_ok(q.entry.to_numpy())).sum()),
                  lag_min=sorted(set(((q.entry - q.plan) // M).tolist())), open_trades=int((q.exit == 0).sum()),
                  overlap=int(sum((g.exit.to_numpy()[:-1] > g.entry.to_numpy()[1:]).sum() for _, g in q.sort_values("entry").groupby("rule"))))
    mine = np.array([sim[w].run(r, k, p) for r, k, p in zip(q.rule, i, q.plan)])
    d.loc[q.index, "mine"] = mine
    e = np.abs(mine - q.ret.to_numpy())
    chk[w]["replay"] = {r: dict(n=int((q.rule == r).sum()), same=int((e[(q.rule == r).to_numpy()] < 1e-6).sum()),
                                win_flips=int(((mine > 0) != q.ok.to_numpy())[(q.rule == r).to_numpy()].sum())) for r in RULES}
R["ledger_check"] = chk

# 2. C1 승률
def cell(z):
    return dict(n=len(z), k=int(z.ok.sum()), win=r4(z.ok.mean()), ret=r4(z.ret.mean())) if len(z) else dict(n=0)


R["win"] = {c: {w: {n: cell(cut(raw[(raw.world == w) & (raw.case == c)], n)) for n in WIDE} for w in "SL"} for c in ("lag1", "chart")}
R["win_by_rule"] = {w: {r: {n: cell(cut(d[(d.world == w) & (d.rule == r)], n)) for n in WIDE} for r in RULES} for w in "SL"}
z = d[d.world == "S"].sort_values(["exit", "entry"])
roll = z.ok.rolling(20).mean().to_numpy()
ex = z.exit.to_numpy()
rc = {}
for x in DAYS:
    c = CLOSES[np.searchsorted([str(k.date()) for k in sch.index], x)]
    k = ex.searchsorted(c, "right")
    rc[x] = roll[k - 1] if k >= 20 else np.nan
s = pd.Series(rc)
R["roll20"] = dict(last=r4(s.iloc[-1]), min=r4(s.min()), min_days=s.index[s == s.min()].tolist(), dec_path={k: r4(v) for k, v in s["2026-12-01":].items()},
                   min_before_dec=r4(s[:"2026-11-30"].min()), min_before_dec_days=s[:"2026-11-30"].index[s[:"2026-11-30"] == s[:"2026-11-30"].min()].tolist(),
                   days_at_or_below_045_before_dec=int((s[:"2026-11-30"] <= 0.45).sum()))

# 3. 하락이 한 지표에 몰렸나 (S판, 기준 = 7~11월 지표별 승률)
def split(q, late, ref=("2026-07-01", "2026-11-30")):
    b = q[(q.day >= ref[0]) & (q.day <= ref[1])]
    y = cut(q, late)
    m0, r0 = b.groupby("rule").ok.mean(), b.groupby("rule").ret.mean()
    out = {}
    for r in RULES:
        g = y[y.rule == r]
        o = y[y.rule != r]
        bo = b[b.rule != r]
        out[r] = dict(n=len(g), win=r4(g.ok.mean()), ref=r4(m0[r]), extra_losses=r4((m0[r] - g.ok).sum()), ret_sum_gap=r4((g.ret - r0[r]).sum()),
                      drop_without=r4(o.ok.mean() - bo.ok.mean()), adj_drop_without=r4((o.ok - o.rule.map(m0)).mean()))
    out["all"] = dict(n=len(y), win=r4(y.ok.mean()), base=r4(b.ok.mean()), raw_drop=r4(y.ok.mean() - b.ok.mean()), adj_drop=r4((y.ok - y.rule.map(m0)).mean()),
                      expected_win=r4(y.rule.map(m0).mean()), extra_losses=r4((y.rule.map(m0) - y.ok).sum()), adj_ret_drop=r4((y.ret - y.rule.map(r0)).mean()))
    return out


R["who"] = {n: split(d[d.world == "S"], n) for n in ("12월", "12/1~15", "12/16~24")}

# 4. 12월 하락의 우연 확률: 거래일 묶음 부트스트랩 + 연속 창 비교
def tests(q, B=10000):
    """지표마다 기준 승률은 부트스트랩 때마다 다시 잰다."""
    ri = q.rule.map({r: i for i, r in enumerate(RULES)}).to_numpy()
    di = np.searchsorted(DN, q.day.to_numpy())
    N, K = len(DN), len(RULES)
    n, k, v = (np.zeros((N, K)) for _ in range(3))
    np.add.at(n, (di, ri), 1), np.add.at(k, (di, ri), q.ok.to_numpy(float)), np.add.at(v, (di, ri), q.ret.to_numpy())

    def stat(a, b):  # a=뒤, b=앞 날짜 번호 (.., days)
        na, nb = n[a].sum(-2), n[b].sum(-2)
        out = []
        for x in (k, v):
            xa, xb = x[a].sum(-2), x[b].sum(-2)
            ref = np.divide(xb, nb, out=np.zeros_like(xb), where=nb > 0)
            out += [xa.sum(-1) / na.sum(-1) - xb.sum(-1) / nb.sum(-1), (xa - na * ref).sum(-1) / na.sum(-1)]
        return np.array(out)

    late, early = np.flatnonzero(DN >= "2026-12-01"), np.flatnonzero(DN < "2026-12-01")
    real = stat(late, early)
    res = dict(days=[len(late), len(early)], real=dict(zip(("win_raw", "win_adj", "ret_raw", "ret_adj"), map(r4, real))))

    def draw(ix, block):
        if block == 1:
            return rng.choice(ix, (B, len(ix)))
        s0 = rng.integers(0, len(ix), (B, -(-len(ix) // block)))
        return ix[(s0[..., None] + np.arange(block)).reshape(B, -1)[:, :len(ix)] % len(ix)]

    for name, bl in (("day", 1), ("block5", 5)):
        x = stat(draw(late, bl), draw(early, bl))
        res[name] = {key: dict(p_ge0=r4((x[i] >= 0).mean()), p_centered=r4((x[i] - real[i] <= real[i]).mean()), ci95=[r4(y) for y in np.quantile(x[i], [.025, .975])])
                     for i, key in enumerate(res["real"])}
    pm = np.array([rng.permutation(N) for _ in range(B)])
    x = stat(pm[:, :len(late)], pm[:, len(late):])
    res["day_shuffle_p"] = {key: r4((x[i] <= real[i] + 1e-12).mean()) for i, key in enumerate(res["real"])}
    L = len(late)
    win = [(DAYS[a], *stat(np.arange(a, a + L), np.r_[0:a, a + L:N])) for a in range(N - L + 1)]
    w = pd.DataFrame(win, columns=["first", *res["real"]])
    res["contiguous"] = dict(windows=len(w), length=L, as_low={key: int((w[key] <= w[key].iloc[-1] + 1e-12).sum()) for key in res["real"]},
                             lowest={key: w.nsmallest(5, key)[["first", key]].round(4).values.tolist() for key in ("win_raw", "win_adj")})
    return res


R["dec_tests"] = {w: tests(d[d.world == w]) for w in "SL"}
R["dec_tests"]["S_without"] = {r: {a: R0[b][c] for a, b, c in (("real", "real", "win_adj"), ("p", "day_shuffle_p", "win_adj"))}
                               for r in RULES for R0 in [tests(d[(d.world == "S") & (d.rule != r)], 3000)]}

# 4-1. 원 보고의 '주 섞기'를 다시: 11/28~12/4 주는 11/30을 품는다. 그대로 센 것과 11/30을 앞 주에 붙인 것
def weeks(q, fix):
    day = pd.to_datetime(q.day.where(~(fix & (q.day == "2026-11-30")), "2026-11-27"))
    early = q[q.day < "2026-12-01"]
    e = (q.ok - q.rule.map(early.groupby("rule").ok.mean())).astype(float)
    g = pd.DataFrame(dict(e=e, w=day.dt.to_period("W-FRI"))).groupby("w").e.agg(["sum", "size"])
    late = np.arange(len(g)) >= len(g) - 4
    f = lambda k: g["sum"][k].sum() / g["size"][k].sum() - g["sum"][~k].sum() / g["size"][~k].sum()  # noqa: E731
    x = np.array([f(rng.permutation(late)) for _ in range(3000)])
    return dict(weeks=len(g), late_n=int(g["size"][late].sum()), real=r4(f(late)), p=r4((x <= f(late) + 1e-12).mean()))


R["week_shuffle"] = {w: dict(as_reported=weeks(d[d.world == w], False), nov30_fixed=weeks(d[d.world == w], True)) for w in "SL"}
R["nov30"] = {w: cell(d[(d.world == w) & (d.day == "2026-11-30")]) for w in "SL"}

# 5. C2 대조군 (가) 같은 시각·같은 구간의 아무 날, (나) 같은 구간의 한국 08~24시 아무 시각(10분 간격)
R["control"] = {}
for w in "SL":
    s, q = sim[w], d[d.world == w].reset_index(drop=True)
    m = s.m
    off = q.entry.to_numpy() - START[np.searchsorted(DN, q.day.to_numpy())]
    memo = {}

    def get(r, t):
        if (r, t) not in memo:
            i = m.at(t)
            memo[r, t] = s.run(r, i) if i >= 0 and kst_ok(m.t[i]) else np.nan
        return memo[r, t]

    same = np.array([[get(r, int(x + o)) for x in START] for r, o in zip(q.rule, off)])          # 거래 x 날짜
    grid = np.arange(0, 1440, 10) * M
    free = {r: np.array([[get(r, int(x + g)) if kst_ok(x + g) and x + g < END - M else np.nan for g in grid] for x in START]) for r in RULES}
    out = {}
    for name, (lo, hi) in WIDE.items():
        dd = np.flatnonzero((DN >= lo) & (DN <= hi))
        ix = np.flatnonzero((q.day >= lo) & (q.day <= hi))
        y = q.loc[ix]
        a = same[np.ix_(ix, dd)]
        seen = np.isfinite(a)
        win_a, ret_a = ((a > 0).sum(1) / seen.sum(1)).mean(), np.nanmean(a, 1).mean()
        pools = [x[g] for x, g in zip(a, seen)]
        B = 4000
        dr = np.stack([p[rng.integers(len(p), size=B)] for p in pools])
        # 같은 날 거래는 함께 옮긴다(동시 진입의 상관을 지킨다)
        own = np.unique(np.searchsorted(DN, y.day.to_numpy()), return_inverse=True)[1]
        mv = rng.integers(len(dd), size=(own.max() + 1, B))
        bl = np.take_along_axis(a, mv[own], 1)
        okn = np.isfinite(bl).sum(0)
        blw, blr = (bl > 0).sum(0) / okn, np.nanmean(bl, 0)
        fp = [free[r][dd][np.isfinite(free[r][dd])] for r in y.rule]
        fr = np.stack([p[rng.integers(len(p), size=B)] for p in fp])
        win_b, ret_b = np.mean([(p > 0).mean() for p in fp]), np.mean([p.mean() for p in fp])
        W, V = y.ok.mean(), y.ret.mean()
        out[name] = dict(n=len(y), win=r4(W), ret=r4(V), A_win=r4(win_a), A_ret=r4(ret_a), A_p_win=r4(((dr > 0).mean(0) >= W).mean()), A_p_ret=r4((dr.mean(0) >= V).mean()),
                         A_dayblock_p_win=r4((blw >= W).mean()), A_dayblock_p_ret=r4((blr >= V).mean()),
                         B_win=r4(win_b), B_ret=r4(ret_b), B_p_win=r4(((fr > 0).mean(0) >= W).mean()), B_p_ret=r4((fr.mean(0) >= V).mean()),
                         by_rule={r: dict(n=int((y.rule == r).sum()), win=r4(y.ok[y.rule == r].mean()), A=r4(np.mean([(p > 0).mean() for p, k in zip(pools, y.rule) if k == r])) ,
                                          B=r4(np.mean([(p > 0).mean() for p, k in zip(fp, y.rule) if k == r]))) for r in RULES if (y.rule == r).any()})
    R["control"][w] = out
    # 12월과 7~11월의 차이를 물살(대조군)과 지표 몫으로 나눈다
    e = np.flatnonzero(q.day < "2026-12-01")
    dd = np.flatnonzero(DN < "2026-12-01")
    a, g = same[np.ix_(e, dd)], out["12월"]
    base_a = ((a > 0).sum(1) / np.isfinite(a).sum(1)).mean()
    base_b = np.mean([(lambda p: (p[np.isfinite(p)] > 0).mean())(free[r][dd]) for r in q.rule[e]])
    base = q.ok[e].mean()
    R["control"][w]["12월-7~11월"] = dict(real=r4(g["win"] - base), base=r4(base), A_base=r4(base_a), A_shift=r4(g["A_win"] - base_a), B_base=r4(base_b), B_shift=r4(g["B_win"] - base_b),
                                       edge_change_A=r4((g["win"] - g["A_win"]) - (base - base_a)), edge_change_B=r4((g["win"] - g["B_win"]) - (base - base_b)))

# 6. C3 보유 수익(종가 대 종가)과 평균선
px = pd.DataFrame({n: [m.cross(c) for c in CLOSES[(CLOSES > ns("2026-05-01")) & (CLOSES <= END)]] for n, m in (("SOXX", xx), ("SOXL", sim["L"].m), ("SOXS", sim["S"].m))},
                  index=[str(x.date()) for x, c in zip(sch.index, CLOSES) if ns("2026-05-01") < c <= END])
ref = pd.read_csv(OUT / "results/closes.csv", index_col=0)
R["closes_max_gap"] = float((px / ref[["SOXX", "SOXL", "SOXS"]].reindex(px.index) - 1).abs().max().max())
R["hold"] = {n: {s: r4(px[s][:hi].iloc[-1] / px[s][px.index < lo].iloc[-1] - 1) for s in px} for n, (lo, hi) in WIDE.items()}
R["ma"] = {"SOXX": r4(px.SOXX.iloc[-1]), **{f"SMA{k}": r4(px.SOXX.rolling(k).mean().iloc[-1]) for k in (5, 10, 20, 50)}}
# 7. C3 SOXL판-SOXS판 차이의 날짜 묶음 부트스트랩
R["L_minus_S"] = {}
for name in ("11월 이후", "12월", "12/16~24"):
    lo, hi = WIDE[name]
    dd = [x for x in DAYS if lo <= x <= hi]
    g = d.groupby(["world", "day"]).agg(n=("ok", "size"), k=("ok", "sum"), v=("ret", "sum"))
    S_, L_ = (g.loc[w].reindex(dd).fillna(0).to_numpy() for w in "SL")
    ix = rng.integers(len(dd), size=(10000, len(dd)))
    a, b = S_[ix].sum(1), L_[ix].sum(1)
    with np.errstate(all="ignore"):
        dw, dv = b[:, 1] / b[:, 0] - a[:, 1] / a[:, 0], b[:, 2] / b[:, 0] - a[:, 2] / a[:, 0]
    R["L_minus_S"][name] = dict(win=r4(L_[:, 1].sum() / L_[:, 0].sum() - S_[:, 1].sum() / S_[:, 0].sum()), win_ci=[r4(x) for x in np.nanquantile(dw, [.025, .975])],
                                ret=r4(L_[:, 2].sum() / L_[:, 0].sum() - S_[:, 2].sum() / S_[:, 0].sum()), ret_ci=[r4(x) for x in np.nanquantile(dv, [.025, .975])])
R["seconds"] = round(time.time() - T0, 1)
(OUT / "results/verify/winrate.json").write_bytes((json.dumps(R, ensure_ascii=False, indent=1) + "\n").encode())
print("done", R["seconds"])
