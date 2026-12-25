"""미리 정한 갈아타기 규칙 19개. 정규장 종가에 판정해 그날 20:00 ET 세션부터 새 진입에만 쓴다.

자금: 여섯 지표에 6분의 1씩, 매일 20:00 ET에 비중을 맞춘다. 들고 있던 거래는 원래 규칙대로 끝낸다.
"""
import json
import sys

import numpy as np
import pandas as pd
from numba import njit

import engine as E
from engine import MIN, NEW, ET, RULES, OUT
from winrate import DAYS, START, closes, load, session

sys.path.insert(0, str(E.ROOT))
from gbrc import overfit  # noqa: E402

N = len(DAYS)
MARK = np.array([START[d] for d in DAYS[1:]] + [NEW])       # 각 세션의 끝(다음 세션 시작)
DIX = {d: i for i, d in enumerate(DAYS)}
SPAN = {"7월 이후": "2026-07-01", "10월 이후": "2026-10-01", "11월 이후": "2026-11-01", "12월": "2026-12-01"}
MONTHS = ["2026-07", "2026-08", "2026-09", "2026-10", "2026-11", "2026-12"]


def pieces(d):
    """거래마다 세션별 수익(20:00 ET 평가)."""
    rows = []
    for x in d.itertuples():
        m = E.WORLD[x.world]["SOXS"]
        end = x.exit if x.exit else NEW
        last, a = x.paid, MARK.searchsorted(x.entry, "right")
        k = a
        while k < N and MARK[k] < end:
            p = m.mark(MARK[k])
            rows.append((x.Index, k, p / last - 1))
            last, k = p, k + 1
        rows.append((x.Index, min(k, N - 1), x.sold / last - 1))
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows])


@njit(cache=True)
def run(sleeve, world, day, plan, entry, exit_, head, tail, pday, pret, side, start, nday):
    """side[지표, 세션]: 0 SOXS판, 1 SOXL판, 2 둘 다(반반), -1 쉼. 지표마다 한 번에 한 거래."""
    val = np.ones((6, 2, nday))
    free = np.zeros((6, 2), np.int64)
    n = hit = 0
    tot = 0.0
    for i in range(len(sleeve)):
        s, w, dd = sleeve[i], world[i], day[i]
        if dd < start:
            continue
        k = side[s, dd]
        if k == -1 or (k != 2 and k != w):
            continue
        slot = w if k == 2 else 0
        if plan[i] < free[s, slot]:
            continue
        free[s, slot] = exit_[i]
        n += 1
        r = 1.0
        for j in range(head[i], tail[i]):
            val[s, slot, pday[j]] *= 1 + pret[j]
            r *= 1 + pret[j]
        hit += r > 1
        tot += r - 1
    both = (side == 2).any()
    out = np.zeros(nday)
    for q in range(nday):
        a = 0.0
        for s in range(6):
            a += (val[s, 0, q] + val[s, 1, q]) / 2 if both else val[s, 0, q]
        out[q] = a / 6 - 1
    return out, n, hit, tot


class Book:
    def __init__(self, d):
        d = d.sort_values(["plan", "world"]).reset_index(drop=True)
        self.d = d
        i, k, r = pieces(d)
        self.head, self.tail = i.searchsorted(range(len(d))), i.searchsorted(range(len(d)), "right")
        self.pday, self.pret = k, r
        self.sleeve = d.rule.map({r: j for j, r in enumerate(RULES)}).to_numpy(np.int64)
        self.world = (d.world == "L").to_numpy(np.int64)
        self.day = d.day.map(DIX).to_numpy(np.int64)
        self.plan, self.entry = d.plan.to_numpy(np.int64), d.entry.to_numpy(np.int64)
        self.exit = np.where(d.exit > 0, d.exit, 2**62).astype(np.int64)

    def path(self, side, start=0):
        side = np.asarray(side, np.int64)
        if side.ndim == 1:
            side = np.tile(side, (6, 1))
        return run(self.sleeve, self.world, self.day, self.plan, self.entry, self.exit, self.head, self.tail,
                   self.pday, self.pret, side, start, N)


def finished(d, w):
    """끝난 거래를 끝난 순서로. 같은 분에 끝나면 먼저 산 것, 그다음 지표 이름 순으로 못 박는다."""
    return d[(d.world == w) & (d.exit > 0)].sort_values(["exit", "entry", "rule"])


def rules(book, px):
    """각 세션(행)에 쓸 쪽. 세션 i의 판정은 세션 i-1 정규장 종가까지의 정보만 쓴다."""
    c = px.SOXX
    days = list(px.index)
    prev = [days[days.index(d) - 1] for d in DAYS]
    asof = px.close_ns.loc[prev].to_numpy()
    out, group = {}, {}

    def put(name, side, g):
        out[name], group[name] = np.asarray(side), g

    avg = {f"SMA{n}": c.rolling(n).mean() for n in (5, 10, 20)}
    e = E.OLD["SOXX"]                                       # EMA20은 2025년부터 예열
    cl = E.CLOSES[(E.CLOSES > e.t[0]) & (E.CLOSES <= NEW)]
    ema = pd.Series([E.TAPES["SOXX"].auction_px(x) for x in cl]).ewm(span=20, adjust=False).mean()
    ema.index = pd.DatetimeIndex(cl, tz="UTC").tz_convert(ET).strftime("%Y-%m-%d")
    avg["EMA20"] = ema.reindex(c.index)
    for k, a in avg.items():
        put("SOXX " + k, (c.loc[prev].to_numpy() >= a.loc[prev].to_numpy()).astype(int), "가격")
    d = book.d
    done = {w: finished(d, w) for w in "SL"}

    def trail(q, n, f):
        x = q.exit.to_numpy()
        v = f(q.ret).to_numpy(float)
        res = np.full(N, np.nan)
        for i, t in enumerate(asof):
            k = x.searchsorted(t, "right")
            if k >= n:
                res[i] = v[k - n:k].mean()
        return res

    def pick(s, l):
        return np.where(np.isnan(s) | np.isnan(l), 0, (np.nan_to_num(l) > np.nan_to_num(s)).astype(int))

    for n in (10, 20, 30):
        put(f"승률 {n}건", pick(*(trail(done[w], n, lambda r: r > 0) for w in "SL")), "승률")
    for n in (10, 20, 30):
        put(f"건당 {n}건", pick(*(trail(done[w], n, lambda r: r) for w in "SL")), "건당 수익")
    s, l = book.path(np.zeros(N))[0], book.path(np.ones(N))[0]
    for n in (5, 10, 20):
        # 세션 수익은 20:00 ET 평가라 판정 시각(종가)에는 하루 전 세션까지만 쓴다
        a, b = (pd.Series(np.r_[np.nan, np.nan, np.log1p(v)[:-2]]).rolling(n).sum().to_numpy() for v in (s, l))
        put(f"기간 {n}일", pick(a, b), "기간 수익")
    for n in (5, 10):
        g = []
        for r in RULES:
            a, b = (trail(done[w][done[w].rule == r], n, lambda x: x) for w in "SL")
            g.append(pick(a, b))
        put(f"지표별 {n}건", np.array(g), "지표별")
    for n in (10, 20):
        t = trail(done["S"], n, lambda r: r)
        put(f"쉬기 건당 {n}건", np.where(t <= 0, -1, 0), "쉬기")
    for n in (10, 20):
        put(f"쉬기 SMA{n}", np.where(c.loc[prev].to_numpy() >= avg[f"SMA{n}"].loc[prev].to_numpy(), -1, 0), "쉬기")
    return out, group


def later(side, k=1):
    side = np.atleast_2d(side)
    return np.squeeze(np.concatenate([np.repeat(side[:, :1], k, 1), side[:, :-k]], 1))


def weekly(side):
    """금요일(주 마지막 거래일) 종가에 정한 쪽을 다음 주 내내 쓴다."""
    side = np.atleast_2d(side).copy()
    p = pd.to_datetime(DAYS).to_period("W-FRI")
    first = np.r_[True, p[1:] != p[:-1]]
    hold = np.maximum.accumulate(np.where(first, np.arange(N), 0))
    return np.squeeze(side[:, hold])


def cum(r, a):
    return float(np.prod(1 + r[a:]) - 1)


def dd(r):
    v = np.r_[1.0, np.cumprod(1 + r)]
    return float((v / np.maximum.accumulate(v) - 1).min())


AT = {k: next(i for i, x in enumerate(DAYS) if x >= v) for k, v in SPAN.items()}
BASIS = {"SOXS판만(지금)": np.zeros(N), "SOXL판만": np.ones(N), "반반": np.full(N, 2)}


def score(book, side, group):
    """규칙마다 네 창 성적과 합격 기준 일곱 개. 창마다 그 창 안에서 새로 들어간 거래만 센다."""
    at, basis = AT, BASIS
    rows, daily = [], {}
    for name, s in {**basis, **side}.items():
        row = dict(rule=name, group=group.get(name, "기준"))
        for tag, z in (("", s), ("늦춤 ", later(s)), ("주1회 ", weekly(s))):
            for k, a in at.items():
                r, n, hit, tot = book.path(z, a)
                row[tag + k] = cum(r, a)
                if not tag:
                    row[k + " 건수"], row[k + " 승률"], row[k + " 건당"] = n, hit / max(n, 1), tot / max(n, 1)
                    row[k + " 낙폭"] = dd(r[a:])
                if k == "7월 이후":
                    daily[tag + name] = r
        z = np.atleast_2d(s)
        row["바꾼 횟수"] = float((np.diff(z, axis=1) != 0).sum() / len(z))
        row["SOXL 쪽 비율"] = float((z == 1).mean())
        row["지금"] = "/".join(str(int(v)) for v in z[:, -1])
        rows.append(row)
    t = pd.DataFrame(rows).set_index("rule")
    ref = t.loc["SOXS판만(지금)"]
    rng = np.random.default_rng(24)
    week = pd.to_datetime(DAYS).to_period("W-FRI")
    a7, a11 = at["7월 이후"], at["11월 이후"]
    base11 = book.path(basis["SOXS판만(지금)"], a11)[0][a11:]
    w11 = np.asarray(week[a11:].astype(str))
    for name, s in side.items():
        z = np.atleast_2d(s)
        sims = []
        for _ in range(2000):
            y = np.empty_like(z)
            for g in range(len(z)):
                cut = np.r_[0, np.flatnonzero(np.diff(z[g])) + 1, N]
                run_ = [z[g, i:j] for i, j in zip(cut, cut[1:])]
                kinds = {}
                for q in run_:
                    kinds.setdefault(q[0], []).append(len(q))
                order = [q[0] for q in run_]
                perm = {k: list(rng.permutation(v)) for k, v in kinds.items()}
                y[g] = np.roll(np.concatenate([np.full(perm[k].pop(), k) for k in order]), rng.integers(N))
            sims.append(cum(book.path(np.squeeze(y))[0], 0))
        t.loc[name, "무작위 p"] = np.mean(np.array(sims) >= t.loc[name, "7월 이후"])
        r = book.path(s, a11)[0][a11:]
        left = [np.prod(1 + r[w11 != w]) - np.prod(1 + base11[w11 != w]) for w in np.unique(w11)]
        t.loc[name, "한 주 뺀 최소 차이"] = min(left)
        mate = [k for k in side if group[k] == group[name] and k != name]
        t.loc[name, "이웃"] = np.mean([t.loc[k, "11월 이후"] > ref["11월 이후"] for k in mate])
    g = t.loc[list(side)]
    gate = pd.DataFrame({
        "①": g["7월 이후"] > ref["7월 이후"], "②": g["11월 이후"] > ref["11월 이후"], "③": g["12월"] > ref["12월"],
        "④": g["무작위 p"] <= 0.10, "⑤": g["한 주 뺀 최소 차이"] > 0, "⑥": g["늦춤 11월 이후"] > ref["11월 이후"],
        "⑦": g["이웃"] > 0.5})
    return t.join(gate).assign(통과=gate.sum(axis=1)), gate, daily


def main(case="lag1"):
    book, px = Book(load(case)), closes()
    side, group = rules(book, px)
    at, basis = AT, BASIS
    t, gate, daily = score(book, side, group)
    if case != "lag1":
        t.to_csv(OUT / f"results/switch_{case}.csv", float_format="%.6g", lineterminator="\n")
        return print(t[["7월 이후", "11월 이후", "12월", "11월 이후 낙폭", "통과"]].round(3).to_string())
    t.to_csv(OUT / "results/switch.csv", float_format="%.6g", lineterminator="\n")
    pd.DataFrame(daily, index=DAYS).to_csv(OUT / "results/switch_daily.csv", float_format="%.8g", lineterminator="\n")
    pd.DataFrame({k: v for k, v in side.items() if np.ndim(v) == 1}, index=DAYS).to_csv(
        OUT / "results/switch_side.csv", lineterminator="\n")
    # 이동 선발: 직전 두 달 1위를 다음 한 달
    m = np.array([x[:7] for x in DAYS])
    walk, picks = {}, {}
    names = list(side)
    for how, pool in (("19개", names), ("19개+지금", names + ["SOXS판만(지금)"])):
        z = np.zeros((6, N), int)
        for i in range(3, 6):
            tr = (m == MONTHS[i - 2]) | (m == MONTHS[i - 1])
            best = max(pool, key=lambda k: np.prod(1 + daily[k][tr]))
            z[:, m == MONTHS[i]] = np.atleast_2d({**basis, **side}[best])[:, m == MONTHS[i]]
            picks[f"{how} {MONTHS[i]}"] = best
        walk[how] = {k: cum(book.path(z, at[k])[0], at[k]) for k in ("10월 이후", "11월 이후", "12월")}
    panel = pd.DataFrame(daily)
    info = dict(walk=walk, picks=picks,
                overfit19=overfit.report_line(panel[names], chosen=int(np.argmax((1 + panel[names]).prod())), generation=24),
                overfit57=overfit.report_line(panel[[c for c in panel if c.split(" ", 1)[-1] in names or c in names]],
                                              chosen=0, generation=24))
    (OUT / "results/switch.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=1) + "\n").encode())
    pc = ["7월 이후", "10월 이후", "11월 이후", "12월", "11월 이후 낙폭", "11월 이후 승률", "12월 승률", "늦춤 11월 이후",
          "주1회 7월 이후", "주1회 11월 이후", "주1회 12월", "무작위 p", "한 주 뺀 최소 차이", "바꾼 횟수", "SOXL 쪽 비율", "통과", "지금"]
    print(t[pc].round(3).to_string())
    print(gate.replace({True: "o", False: "."}).to_string())
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
