"""승률 변화로 SOXS판·SOXL판 비중을 옮기는 222칸(BRIEF.md). 거래와 분봉은 24세대 것을 그대로 쓴다.

사용: py -B study.py [lag1|shown]   (results/grid*.csv, family*.csv, study*.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
FLOW = OUT.parent / "soxs_flow_20261225"
sys.path.insert(0, str(FLOW / "code"))
import engine as E  # noqa: E402
import switch as S  # noqa: E402
from engine import NEW, RULES  # noqa: E402
from winrate import DAYS, START, closes, load  # noqa: E402

N = len(DAYS)
EDGE = np.array([START[d] for d in DAYS] + [NEW])
AT = {"7월 이후": 0, "11월 이후": S.AT["11월 이후"], "12월": S.AT["12월"]}
MODES = ("A일", "A즉", "B일", "B즉", "C", "D")
WEEK = pd.to_datetime(DAYS).to_period("W-FRI").astype(str).to_numpy()
MONTH = np.array([d[:7] for d in DAYS])


# ── 신호: 끝난 거래의 순서에서 w(SOXS 쪽 비중)를 만든다. w[k] = k번째 사건까지 본 값 ──
def last_mean(ok, n):
    c = np.r_[0.0, np.cumsum(ok)]
    out = np.full(len(ok) + 1, np.nan)
    out[n:] = (c[n:] - c[:-n]) / n
    return out


def decay(ok, h):
    out, a, b, q = np.full(len(ok) + 1, np.nan), 0.0, 0.0, 0.5 ** (1 / h)
    for i, v in enumerate(ok):
        a, b = a * q + v, b * q + 1
        if i + 1 >= 2 * h:
            out[i + 1] = a / b
    return out


def level(p, c):
    return np.where(np.isnan(p) | (p > c + 1e-9), 1.0, 0.0)


def turn(p, d):
    out, side, top = np.ones(len(p)), 1, None
    for i, v in enumerate(p):
        if np.isnan(v):
            continue
        if top is None:
            top = v
        top = max(top, v) if side else min(top, v)
        if side and v <= top - d + 1e-9:
            side, top = 0, v
        elif not side and v >= top + d - 1e-9:
            side, top = 1, v
        out[i] = side
    return out


def change(p, d, back=10):
    out, side = np.ones(len(p)), 1
    for i in range(back, len(p)):
        g = p[i] - p[i - back]
        if g <= -d + 1e-9:
            side = 0
        elif g >= d - 1e-9:
            side = 1
        out[i] = side
    return out


def signals(d):
    """{이름: (무리, [지표별 (사건 시각, w)])}. 여섯 지표가 같은 신호를 쓰면 한 벌만 둔다."""
    s, l = S.finished(d, "S"), S.finished(d, "L")
    both = pd.concat([s, l]).sort_values(["exit", "entry", "rule", "world"])
    ts, ok = s.exit.to_numpy(), (s.ret > 0).to_numpy(float)
    out = {}

    def put(fam, name, t, w):
        out[f"{fam} {name}"] = (fam, [(t, w)])

    p = {n: last_mean(ok, n) for n in (5, 10, 20, 30, 40, 60)}
    for n in (10, 20, 30):
        for c in (.40, .45, .50):
            put("F1", f"{n}건 {c:.0%}", ts, level(p[n], c))
    for n in (10, 20, 30):
        put("F2", f"{n}건", ts, np.nan_to_num(np.clip((p[n] - .35) / .30, 0, 1), nan=1.0))
    ins, inl = (both.world == "S").to_numpy(), (both.world == "L").to_numpy()
    ks, kl = np.r_[0, np.cumsum(ins)], np.r_[0, np.cumsum(inl)]
    ql = (l.ret > 0).to_numpy(float)
    for n in (10, 20, 30):
        w = np.clip(.5 + 2.5 * (p[n][ks] - last_mean(ql, n)[kl]), 0, 1)
        put("F3", f"{n}건", both.exit.to_numpy(), np.nan_to_num(w, nan=1.0))
    for a, b in ((5, 20), (10, 30), (10, 40), (20, 60)):
        put("F4", f"{a}·{b}건", ts, np.where(p[a] < p[b] - 1e-9, 0.0, 1.0))
    for n in (10, 20):
        for g in (.15, .20, .25):
            put("F5", f"{n}건 {g:.0%}p", ts, turn(p[n], g))
    for g in (.10, .20, .30):
        put("F6", f"{g:.0%}p", ts, change(p[10], g))
    for h in (5, 10, 20):
        for c in (.45, .50):
            put("F7", f"반감 {h}건 {c:.0%}", ts, level(decay(ok, h), c))
    for h in (3, 5, 8):
        rows = [s[s.rule == r] for r in RULES]
        out[f"F8 반감 {h}건"] = ("F8", [(q.exit.to_numpy(), level(decay((q.ret > 0).to_numpy(float), h), .45)) for q in rows])
    return out


@njit(cache=True)
def run(sleeve, world, day, plan, exit_, head, tail, pday, pret, size, start, nday, cost):
    """지표마다 한도 1. 새 거래는 목표 비중과 '반대 판이 쓰고 남은 몫' 중 작은 쪽만 산다."""
    val = np.ones((6, nday))
    until, used = np.zeros((6, 2), np.int64), np.zeros((6, 2))
    carry = np.zeros((6, nday))
    n = 0
    for i in range(len(sleeve)):
        s, w = sleeve[i], world[i]
        if day[i] < start or plan[i] < until[s, w]:
            continue
        other = used[s, 1 - w] if plan[i] < until[s, 1 - w] else 0.0
        z = min(size[i], 1.0 - other)
        if z <= 1e-9:
            continue
        until[s, w], used[s, w] = exit_[i], z
        n += 1
        for j in range(head[i], tail[i]):
            g = pret[j] - cost * (j == head[i]) - cost * (j == tail[i] - 1)
            val[s, pday[j]] *= 1 + z * g
            if pday[j] > day[i]:
                carry[s, pday[j]] = max(carry[s, pday[j]], z)
    out = np.zeros(nday)
    for q in range(nday):
        out[q] = val[:, q].mean() - 1
    return out, carry, n


class Lab:
    def __init__(self, case):
        self.d = load(case)
        self.b = b = S.Book(self.d)
        self.px = px = closes()
        days = list(px.index)
        self.asof = px.close_ns.loc[[days[days.index(x) - 1] for x in DAYS]].to_numpy()
        self.hold = {s: E.TAPES[s].mark(EDGE[1:]) / E.TAPES[s].mark(EDGE[:-1]) - 1 for s in ("SOXS", "SOXL")}
        self.sig = signals(self.d)

    def look(self, sig, t, lag=0):
        """시각 t(배열)마다 지표별 w. lag는 사건 몇 개 앞의 값을 쓸지."""
        rows = [w[np.maximum(x.searchsorted(t, "right") - lag, 0)] for x, w in sig]
        return np.array(rows * 6 if len(rows) == 1 else rows)

    def weights(self, sig, mode, perm=None, lag=0):
        """(지표 × 세션) 비중과 거래마다의 비중. perm은 세션을 바꿔치기하는 무작위 대조."""
        b, ix = self.b, np.arange(N) if perm is None else perm
        if mode in ("A즉", "B즉"):
            t = b.plan if perm is None else EDGE[ix[b.day]] + (b.plan - EDGE[b.day])
            return None, self.look(sig, t, lag)[b.sleeve, np.arange(len(t))]
        W = self.look(sig, self.asof)[:, ix]
        if lag:
            W = S.later(W, lag)
        return W, W[b.sleeve, b.day]

    def path(self, W, w, mode, a=0, cost=0.0):
        b = self.b
        if mode == "D":
            m = W.mean(0)
            r = m * self.hold["SOXS"] + (1 - m) * self.hold["SOXL"]
            if cost:
                r = r - cost * 2 * np.abs(np.diff(m, prepend=m[0]))
            return np.where(np.arange(N) >= a, r, 0.0)
        size = np.where(b.world == 0, w, 1 - w if mode[0] == "A" else 0.0)
        r, carry, _ = run(b.sleeve, b.world, b.day, b.plan, b.exit, b.head, b.tail, b.pday, b.pret, size, a, N, cost)
        if mode == "C":
            h = np.minimum(1 - W, 1 - carry)
            h[:, :a] = 0
            m = h.mean(0)
            r = r + m * self.hold["SOXL"] - cost * np.abs(np.diff(m, prepend=0.0))
        return r

    def cell(self, sig, mode, a=0, perm=None, lag=0, cost=0.0):
        return self.path(*self.weights(sig, mode, perm, lag), mode, a, cost)


cum = lambda r, a=0: float(np.prod(1 + r[a:]) - 1)  # noqa: E731


def shuffles(n, rng):
    """세션을 평균 10일 토막으로 잘라 순서를 섞는다."""
    out = []
    for _ in range(n):
        cut = np.r_[0, np.sort(rng.choice(np.arange(1, N), N // 10, replace=False)), N]
        parts = [np.arange(i, j) for i, j in zip(cut, cut[1:])]
        rng.shuffle(parts)
        out.append(np.roll(np.concatenate(parts), rng.integers(N)))
    return out


def main(case="lag1"):
    lab = Lab(case)
    tag = "" if case == "lag1" else "_" + case
    keep = np.ones((6, N))
    base = {k: lab.path(keep, np.ones(len(lab.b.plan)), "B일", a) for k, a in AT.items()}
    zero = lab.path(0 * keep, np.zeros(len(lab.b.plan)), "A일", 0)
    assert np.allclose(base["7월 이후"], lab.b.path(np.zeros(N))[0]) and np.allclose(zero, lab.b.path(np.ones(N))[0])
    if case == "lag1":                                      # 24세대 '20건 45%'와 같은 숫자가 나와야 한다
        old = pd.read_csv(FLOW / "results/threshold.csv", index_col=0)
        for k, a in AT.items():
            for kind, mode in (("뒤집기", "A일"), ("쉬기", "B일")):
                assert abs(cum(lab.cell(lab.sig["F1 20건 45%"][1], mode, a), a) - old.loc[f"{kind} 20건 45%", k]) < 2e-6
    rows, daily = [], {}
    for name, (fam, sig) in lab.sig.items():
        for mode in MODES:
            r = {k: lab.cell(sig, mode, a) for k, a in AT.items()}
            daily[f"{mode} {name}"] = r["7월 이후"]
            W = lab.weights(sig, "A일")[0].mean(0)
            rows.append(dict(cell=f"{mode} {name}", family=fam, mode=mode, **{k: cum(r[k], a) for k, a in AT.items()},
                             늦춤=cum(lab.cell(sig, mode, AT["11월 이후"], lag=1), AT["11월 이후"]),
                             낙폭11=S.dd(r["11월 이후"][AT["11월 이후"]:]), 이동합=float(np.abs(np.diff(W)).sum()), SOXL몫=float(1 - W.mean())))
    g = pd.DataFrame(rows).set_index("cell")
    g.to_csv(OUT / f"results/grid{tag}.csv", float_format="%.6g", lineterminator="\n")
    pd.DataFrame(daily, index=DAYS).to_csv(OUT / f"results/daily{tag}.csv", float_format="%.7g", lineterminator="\n")
    # 무리 평균
    rng = np.random.default_rng(25)
    perms = shuffles(1000, rng)
    turns = [np.roll(np.arange(N), k) for k in range(N)]    # 토막을 그대로 두고 통째로 밀기(더 엄한 대조)
    fams = {f: [s for (q, s) in lab.sig.values() if q == f] for f in sorted({q for q, _ in lab.sig.values()})}
    b0 = {k: cum(v, AT[k]) for k, v in base.items()}
    a11 = AT["11월 이후"]
    frows, fdaily = [], {}
    for f, sigs in fams.items():
        for mode in MODES:
            mean = lambda a, **kw: np.mean([lab.cell(s, mode, a, **kw) for s in sigs], 0)  # noqa: E731
            r = {k: mean(a) for k, a in AT.items()}
            fdaily[f"{mode} {f}"] = r["7월 이후"]
            sims = np.array([cum(mean(0, perm=q)) for q in perms])
            turned = np.array([cum(mean(0, perm=q)) for q in turns])
            x, y = r["11월 이후"], base["11월 이후"]
            loo = min(cum(x[(WEEK != w)], a11 - (WEEK[:a11] == w).sum()) - cum(y[(WEEK != w)], a11 - (WEEK[:a11] == w).sum())
                      for w in set(WEEK[a11:]))
            q = g[(g.family == f) & (g["mode"] == mode)]
            frows.append(dict(mode=mode, family=f, cells=len(sigs), **{k: cum(r[k], a) for k, a in AT.items()},
                              낙폭11=S.dd(x[a11:]), 늦춤=cum(mean(a11, lag=1), a11), 한주뺀차이=loo,
                              p=float((sims >= cum(r["7월 이후"]) - 1e-12).mean()), 무작위중앙=float(np.median(sims)),
                              p통째=float((turned >= cum(r["7월 이후"]) - 1e-12).mean()),
                              안쪽통과=float((q["11월 이후"] > b0["11월 이후"]).mean()),
                              편도10=cum(mean(a11, cost=.001), a11), 편도25=cum(mean(a11, cost=.0025), a11)))
    t = pd.DataFrame(frows).set_index(["mode", "family"])
    gate = pd.DataFrame({"①": t["7월 이후"] > b0["7월 이후"], "②": t["11월 이후"] > b0["11월 이후"], "③": t["12월"] > b0["12월"],
                         "④": t.p <= .10, "⑤": t.한주뺀차이 > 0, "⑥": t.늦춤 > b0["11월 이후"], "⑦": t.안쪽통과 > .5})
    t = t.join(gate).assign(통과=gate.sum(axis=1))
    t.to_csv(OUT / f"results/family{tag}.csv", float_format="%.6g", lineterminator="\n")
    pd.DataFrame(fdaily, index=DAYS).to_csv(OUT / f"results/family_daily{tag}.csv", float_format="%.7g", lineterminator="\n")
    # 가격 신호 대조, 보유
    c = lab.px.SOXX
    days = list(c.index)
    prev = [days[days.index(d) - 1] for d in DAYS]
    price = {}
    for n in (5, 10, 20):
        up = (c.loc[prev].to_numpy() >= c.rolling(n).mean().loc[prev].to_numpy())
        W = np.tile(1.0 - up, (6, 1))
        for mode in ("A일", "B일", "C", "D"):
            price[f"{mode} SOXX {n}일선"] = {k: cum(lab.path(W, W[lab.b.sleeve, lab.b.day], mode, a), a) for k, a in AT.items()}
    ref = {"지금(SOXS판만)": b0, "SOXL판만": {k: cum(lab.path(0 * keep, np.zeros(len(lab.b.plan)), "A일", a), a) for k, a in AT.items()},
           **{f"{s} 보유": {k: cum(lab.hold[s], a) for k, a in AT.items()} for s in lab.hold},
           "반반(두 판 절반씩)": {k: cum((base[k] + lab.path(0 * keep, np.zeros(len(lab.b.plan)), "A일", a)) / 2, a) for k, a in AT.items()},
           "매일 반반 보유": {k: cum((lab.hold["SOXS"] + lab.hold["SOXL"]) / 2, a) for k, a in AT.items()}}
    # 앞에서 고르고 뒤에서 확인
    D = pd.DataFrame(daily).to_numpy()
    names = list(daily)
    first = np.arange(N) < a11
    pick = {}
    for m in ("전체", *MODES):
        ix = [i for i, k in enumerate(names) if m == "전체" or k.startswith(m + " ")]
        best = ix[int(np.argmax(np.prod(1 + D[first][:, ix], 0)))]
        mode, sig = names[best].split(" ", 1)
        pick[m] = dict(cell=names[best], 앞=cum(D[first][:, best]), 뒤=cum(lab.cell(lab.sig[sig][1], mode, a11), a11),
                       십이월=cum(lab.cell(lab.sig[sig][1], mode, AT["12월"]), AT["12월"]))
    now = base["7월 이후"]
    pool = np.c_[D, now]
    walk = {}
    for how, key, back in (("매달 직전 두 달", MONTH, 2), ("매주 직전 4주", WEEK, 4), ("매주 직전 8주", WEEK, 8)):
        u = list(dict.fromkeys(key))
        r, who = now.copy(), []
        for i in range(back, len(u)):
            tr = np.flatnonzero(np.isin(key, u[i - back:i]))[:-1]      # 정규장 종가에 정하므로 20:00 ET에 끝나는 그날 수익은 아직 모른다
            v = np.prod(1 + pool[tr], 0)
            j = np.flatnonzero(v >= v.max() * (1 - 1e-5))      # 고르는 기간에 똑같았던 칸이 여럿이면 평균한다
            r[key == u[i]] = pool[key == u[i]][:, j].mean(1)
            who.append((names + ["지금"])[int(j[0])])
        walk[how] = dict({k: cum(r, a) for k, a in AT.items()}, 바뀐수=len(set(who)), 마지막=who[-3:])
    # 가장 큰 토막 빼기
    drop = {}
    for f, sigs in fams.items():
        W = np.mean([lab.weights(s, "A일")[0] for s in sigs], 0).mean(0)
        on = np.flatnonzero(W < .5)
        parts = np.split(on, np.flatnonzero(np.diff(on) > 3) + 1) if len(on) else []
        fd, z = fdaily["A일 " + f], []
        for p in parts:
            p = np.arange(p[0], p[-1] + 1)
            z.append((float(np.prod(1 + fd[p]) / np.prod(1 + now[p]) - 1), DAYS[p[0]], DAYS[p[-1]], len(p), cum(fd[p]), cum(now[p])))
        drop[f] = sorted(z, reverse=True)
    # 자주 바꾸기: 즉시 대 하루 한 번, 이동합과 수익의 순위 상관
    pair = {k: [int((g.loc[[f"{x}즉 {n}" for n in lab.sig], k].to_numpy() > g.loc[[f"{x}일 {n}" for n in lab.sig], k].to_numpy()).sum())
                for x in "AB"] for k in AT}
    corr = {m: {k: float(g[g["mode"] == m][["이동합", k]].corr("spearman").iloc[0, 1]) for k in AT} for m in MODES}

    def partial(m, k):
        """SOXL 몫을 고정한 이동합과 수익의 순위 상관(많이 옮긴 신호는 SOXL 쪽에 있던 날도 많다)."""
        x = g[g["mode"] == m][["이동합", k, "SOXL몫"]].corr("spearman").to_numpy()
        return float((x[0, 1] - x[0, 2] * x[1, 2]) / np.sqrt((1 - x[0, 2] ** 2) * (1 - x[1, 2] ** 2)))
    part = {m: {k: partial(m, k) for k in AT} for m in MODES}
    pbo_ret = {k: S.overfit.cscv_pbo(pd.DataFrame(v).to_numpy(), metric="return")["pbo"] for k, v in (("222칸", daily), ("무리", fdaily))}
    spread = {str(c): cum(lab.path(keep, np.ones(len(lab.b.plan)), "B일", a11, c), a11) for c in (.001, .0025)}
    beat = {m: {k: int((g[g["mode"] == m][k] > b0[k]).sum()) for k in AT} for m in MODES}
    top = int(np.argmax(np.prod(1 + D, 0)))
    info = dict(ref=ref, price=price, pick=pick, walk=walk, drop=drop, 즉시가나은칸_AB=pair, 이동합상관=corr, 이동합상관_SOXL몫고정=part, 수익기준PBO=pbo_ret, 지금방식스프레드_11월=spread, 지금보다높은칸_37중=beat,
                top=names[top], overfit222=S.overfit.report_line(pd.DataFrame(daily), chosen=top, generation=25),
                overfit_family=S.overfit.report_line(pd.DataFrame(fdaily), chosen=int(np.argmax(np.prod(1 + pd.DataFrame(fdaily).to_numpy(), 0))), generation=25))
    (OUT / f"results/study{tag}.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=1) + "\n").encode())
    print(t.drop(columns=["무작위중앙"]).round(3).replace({True: "o", False: "."}).to_string())
    print(json.dumps({k: v for k, v in info.items()}, ensure_ascii=False, indent=0)[:9000])


if __name__ == "__main__":
    main(*sys.argv[1:2])
