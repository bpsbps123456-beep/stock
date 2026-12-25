"""결과를 본 뒤 더한 확인: 다음 세션(12/28)의 규칙별 쪽, SOXX 전환이 며칠 갔나, SOXL을 지표 없이 들었을 때, 쉬기 규칙의 이웃 값."""
import json

import numpy as np
import pandas as pd

import engine as E
import switch as S
from engine import NEW, OUT, RULES
from winrate import DAYS, START, closes, load

N = len(DAYS)


def runs(px):
    c = px.SOXX
    rows = []
    for name, a in (("SMA10", c.rolling(10).mean()), ("SMA20", c.rolling(20).mean())):
        up = (c >= a)[c.index >= "2026-06-30"]
        i = 0
        ix = list(up.index)
        while i < len(ix):
            j = i
            while j + 1 < len(ix) and up.iloc[j + 1] == up.iloc[i]:
                j += 1
            rows.append(dict(line=name, side="위" if up.iloc[i] else "아래", first=ix[i], last=ix[j], days=j - i + 1,
                             soxx=c[ix[min(j + 1, len(ix) - 1)]] / c[ix[i]] - 1, open=j == len(ix) - 1))
            i = j + 1
    return pd.DataFrame(rows)


def rest(book, n, cut=0.0, kind="ret", lag=0):
    """SOXS판 최근 n건 평균(또는 승률)이 기준 이하면 쉼."""
    px = closes()
    days = list(px.index)
    asof = px.close_ns.loc[[days[days.index(d) - 1] for d in DAYS]].to_numpy()
    q = S.finished(book.d, "S")
    x, v = q.exit.to_numpy(), (q.ret if kind == "ret" else (q.ret > 0)).to_numpy(float)
    z = np.zeros(N, int)
    for i, t in enumerate(asof):
        k = x.searchsorted(t, "right")
        z[i] = -1 if k >= n and v[k - n:k].mean() <= cut else 0
    return S.later(z, lag) if lag else z


def main():
    d, px = load(), closes()
    book = S.Book(d)
    side, _ = S.rules(book, px)
    at = S.AT
    # 다음 세션(12/28)의 쪽을 정하는 12/24 종가 기준 값
    nxt = {}
    c = px.SOXX
    for n in (5, 10, 20):
        nxt[f"SOXX SMA{n}"] = [round(float(c.iloc[-1]), 2), round(float(c.rolling(n).mean().iloc[-1]), 2)]
    for w in "SL":
        q = S.finished(d, w)
        q = q[q.exit <= px.close_ns.iloc[-1]]
        for n in (10, 20, 30):
            nxt[f"{w} 최근 {n}건 승률·평균"] = [round(float((q.ret.tail(n) > 0).mean()), 3), round(float(q.ret.tail(n).mean()), 5)]
        for r in RULES:
            z = q[q.rule == r].ret
            nxt[f"{w} {r} 최근 5·10건 평균"] = [round(float(z.tail(5).mean()), 4), round(float(z.tail(10).mean()), 4)]
    print(json.dumps(nxt, ensure_ascii=False, indent=0))
    r = runs(px)
    print(r.round(3).to_string())
    r.to_csv(OUT / "results/flips.csv", index=False, float_format="%.6g", lineterminator="\n")
    # SOXL을 지표 없이 24시간 들기(그 세션 시작 20:00 ET ~ 다음 20:00 ET). 자금 전부
    m = E.TAPES["SOXL"]
    edge = np.r_[[START[x] for x in DAYS], NEW]
    hold = m.mark(edge[1:]) / m.mark(edge[:-1]) - 1
    s0 = book.path(np.zeros(N))[0]
    rows = []
    for name, z in side.items():
        if np.ndim(z) > 1 or name.startswith("쉬기"):
            continue
        flat = np.where(z == 1, -1, 0)
        mix = book.path(flat)[0] + np.where(z == 1, hold, 0)
        rows.append(dict(rule=name, **{k: S.cum(mix, a) for k, a in at.items()}, 낙폭11=S.dd(mix[at["11월 이후"]:])))
    rows.append(dict(rule="SOXL 보유만", **{k: S.cum(hold, a) for k, a in at.items()}, 낙폭11=S.dd(hold[at["11월 이후"]:])))
    rows.append(dict(rule="지금", **{k: S.cum(s0, a) for k, a in at.items()}, 낙폭11=S.dd(s0[at["11월 이후"]:])))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "results/extra_hold.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(t.round(3).to_string())
    rows = []
    for kind, cuts in (("ret", (-0.005, 0.0, 0.005)), ("win", (0.4, 0.45, 0.5, 0.55))):
        for n in (5, 8, 10, 12, 15, 20, 30):
            for cut in cuts:
                for lag in (0, 1):
                    z = rest(book, n, cut, kind, lag)
                    rows.append(dict(kind=kind, n=n, cut=cut, lag=lag, rest=(z == -1).mean(),
                                     **{k: S.cum(book.path(z, a)[0], a) for k, a in at.items()},
                                     dd11=S.dd(book.path(z, at["11월 이후"])[0][at["11월 이후"]:])))
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "results/extra_rest.csv", index=False, float_format="%.6g", lineterminator="\n")
    print(g.round(3).to_string())
    b = {k: S.cum(book.path(np.zeros(N), a)[0], a) for k, a in at.items()}
    for kind in ("ret", "win"):
        for lag in (0, 1):
            q = g[(g.kind == kind) & (g.lag == lag)]
            print(kind, lag, {k: f"{(q[k] > b[k]).sum()}/{len(q)} 중앙 {q[k].median():.3f} (지금 {b[k]:.3f})" for k in at})
    z = side["쉬기 건당 10건"]
    print("쉰 세션", [x for x, k in zip(DAYS, z) if k == -1])
    q = book.d[(book.d.world == "S")]
    off = q[q.day.isin([x for x, k in zip(DAYS, z) if k == -1])]
    for a, b2 in (("2026-07-01", "2026-09-30"), ("2026-10-01", "2026-10-31"), ("2026-11-01", "2026-11-30"), ("2026-12-01", "2026-12-24")):
        y = off[(off.day >= a) & (off.day <= b2)]
        k = q[(q.day >= a) & (q.day <= b2) & ~q.index.isin(off.index)]
        print(a[:7], "쉰 거래", len(y), round((y.ret > 0).mean(), 3), round(y.ret.mean(), 4), "남긴 거래", len(k), round((k.ret > 0).mean(), 3), round(k.ret.mean(), 4))


if __name__ == "__main__":
    main()
