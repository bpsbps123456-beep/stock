"""사후 추가(검증자가 결과를 본 뒤 제안): SOXS판 최근 승률이 문턱 이하인 동안 SOXL판으로 뒤집기 / 쉬기.

24칸 = 최근 10·20·30건 × 문턱 35·40·45·50% × 뒤집기·쉬기. 채점은 사전 규칙 19개와 같은 switch.score다.
사용: py -B threshold.py [lag1|shown]   (results/threshold*.csv, results/threshold*.json)
"""
import json
import sys

import numpy as np
import pandas as pd

import switch as S
from engine import OUT
from winrate import DAYS, closes, load

N = len(DAYS)


def low(book, px, n, cut):
    """세션마다: 직전 정규장 종가까지 끝난 SOXS판 최근 n건 승률이 cut 이하인가."""
    days = list(px.index)
    asof = px.close_ns.loc[[days[days.index(d) - 1] for d in DAYS]].to_numpy()
    q = S.finished(book.d, "S")
    x, ok = q.exit.to_numpy(), (q.ret > 0).to_numpy(float)
    at = x.searchsorted(asof, "right")
    return np.array([k >= n and ok[k - n:k].mean() <= cut + 1e-9 for k in at])


def grid(book, px):
    side, group = {}, {}
    for kind, alt in (("뒤집기", 1), ("쉬기", -1)):
        for n in (10, 20, 30):
            for cut in (.35, .40, .45, .50):
                k = f"{kind} {n}건 {cut:.0%}"
                side[k], group[k] = np.where(low(book, px, n, cut), alt, 0), kind
    return side, group


def pairs(book, side):
    """같은 신호로 뒤집기와 쉬기를 짝지어 비교한다."""
    rows = []
    for name, z in side.items():
        flip, rest = np.where(z == -1, 1, z), np.where(z == 1, -1, z)
        row = dict(signal=name)
        for k, a in S.AT.items():
            row[k + " 뒤집기"], row[k + " 쉬기"] = S.cum(book.path(flip, a)[0], a), S.cum(book.path(rest, a)[0], a)
        a, b = S.AT["11월 이후"], DAYS.index("2026-12-15") + 1
        for how, y in (("뒤집기", flip), ("쉬기", rest)):
            row["11/2~12/15 " + how] = float(np.prod(1 + book.path(y, a)[0][a:b]) - 1)
        rows.append(row)
    return pd.DataFrame(rows).set_index("signal")


def spans(z, book):
    """문턱 아래였던 토막마다 두 판의 성적(사흘 이내로 끊긴 것은 한 토막)."""
    on = np.flatnonzero(z)
    cut = np.split(on, np.flatnonzero(np.diff(on) > 3) + 1) if len(on) else []
    s, l = (book.path(np.full(N, w))[0] for w in (0, 1))
    return [dict(first=DAYS[c[0]], last=DAYS[c[-1]], days=len(c), S=float(np.prod(1 + s[c]) - 1), L=float(np.prod(1 + l[c]) - 1)) for c in cut]


def main(case="lag1"):
    book, px = S.Book(load(case)), closes()
    tag = "" if case == "lag1" else "_" + case
    side, group = grid(book, px)
    t, gate, daily = S.score(book, side, group)
    t.to_csv(OUT / f"results/threshold{tag}.csv", float_format="%.6g", lineterminator="\n")
    print(t[["7월 이후", "11월 이후", "12월", "11월 이후 낙폭", "늦춤 11월 이후", "주1회 11월 이후", "무작위 p", "한 주 뺀 최소 차이",
             "바꾼 횟수", "SOXL 쪽 비율", "통과", "지금"]].round(3).to_string())
    print(gate.replace({True: "o", False: "."}).to_string())
    old, _ = S.rules(book, px)
    p = pairs(book, {k: v for k, v in old.items() if not k.startswith("쉬기 SMA")})
    p.to_csv(OUT / f"results/pairs{tag}.csv", float_format="%.6g", lineterminator="\n")
    win = {k: [int((p[k + " 뒤집기"] > p[k + " 쉬기"] + 1e-9).sum()), int((p[k + " 쉬기"] > p[k + " 뒤집기"] + 1e-9).sum()), len(p)]
           for k in [*S.AT, "11/2~12/15"]}
    print("짝 비교 [뒤집기 나음, 쉬기 나음, 전체]", win)
    names = list(side)
    f = pd.DataFrame(daily)[names]
    olds = {k: book.path(v)[0] for k, v in old.items()}
    both = pd.concat([f, pd.DataFrame(olds)], axis=1)
    top = max(names, key=lambda k: t.loc[k, "7월 이후"])
    info = dict(pairs=win, top=top, overfit24=S.overfit.report_line(f, chosen=names.index(top), generation=24),
                overfit43=S.overfit.report_line(both, chosen=names.index(top), generation=24),
                spans={k: spans(side[k] == 1, book) for k in ("뒤집기 20건 40%", "뒤집기 20건 45%", "뒤집기 30건 40%")})
    # 다음 세션(12/28): 12/24 종가까지 끝난 거래로
    q = S.finished(book.d, "S")
    q = q[q.exit <= px.close_ns.iloc[-1]].ret > 0
    info["next"] = {f"{n}건": round(float(q.tail(n).mean()), 4) for n in (10, 20, 30)}
    # 스프레드 민감도(편도). 거래의 첫 조각과 마지막 조각에서 뺀다
    keep = book.pret.copy()
    for c in (.001, .0025):
        r = keep.copy()
        r[book.head] = (1 + r[book.head]) * (1 - c) - 1
        r[book.tail - 1] = (1 + r[book.tail - 1]) * (1 - c) - 1
        book.pret = r
        info[f"편도 {c:.2%}"] = {n: {k: round(S.cum(book.path(z, a)[0], a), 4) for k, a in S.AT.items()}
                              for n, z in {"지금": np.zeros(N), **{k: side[k] for k in ("뒤집기 20건 40%", "뒤집기 20건 45%", "뒤집기 30건 40%")}}.items()}
    (OUT / f"results/threshold{tag}.json").write_bytes((json.dumps(info, ensure_ascii=False, indent=1) + "\n").encode())
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:2])
