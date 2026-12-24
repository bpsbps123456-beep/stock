"""사용자용 주별·월별 승패표(누적 대신). 나스닥 상위 100 평균(시가→다음 날 시가)과 메뉴 고르게 섞기 대비. 출력 ../results/weekly.json. 실행: py -W ignore weekly.py"""
import json
import os

import numpy as np
import pandas as pd

import add
import adapt as a


def main():
    R, ew, e100 = a.R, a.R.mean(1), a.B0.EW_NEXT.to_numpy()
    sig = R[a.R0.index <= "2026-06-30"].std(0, ddof=1)
    W = a.rules(R, sig, ("A", "B", "Am", "Bm"))
    W["D"] = [a.hold(add.drop_w(z), "week") for z in a.scores(R)]
    W["Dm"] = [a.hold(add.drop_w(z), "month") for z in a.scores(R)]
    runs = {r: np.array([(np.nan_to_num(w) * R).sum(1) for p in w_ for w in p]) for r, w_ in W.items()}
    runs["지금 규칙"] = R[:, [a.NAMES.index("E1|NEXT")]].T
    runs["고르게 섞기"] = ew[None]
    out, ms = {}, [m for m in np.unique(a.MONTH) if m >= "2026-07"]
    for r, x in runs.items():
        o = {}
        for k in ("H2", "N2w", "Q3", "Q4"):
            s = a.SEL[k]
            d = np.array([a.wk(v - e100, s) for v in x])
            p = np.array([a.wk(v, s) for v in x])
            o[k] = {"weeks": d.shape[1], "win_vs100": float((d > 0).mean()), "pos_week": float((p > 0).mean()), "median_week": float(np.median(p, 1).mean()), "worst_week": float(p.min(1).mean())}
        mr = np.array([[a.cum(v[a.MONTH == m]) for m in ms] for v in x])
        e = np.array([a.cum(e100[a.MONTH == m]) for m in ms])
        o["months"] = {m: float(v) for m, v in zip(ms, mr.mean(0))}
        o["month_win_vs100"] = float((mr > e).mean() * len(ms))
        out[r] = o
    out["100종목 평균"] = {"months": {m: a.cum(e100[a.MONTH == m]) for m in ms}, **{k: {"pos_week": float((a.wk(e100, a.SEL[k]) > 0).mean()), "median_week": float(np.median(a.wk(e100, a.SEL[k])))} for k in ("H2", "N2w", "Q3", "Q4")}}
    z = [s[-1] for s in a.scores(R)]
    out["마지막 진입일(12/22) 기준 1위"] = {str(L): a.NAMES[int(v.argmax())] for L, v in zip(a.LS, z)}
    out["마지막 진입일 기준 하위 6개에 든 횟수(L 5개 중)"] = {a.NAMES[i]: int(c) for i, c in enumerate(sum((np.argsort(np.argsort(v)) < 6).astype(int) for v in z)) if c >= 3}
    json.dump(out, open(os.path.join(a.RES, "weekly.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for r, o in out.items():
        print(r, json.dumps(o, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
