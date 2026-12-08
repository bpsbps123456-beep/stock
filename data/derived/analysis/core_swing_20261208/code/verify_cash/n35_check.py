"""3종목·5종목 후보 점검 (2026-12-08, 사용자 "7종목보다 타이트하게, 5개 정도 생각" 뒤).

1~12종목 표(cash_slot)에서 1~8월·9~12월 둘 다 현행(7종목)을 앞선 설정은 2종목(버퍼 5)과 3·4종목(버퍼 0, 꽉 채움)뿐이었다.
사용자가 생각한 5종목과 함께 운인지 가른다(사후 점검이며 결과를 본 뒤 고른 설정임을 밝힌다).
- 구간 성적(편도 10bp·20bp, 버퍼 0은 주간 회전이 2배라 비용 민감도를 본다)
- 가장 좋은 3주를 빼면 현행 대비 우위가 남는가(SEL·CONF)
- 한 종목 빼고 다시 뽑기: 그 구간에 담았던 종목을 하나씩 후보에서 빼고 규칙을 다시 돌린 CONF·SEL 분포
엔진은 verify_cash/vc.py(독립 재구현, run_model 재현 1.3e-15)를 그대로 쓴다.
실행(저장소 루트): py -X utf8 data/derived/analysis/core_swing_20261208/code/verify_cash/n35_check.py
결과: results/verify_cash/n35_check.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vc  # noqa: E402
from vc import S, config, marketdata  # noqa: E402

CANDS = [("a", 5, 7, "현행 7종목"), ("a", 5, 5, "5종목·버퍼5·지금 상한"), ("a", 0, 5, "5종목·버퍼0·지금 상한"),
         ("b", 0, 5, "5종목·버퍼0·꽉 채움"), ("b", 0, 3, "3종목·버퍼0·꽉 채움"), ("c", 0, 3, "3종목·버퍼0·같은 비중"),
         ("b", 0, 4, "4종목·버퍼0·꽉 채움"), ("b", 5, 2, "2종목·버퍼5·꽉 채움")]
WINS = ("Y26", "SEL", "CONF", "Q", "JUL", "OCTNOV")


def main() -> None:
    marketdata.history = vc.snapshot
    book = S.load_book(through=vc.THROUGH)
    days_all = book.days
    k0 = days_all.index([d for d in days_all if d >= config.MODEL_START][0])
    nd = len(days_all)
    days = np.asarray(days_all[k0:])
    px = vc.Px(book)
    ranks = {k: S.momentum_ranking(book, k, days_all[k])[1] for k in range(k0, nd)}
    base_tg = vc.targets(book, vc.walk(book, k0, ranks, 7, 5), 7, "a")
    base = {c: vc.sim(px, base_tg, k0, nd, c) for c in (0.001, 0.002)}
    out = {"note": "사후 점검: 1~12종목 표를 본 뒤 고른 설정", "candidates": {}}
    for wt, buf, n, label in CANDS:
        decs = vc.walk(book, k0, ranks, n, buf)
        tg = vc.targets(book, decs, n, wt)
        row = {"label": label}
        for c, cname in ((0.001, "10bp"), (0.002, "20bp")):
            s = vc.sim(px, tg, k0, nd, c)
            row[cname] = {w: round(vc.wmet(days, s, w)["ret"] * 100, 1) for w in WINS}
            row[cname]["MDD_Y26"] = round(vc.wmet(days, s, "Y26")["mdd"] * 100, 1)
            if c == 0.001:
                row["drop_best3_vs_base"] = {w: {k: (round(v * 100, 1) if isinstance(v, float) else v)
                                                 for k, v in vc.drop_weeks(days, s, base[c], w).items()}
                                             for w in ("SEL", "CONF")}
        # 한 종목 빼고 다시 뽑기: CONF에 담았던 종목 전부
        held = sorted({x for k, t in tg.items() if days_all[k] >= "2026-09-01" for x in t})
        loo = {}
        for x in held:
            d2 = vc.walk(book, k0, ranks, n, buf, drop=frozenset({x}))
            s2 = vc.sim(px, vc.targets(book, d2, n, wt), k0, nd, 0.001)
            loo[book.ticker[x]] = {w: round(vc.wmet(days, s2, w)["ret"] * 100, 1) for w in ("SEL", "CONF", "Y26")}
        confs = sorted(v["CONF"] for v in loo.values())
        row["leave_one_out"] = {"names": len(loo), "CONF_min": confs[0], "CONF_median": float(np.median(confs)),
                                "CONF_max": confs[-1], "worst_drop": min(loo, key=lambda t: loo[t]["CONF"]),
                                "detail": loo}
        out["candidates"][f"{wt}_b{buf}_N{n}"] = row
        print(label, row["10bp"], "| 20bp CONF", row["20bp"]["CONF"], "| best3 빼면 CONF 상대",
              row["drop_best3_vs_base"]["CONF"]["rel_drop_best3"], "| LOO CONF", confs[0], np.median(confs), confs[-1],
              flush=True)
    os.makedirs(vc.OUT, exist_ok=True)
    with open(os.path.join(vc.OUT, "n35_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
