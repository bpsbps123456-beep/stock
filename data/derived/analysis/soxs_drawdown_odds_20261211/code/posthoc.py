"""사후 확인(결과를 본 뒤 고른 칸, 판정 밖) — 장 초반 큰 낙폭·시가 깨짐 계열의 구간별 효과와 다중 비교 개관.

py data/derived/analysis/soxs_drawdown_odds_20261211/code/posthoc.py   → results/posthoc.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import study as S

KEYS = ("RC", "CONT", "DN3", "RACE3")


def cells(df, tag):
    out = {}
    for per in S.PERIODS:
        x = df[S.in_period(df["date"], per)]
        out[per] = {}
        for k in KEYS:
            b = S.boot(x[k] - x["N_" + k], x["week"], S.seed_of("posthoc", tag, per, k))
            out[per][k] = dict(n=b["n"], event=float(x[k].mean()) if len(x) else None,
                               null=float(x.loc[x[k].notna(), "N_" + k].mean()) if len(x) else None,
                               eff=b["mean"], lo=b["lo"], hi=b["hi"], p=b["p"])
    return out


def main():
    S.check_manifest()
    D = S.load()
    res = {"early_high": {}, "open": {}, "early_open": {}}
    for d in S.D_GRID:
        ev = S.primary_events(D, d)
        df = S.outcomes(D, ev)
        res["early_high"][f"{d*100:g}"] = cells(df[df["j"] < 60], f"eh{d}")          # 진입 10:30 ET 전
        ev = S.detect(D, ref="OPEN", d=d)
        df = S.outcomes(D, ev)
        res["open"][f"{d*100:g}"] = cells(df, f"op{d}")
        res["early_open"][f"{d*100:g}"] = cells(df[df["j"] < 60], f"eo{d}")
    # 다중 비교 개관: 서술 칸 전체(2026 RC)
    Sm = pd.read_csv(S.RESULTS / "summary.csv")
    x = Sm[(Sm.period == "2026") & (Sm.outcome == "RC") & Sm.tag.str.match(r"^(S|P)\|[A-Z]+_[\dk.]+(\|U[\d.]+\|(any|first60))?$")]
    res["overview_2026_RC"] = dict(cells=int(len(x)), p05=int((x.p < 0.05).sum()), neg=int((x.effect < 0).sum()),
                                   neg_p05=int(((x.p < 0.05) & (x.effect < 0)).sum()),
                                   pos_p05=int(((x.p < 0.05) & (x.effect > 0)).sum()))
    for fam in ("open", "early_high"):
        ps = [res[fam][k]["2026"]["RC"]["p"] for k in res[fam]]
        adj = S.holm([1.0 if p != p else p for p in ps])
        for k, a in zip(res[fam], adj):
            res[fam][k]["2026"]["RC"]["p_holm"] = float(a)
    (S.RESULTS / "posthoc.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for fam in ("early_high", "open", "early_open"):
        print("==", fam)
        for d, v in res[fam].items():
            print(d, " | ".join(f"{p}:{v[p]['RC']['eff']*100:+.2f}[{v[p]['RC']['lo']*100:+.1f},{v[p]['RC']['hi']*100:+.1f}]"
                                f"n{v[p]['RC']['n']} C{(v[p]['CONT']['event'] or 0)*100:.0f}/{(v[p]['CONT']['null'] or 0)*100:.0f}"
                                for p in ("2026", "H1", "H2", "Q4", "2025") if v[p]["RC"]["n"] and v[p]["RC"]["n"] >= 3),
                  "holm" if "p_holm" not in v["2026"]["RC"] else f"holm {v['2026']['RC']['p_holm']:.2f}")
    print(res["overview_2026_RC"])


if __name__ == "__main__":
    main()
