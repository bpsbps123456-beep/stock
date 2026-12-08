"""트레이딩뷰 서버 계산(results/tv_runs.json)과 로컬 엔진(results/local_per_symbol.csv)을 종목별로 맞춘다.

일치 기준: 같은 변형에서 닫힌 거래 수(N)·이긴 거래 수(W)가 같고 수익 합(S) 차이가 0.0001 미만.
결과: results/tv_compare.csv, results/tv_compare.json(변형별 일치 종목 수, 트레이딩뷰 표본 합계와 로컬 같은 표본 합계).
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    tv = json.loads((OUT / "tv_runs.json").read_text(encoding="utf-8"))
    local = pd.read_csv(OUT / "local_per_symbol.csv").set_index("sym")
    rows, summary = [], {}
    for full, v in tv["rows"].items():
        sym = full.split(":", 1)[1]
        row = dict(sym=sym, tv_symbol=full)
        for tag in "rem":
            for k in "NWSG":
                row[f"tv_{tag}{k}"] = v.get(f"{tag}{k}")
                row[f"lo_{tag}{k}"] = local.loc[sym, f"{tag}{k}"] if sym in local.index else None
            ok = (row[f"tv_{tag}N"] is not None and row[f"lo_{tag}N"] is not None
                  and int(row[f"tv_{tag}N"]) == int(row[f"lo_{tag}N"]) and int(row[f"tv_{tag}W"]) == int(row[f"lo_{tag}W"])
                  and abs(float(row[f"tv_{tag}S"]) - float(row[f"lo_{tag}S"])) < 1e-4)
            row[f"match_{tag}"] = bool(ok)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tv_compare.csv", index=False)
    names = {"r": "정규장", "e": "확장거래", "m": "확장거래·한국 08~24시 진입"}
    for tag, name in names.items():
        d = df.dropna(subset=[f"tv_{tag}N", f"lo_{tag}N"])
        tvn, tvw, tvs = d[f"tv_{tag}N"].sum(), d[f"tv_{tag}W"].sum(), d[f"tv_{tag}S"].sum()
        lon, low, los = d[f"lo_{tag}N"].sum(), d[f"lo_{tag}W"].sum(), d[f"lo_{tag}S"].sum()
        summary[name] = dict(symbols=int(len(d)), exact_match=int(d[f"match_{tag}"].sum()),
                             tv=dict(n=int(tvn), wins=int(tvw), sum=float(tvs), mean=float(tvs / tvn) if tvn else None),
                             local=dict(n=int(lon), wins=int(low), sum=float(los), mean=float(los / lon) if lon else None),
                             mismatched=d.loc[~d[f"match_{tag}"], "sym"].tolist())
    (OUT / "tv_compare.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
