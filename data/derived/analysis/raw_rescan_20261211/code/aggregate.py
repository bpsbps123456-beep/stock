"""원래 수익 재발굴 — 단계 2 계열 요약 10개를 한 표로 모은다(조정자).

py data/derived/analysis/raw_rescan_20261211/code/aggregate.py   → results/all_candidates.csv
"""
import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAM = json.load(open(ROOT / "families.json", encoding="utf-8"))


def norm(fid, c):
    g = lambda *ks: next((c[k] for k in ks if k in c and c[k] is not None), None)  # noqa: E731
    return dict(family=fid, title=FAM[fid]["title"], id=c["id"], trades=g("trades", "n"), cum=g("cum"), mdd=g("mdd"),
                q3=g("q3", "jul_sep_cum"), q4=g("q4", "oct_dec_cum"),
                forward_q4=g("forward_q4", "forward_oct_dec_cum"), forward_q4_worst=g("forward_q4_worst", "forward_oct_dec_worst"),
                promising=bool(g("promising")))


def main():
    rows = []
    for f in sorted(glob.glob(str(ROOT / "cands" / "p2_*_summary.json"))):
        fid = Path(f).name.replace("_summary.json", "")
        j = json.load(open(f, encoding="utf-8"))
        for c in (j if isinstance(j, list) else j["candidates"]):
            rows.append(norm(fid, c))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "all_candidates.csv", index=False, float_format="%.6g")
    print(df.groupby("family").agg(n=("id", "size"), promising=("promising", "sum")))
    print(f"tested {len(df)}, promising {int(df.promising.sum())}")


if __name__ == "__main__":
    main()
