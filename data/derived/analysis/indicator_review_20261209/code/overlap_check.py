"""추세 5단계가 경고·대피 상태에 더하는 정보 (2026-12-10, 사용자 "둘이 겹치는 것 같은데 따로 써야 하나, 통합해야 하나").
입력: results/trend5_zones.csv (t일 종가 단계·E 상태 → t+1 시가부터 fwd1·fwd5, 1단계 평가 산출물, 독립 검토 일치).
1) 겹침: E 보유인데 단계가 하방 쪽(−1·−2)이거나 E 대피인데 상방 쪽(+1·+2)인 날 수.
2) 같은 E 상태 안에서 단계가 가르는 정보를 '같은 달 안'에서 비교한다(달마다 장세가 달라 합친 평균은 달 구성에 끌려간다).
   보유 안: (상방·극상방) − 애매, 대피 안: 극하방 − (하방·애매). 달마다 차이와 부호가 같은 달 수.
결과: results/overlap_check.txt
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
z = pd.read_csv(os.path.join(RES, "trend5_zones.csv"), encoding="utf-8-sig", parse_dates=["date", "t1"])
z = z[(z.t1 >= "2026-01-02") & (z.t1 <= "2026-12-08")].copy()
z["m"] = z.t1.dt.month
out = []
bad = int(((z.e_hold & (z.zone < 0)) | (~z.e_hold & (z.zone > 0))).sum())
out.append(f"2026 종목·날 {len(z)}개 중 보유인데 하방 쪽·대피인데 상방 쪽: {bad}")
out.append(pd.crosstab(z.e_hold.map({True: "E보유", False: "E대피"}), z.zone).to_string())


def diff(a, b, col):
    return round((a[col].mean() - b[col].mean()) * 100, 2) if a[col].count() and b[col].count() else np.nan


rows = []
for m, g in z.groupby("m"):
    h, e = g[g.e_hold], g[~g.e_hold]
    s, a = h[h.zone >= 1], h[h.zone == 0]
    x, o = e[e.zone == -2], e[e.zone >= -1]
    rows.append(dict(월=m, 보유_강=len(s), 보유_애매=len(a), 강_애매_h1=diff(s, a, "fwd1"), 강_애매_h5=diff(s, a, "fwd5"),
                     대피_극하=len(x), 극하_나머지_h1=diff(x, o, "fwd1"), 극하_나머지_h5=diff(x, o, "fwd5")))
t = pd.DataFrame(rows)
out.append(t.to_string(index=False))
for c in ["강_애매_h1", "강_애매_h5", "극하_나머지_h1", "극하_나머지_h5"]:
    s = t[c].dropna()
    out.append(f"{c}: 양수 달 {int((s > 0).sum())}/{len(s)}")
pool = z[(z.t1 <= "2026-10-30")]
h = pool[pool.e_hold]
out.append(f"참고(1~10월 합친 평균, 달 구성 효과 포함): 보유 안 강 fwd5 {h[h.zone>=1].fwd5.mean()*100:.2f}% 대 애매 {h[h.zone==0].fwd5.mean()*100:.2f}%")
txt = "\n".join(out)
open(os.path.join(RES, "overlap_check.txt"), "w", encoding="utf-8").write(txt + "\n")
print(txt)
