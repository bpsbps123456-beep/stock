"""필터 없는 연속 음봉 숏의 전체 지형(2026-12-07): 624 base × k 2~6 × 청산 118 = 사건 단위 창별 통계.
같은 시간대 분포의 '아무 봉' 진입 대조도 함께 잰다. 결과: ../results/landscape.parquet, landscape_all.parquet"""
import time

import numpy as np
import pandas as pd

import engine as E
import scan as S

t0 = time.time()
df = S.screen(lambda ctx: {}, bases=S.ALL_BASES, min_n_h1=10)
df.to_parquet(E.RESULTS / "landscape.parquet")
print(f"red-run 행 {len(df):,}  ({time.time() - t0:.0f}s)", flush=True)

# '아무 봉' 대조: entry='all' 의 k 무관 전체 평균(창별)
rows = []
for base in sorted({b[:4] + ("all", b[5]) for b in S.ALL_BASES}):
    ev, R, _ = S.load(base)
    sd = ev["sd_entry"].to_numpy()
    for w in S.WIN:
        wm = E.window_mask(sd, w)
        V = ~np.isnan(R[wm])
        mean = np.where(V.sum(0) > 0, np.nansum(R[wm], 0) / np.maximum(V.sum(0), 1), np.nan)
        rows.append(pd.DataFrame({"pair": base[0], "size": base[1], "mode": base[2], "exec": base[5], "window": w,
                                  "exit": E.EXIT_NAMES, "n": V.sum(0), "mean": mean}))
allb = pd.concat(rows, ignore_index=True)
allb.to_parquet(E.RESULTS / "landscape_all.parquet")
print(f"all-bar 행 {len(allb):,}  ({time.time() - t0:.0f}s)", flush=True)
