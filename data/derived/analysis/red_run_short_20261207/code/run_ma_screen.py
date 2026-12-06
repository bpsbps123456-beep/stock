"""atoms_ma 선별을 base 하나씩 진행 표시하며 돌린다(S.screen 을 base 별로 부른 뒤 합침 — 결과는 S.screen(atoms, bases=S.CORE)와 같다).
미래정보 점검은 atoms_ma.py 본 실행에서 4경우 모두 [] 로 통과했다(results/atoms_ma_run.log)."""
import time

import pandas as pd

import engine as E
import scan as S
from atoms_ma import atoms

t0 = time.time()
frames = []
for n, base in enumerate(S.CORE, 1):
    d = S.screen(atoms, bases=[base])
    if len(d):
        frames.append(d)
    print(f"{n}/{len(S.CORE)} {S.key(base)} rows {len(d):,} {time.time() - t0:.0f}s", flush=True)
    S.load.cache_clear()
df = pd.concat(frames, ignore_index=True)
for c in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
    df[c] = df[c].astype(str).astype("category")
df.to_parquet(E.RESULTS / "screen_ma.parquet")
print(f"screen rows {len(df):,} ({time.time() - t0:.0f}s)", flush=True)
L = S.lift(df)
L.to_csv(E.RESULTS / "lift_ma.csv", index=False, encoding="utf-8-sig")
print(L.to_string(), flush=True)
