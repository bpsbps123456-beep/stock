"""계열 'mkt' 선별 실행: screen(CORE, base 마다 중간 저장) → results/screen_mkt.parquet, lift → results/lift_mkt.csv."""
import sys
import time

import pandas as pd

import scan as S
import engine as E
import atoms_mkt as A

PART = E.RESULTS / "_parts_mkt"
PART.mkdir(exist_ok=True)
t0 = time.time()
frames = []
for i, base in enumerate(S.CORE):
    f = PART / (S.key(base).replace("|", "_").replace(">", "-") + ".parquet")
    if f.exists():
        frames.append(pd.read_parquet(f))
        continue
    d = S.screen(A.atoms, bases=[base])
    d.to_parquet(f, index=False)
    frames.append(d)
    S.load.cache_clear()
    print(i, base, len(d), round(time.time() - t0), flush=True)
df = pd.concat(frames, ignore_index=True)
for c in ("pair", "mode", "red", "entry", "exec", "atom", "exit"):
    df[c] = df[c].astype(str).astype("category")
df.to_parquet(E.RESULTS / "screen_mkt.parquet", index=False)
L = S.lift(df)
L.to_csv(E.RESULTS / "lift_mkt.csv", index=False, encoding="utf-8")
for f in PART.glob("*.parquet"):
    f.unlink()
PART.rmdir()
print("done", len(df), round(time.time() - t0, 1), file=sys.stderr)
