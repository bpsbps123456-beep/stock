"""Critic 3: split / bad-print scan on the closes used for signals (|daily close ratio| outside 0.6~1.6)."""
import importlib.util, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("swing_run", os.path.join(CODE, "run.py"))
SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
book = SR.load_book(); st = SR.setup(book)
X = st["ind"]["close"]
for j, key in enumerate(st["panel"].keys):
    x = X[:, j]; idx = np.flatnonzero(np.isfinite(x) & (x > 0)); v = x[idx]
    r = v[1:] / v[:-1]
    bad = np.flatnonzero((r < 0.6) | (r > 1.6))
    held = st["in_tgt"][:, j].any()
    for b in bad:
        print(book.ticker[key], book.days[idx[b + 1]], round(float(r[b]), 3), "held_in_2026" if held else "")
print("done")
