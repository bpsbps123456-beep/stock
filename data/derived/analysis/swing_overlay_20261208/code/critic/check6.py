"""Critic 6: do R1 zero intervals ever cross a weekly rebalance? (if not, the per-week random null keeps lengths exactly)."""
import importlib.util, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("swing_run", os.path.join(CODE, "run.py"))
SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
O = SR.O
book = SR.load_book(); st = SR.setup(book)
cfgs = O.configs()
P = SR.run_configs(st, cfgs)
reb = st["reb"]
cross = {"R1": 0, "R2": 0}; tot = {"R1": 0, "R2": 0}
for j, c in enumerate(cfgs):
    Z = P["Z"][j]
    for i in range(Z.shape[1]):
        for a, b in O.runs(Z[:, i]):
            tot[c["mode"]] += 1
            if reb[a + 1:b].any():
                cross[c["mode"]] += 1
print("intervals", tot, "crossing a later weekly open", cross)
