"""Critic 4 (2026-12-08): random-timing null with exposure kept inside the window.

run.py's random_masks re-places each zero interval anywhere in its continuous BASE holding spell; spells that cross
09-01 move cash between SEL and CONF, so the CONF percentile mixes 'when' with 'how much cash in CONF'.
Two stricter nulls (same 200 seeds, same simulator):
  win  = spells split at 07-01 / 09-01 / 10-01 / 11-01 (intervals clipped at the split, each piece re-placed in its piece)
  week = spells split at every weekly rebalance (per-name, per-week cash days preserved exactly)
Writes critic/check4.json."""
from __future__ import annotations
import importlib.util, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("swing_run", os.path.join(CODE, "run.py"))
SR = importlib.util.module_from_spec(spec); spec.loader.exec_module(SR)
O = SR.O
book = SR.load_book(); st = SR.setup(book)
days, T, m = st["days"], st["T"], st["m"]
cfgs = O.configs(); names = [c["name"] for c in cfgs]; ix = {n: i for i, n in enumerate(names)}
CAND = ["A_RSI85_E5y0_R1", "A_RSI85_E50y0_R2", "A_E20x15_E20y0_R2", "B_BW10_E20y10_R2", "A_BB2.0_E10y0_R1",
        "A_RSI80_E5y0_R1"]
P = SR.run_configs(st, [cfgs[ix[n]] for n in CAND], keep_W=True)


def split_masks(Zc, in_tgt, cuts, seeds):
    plan = []
    for i in range(m):
        for s0, s1 in O.runs(in_tgt[:, i]):
            b = [s0] + [c for c in cuts if s0 < c < s1] + [s1]
            for a0, a1 in zip(b[:-1], b[1:]):
                ls = [y - x for x, y in O.runs(Zc[a0:a1, i])]
                if ls:
                    plan.append((i, a0, a1 - a0, ls))
    out = np.zeros((len(seeds), T, m), bool)
    for si, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        for i, s0, H, ls in plan:
            mm = len(ls); free = H - sum(ls)
            order = rng.permutation(mm)
            pos = np.sort(rng.choice(free + mm, mm, replace=False))
            cur = 0
            for j in range(mm):
                L = ls[order[j]]
                st_ = s0 + (pos[j] - j) + cur
                out[si, st_:st_ + L, i] = True
                cur += L
    return out


win_cuts = [days.index(d) for d in ("2026-07-01", "2026-09-01", "2026-10-01", "2026-11-02")]
week_cuts = list(np.flatnonzero(st["reb"]))
seeds = list(range(200))
res = {}
base10 = st["base"]["10bp"]["close"]
for k, n in enumerate(CAND):
    Zc = P["Z"][k]
    real = {w: float(O.win_ret(days, P["close_10bp"][k], w)) for w in ("SEL", "CONF", "Q", "H2", "NOV")}
    real_inv = {w: float(O.win_mean(days, P["inv"][k], w)[0]) for w in ("CONF", "H2")}
    rec = {"real": real, "real_inv": real_inv}
    for lab, cuts in (("orig_spell", []), ("win", win_cuts), ("week", week_cuts)):
        Zr = split_masks(Zc, st["in_tgt"], cuts, seeds)
        pr = O.batch_path(st["r_on"], st["r_id"], st["reb"], st["tgt_vec"], st["Wb"], st["in_tgt"], Zr)
        _, cl = O.price_path(pr, 0.001)
        r = {}
        for w in ("SEL", "CONF", "Q", "H2", "NOV"):
            arr = O.win_ret(days, cl, w)
            r[w] = {"pct": SR.pct(real[w], arr), "p50": float(np.median(arr)),
                    "rand_inv": float(O.win_mean(days, pr["inv"], w).mean())}
        rec[lab] = r
    res[n] = rec
    print(n, "real CONF %.2f inv %.1f" % (100 * real["CONF"], 100 * real_inv["CONF"]))
    for lab in ("orig_spell", "win", "week"):
        print("   ", lab, {w: (round(v["pct"], 1), round(100 * v["p50"], 2), round(100 * v["rand_inv"], 1))
                          for w, v in rec[lab].items()})
json.dump(res, open(os.path.join(HERE, "check4.json"), "w", encoding="utf-8"), indent=1)
