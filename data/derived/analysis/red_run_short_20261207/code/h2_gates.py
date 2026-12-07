"""7월 이후 후보 관문(2026-12-07, h2/protocol.md §4.3).
후보 = s1 점수 상위(중복 제거 30) + 사용자 본안(SOXL 40분 24시간 3·4번째 음봉, 그날·다음 날 종가, free·kst).
관문: ① s1·s2 순차 복리>0 ② s2가 같은 base·청산의 아무 봉(월 분포 맞춤) 무작위 2,000회보다 높음(p≤0.10) ③ s2 ≥ 같은 실행 종목 s2 보유의 절반
④ 봉 경계 +10·+20·+30분 s2>0 ⑤ 비용 2배 s2>0 ⑥ kst s2>0 ⑦ 이웃(크기 한 칸·k ±1) 절반 이상 s2>0 ⑧ 10·11·12월 중 2개 이상 플러스.
결과: ../h2/gates.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json

import numpy as np
import pandas as pd

import atoms_regime as AR
import combine as C
import engine as E
import gates as G
import scan as S

OUT = E.ROOT / "h2"
RNG = np.random.default_rng(20261207)
HOLD_S2 = {"SOXS": 0.403, "SQQQ": 0.300, "SBIT": 1.618}     # 9/30 종가 → 12/4 종가 보유(yfinance)
_MODS = C.atom_modules()


def mask_of(c, ev):
    if c["filt"] == "ALL":
        return np.ones(len(ev), bool)
    p, s, m, r, e, _ = base_of(c)
    parts = c["filt"].split(" & ")
    need_fam = [x for x in parts if not x.startswith("reg.")]
    A = C.union_atoms(E.Ctx(p, s, m, r, e, ev), _MODS) if need_fam else {}
    Rg = AR.regime_masks(ev.t_sig.to_numpy()) if len(need_fam) < len(parts) else {}
    out = np.ones(len(ev), bool)
    for x in parts:
        v = np.asarray(Rg[x] if x.startswith("reg.") else A[x])
        out &= np.where(np.isnan(v.astype(float)), False, v.astype(bool))
    return out


def base_of(c):
    return (c["pair"], int(c["size"]), c["mode"], c["red"], c["entry"], c["exec"])


def seq(c, cost_mult=1.0):
    ev, R, XT = S.load(base_of(c))
    s = E.EXIT_NAMES.index(c["exit"])
    m = (ev.k.to_numpy() == int(c["k"])) & mask_of(c, ev)
    sub = ev[m].reset_index(drop=True)
    r = R[m, s].copy()
    if cost_mult != 1.0:
        hs = E.exec_arrays(E.PAIRS[c["pair"]][1])["hs"][sub.ej.to_numpy()]
        r = (1 + r) * (1 - (cost_mult - 1) * hs) ** 2 - 1
    sd = sub.sd_entry.to_numpy()
    take = E.sequential(sub.t_entry.to_numpy(), XT[m, s], r)
    out = {}
    for w in ("s1", "s2", "h2"):
        mm = take & E.window_mask(sd, w)
        out[w] = E.stats(r[mm])
    mon = E.month_of(sd)
    h2m = take & E.window_mask(sd, "h2")
    out["monthly"] = pd.Series(r[h2m]).groupby(mon[h2m]).apply(lambda x: float(np.prod(1 + x) - 1)).to_dict()
    out["trades"] = sub[take].assign(ret=r[take])
    return out


def random_null(c, trades, n_draw=2000):
    p, s, mo, r, e, x = base_of(c)
    evA, RA, XTA = S.load((p, s, mo, r, "all", x))
    si = E.EXIT_NAMES.index(c["exit"])
    ok = E.window_mask(evA.sd_entry.to_numpy(), "s2") & ~np.isnan(RA[:, si])
    pool = pd.DataFrame({"i": np.flatnonzero(ok), "m": E.month_of(evA.sd_entry.to_numpy()[ok])})
    groups = {mm: g.i.to_numpy() for mm, g in pool.groupby("m")}
    t2 = trades[E.window_mask(trades.sd_entry.to_numpy(), "s2")]
    need = pd.Series(E.month_of(t2.sd_entry.to_numpy())).value_counts()
    out = []
    for _ in range(n_draw):
        idx = np.sort(np.concatenate([RNG.choice(groups[mm], size=min(cnt, len(groups[mm])), replace=False)
                                      for mm, cnt in need.items() if mm in groups] or [np.array([], int)]))
        rr = RA[idx, si]
        take = E.sequential(evA.t_entry.to_numpy()[idx], XTA[idx, si], rr)
        out.append(np.prod(1 + rr[take]) - 1)
    return np.array(out)


def neighbors(c):
    out = []
    i = E.SIZES.index(int(c["size"]))
    out += [{**c, "size": E.SIZES[j]} for j in (i - 1, i + 1) if 0 <= j < len(E.SIZES)]
    out += [{**c, "k": k} for k in (int(c["k"]) - 1, int(c["k"]) + 1) if 2 <= k <= E.KMAX]
    return out


def gate(c):
    q = seq(c)
    s1, s2 = q["s1"], q["s2"]
    d = {w: {k: q[w][k] for k in ("n", "compound", "mean", "t")} for w in ("s1", "s2", "h2")}
    d["monthly"] = q["monthly"]
    g = {"s1>0&s2>0": bool(s1["n"] and s2["n"] and s1["compound"] > 0 and s2["compound"] > 0)}
    null = random_null(c, q["trades"]) if s2["n"] else np.array([np.inf])
    d["null_median"], d["null_p"] = float(np.median(null)), float((null >= (s2["compound"] if s2["n"] else np.inf)).mean())
    g["beats_random_p<=0.10"] = d["null_p"] <= 0.10
    hold = HOLD_S2[E.PAIRS[c["pair"]][1]]
    d["hold_s2"] = hold
    g["s2>=half_hold"] = bool(s2["n"] and s2["compound"] >= hold / 2)
    offs = {}
    for off in (10, 20, 30):
        G.set_offset(off)
        offs[off] = seq(c)["s2"]["compound"]
    G.set_offset(0)
    d["offsets"] = offs
    g["offsets_s2>0"] = bool(all(np.nan_to_num(v, nan=-1) > 0 for v in offs.values()))
    d["cost2x_s2"] = seq(c, 2.0)["s2"]["compound"]
    g["cost2x_s2>0"] = bool(np.nan_to_num(d["cost2x_s2"], nan=-1) > 0)
    d["kst_s2"] = seq({**c, "exec": "kst"})["s2"]["compound"] if c["exec"] == "free" else s2["compound"]
    g["kst_s2>0"] = bool(np.nan_to_num(d["kst_s2"], nan=-1) > 0)
    nb = []
    for c2 in neighbors(c):
        try:
            nb.append(seq(c2)["s2"]["compound"])
        except Exception:  # noqa: BLE001 — 이웃 base 가 없으면 실패로 센다
            nb.append(np.nan)
    d["neighbors_s2"] = nb
    g["neighbors_half"] = bool(nb and np.mean([np.nan_to_num(v, nan=-1) > 0 for v in nb]) >= 0.5)
    mons = [q["monthly"].get(mm) for mm in ("2026-10", "2026-11", "2026-12")]
    g["oct_dec_2of3"] = bool(sum((v or 0) > 0 for v in mons) >= 2)
    return all(g.values()), g, d


def main():
    top = pd.read_parquet(OUT / "select_top.parquet")
    cands, seen = [], set()
    for row in top.itertuples():
        key = (row.pair, row.size, row.mode, row.entry, row.k, row.filt)
        if key in seen:
            continue
        seen.add(key)
        cands.append(dict(pair=row.pair, size=int(row.size), mode=row.mode, red=row.red, entry=row.entry, exec=row.exec,
                          k=int(row.k), filt=row.filt, exit=row.exit, why=f"s1 상위 {len(cands) + 1}"))
        if len(cands) >= 30:
            break
    for k in (3, 4):
        for ex in ("C0", "C1"):
            for x in ("free", "kst"):
                cands.append(dict(pair="SOXL>SOXS", size=40, mode="24h", red="co", entry="close", exec=x, k=k, filt="ALL",
                                  exit=ex, why="사용자 본안"))
    res = []
    for c in cands:
        ok, g, d = gate(c)
        res.append({**c, "pass": ok, "gates": g, "detail": d})
        print(ok, c["why"], c["pair"], c["size"], c["mode"], c["entry"], c["exec"], c["k"], c["filt"][:50], c["exit"],
              "s1 %.1f s2 %.1f" % (100 * (d["s1"]["compound"] or 0), 100 * (d["s2"]["compound"] or 0)),
              [k for k, v in g.items() if not v], flush=True)
    json.dump(res, open(OUT / "gates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))


if __name__ == "__main__":
    main()
