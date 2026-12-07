"""7월 이후만 재선별(2026-12-07, h2/protocol.md): base 624 × k 2~6 × 필터 1,220(없음·원자 301·전제 60·전제×사용자 13·사용자 13끼리) × 청산 118.
s1(7~9월)로 고르고 s2(10/1~12/4)로 확인, 8~12월 이동 전방(직전 1개월·2개월·7월부터 누적).
결과(../h2/): select_top.parquet, select_reliability.csv, select_walkforward.json, select_counts.json
사용: py h2_select.py [workers]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

import atoms_regime as AR
import combine as C
import engine as E
import scan as S

OUT = E.ROOT / "h2"
WIN = ("s1", "s2", "h2")
MONTHS = [f"2026-{m:02d}" for m in range(7, 13)]
WF = {"t1": (1, 6), "t2": (2, 10), "exp": (None, 10)}     # (직전 개월 수 | None=7월부터, 최소 n)
TOPK = 3000
BINS = C.BINS
BIN_LABELS = C.BIN_LABELS


def filter_matrix(A, R):
    """A: 계열 원자 dict, R: 전제 dict → (bool 행렬, 이름)."""
    fam = list(A)
    cols = [np.ones(len(next(iter(A.values()))), bool)] + [A[n] for n in fam] + [R[n] for n in AR.NAMES]
    labels = ["ALL"] + fam + list(AR.NAMES)
    user = [u for u in C.USER_ATOMS if u in A]
    for r in AR.NAMES:
        for u in user:
            cols.append(R[r] & A[u])
            labels.append(f"{r} & {u}")
    for a, b in itertools.combinations(user, 2):
        cols.append(A[a] & A[b])
        labels.append(f"{a} & {b}")
    return np.column_stack(cols), labels


def work(ctx_key, execs):
    p, s, m, r, e = ctx_key
    mods = C.atom_modules()
    raw = E.events(E.PAIRS[p][0], s, m, r, e)
    res = {"top": [], "rel": {}, "wf": {k: {} for k in WF}, "combos": 0, "filters": 0}
    if len(raw) < 20:
        return res
    A = {n: np.where(np.isnan(np.asarray(v, float)), False, np.asarray(v).astype(bool))
         for n, v in C.union_atoms(E.Ctx(p, s, m, r, e, raw), mods).items()}
    Rg = AR.regime_masks(raw.t_sig.to_numpy())
    Graw, labels = filter_matrix(A, Rg)
    labels = np.array(labels)
    res["filters"] = len(labels)
    exits = np.array(E.EXIT_NAMES)
    seq = itertools.count()
    heap = []
    pos = pd.Series(np.arange(len(raw)), index=pd.MultiIndex.from_arrays([raw.t_sig.values, raw.k.values]))
    for x in execs:
        ev, R, _ = E.exit_matrix(p, s, m, r, e, x)
        if len(ev) < 15:
            continue
        ridx = pos.reindex(pd.MultiIndex.from_arrays([ev.t_sig.values, ev.k.values])).to_numpy().astype(int)
        G = Graw[ridx]
        V = (~np.isnan(R)).astype(np.float64)
        Rz = np.where(V > 0, R, 0.0)
        sd = ev.sd_entry.to_numpy()
        month = E.month_of(sd)
        wm = {w: E.window_mask(sd, w) for w in WIN}
        kk = ev.k.to_numpy()
        for k in S.KS:
            km = kk == k
            if (km & wm["h2"]).sum() < 15:
                continue
            res["combos"] += G.shape[1] * R.shape[1]
            st = {w: C.agg(G, Rz, V, km & wm[w]) for w in WIN}
            c1 = st["s1"][0]
            mean1, t1raw = C.tstat(*st["s1"])
            _, t1 = C.tstat(*st["s1"], floor=C.SD_FLOOR)
            mean2, t2 = C.tstat(*st["s2"])
            meanh, th = C.tstat(*st["h2"])
            ok = c1 >= 15
            okr = ok & (st["s2"][0] >= 5) & np.isfinite(t1)
            if okr.any():
                b = np.digitize(t1[okr], BINS)
                m2 = mean2[okr]
                for bb in np.unique(b):
                    sel = b == bb
                    r0 = res["rel"].setdefault(int(bb), [0, 0, 0.0])
                    r0[0] += int(sel.sum())
                    r0[1] += int((m2[sel] > 0).sum())
                    r0[2] += float(m2[sel].sum())
            cand = ok & (mean1 > 0) & np.isfinite(t1)
            fi, si = np.nonzero(cand)
            if len(fi):
                tv = t1[fi, si]
                for o in np.argsort(-tv)[:TOPK]:
                    f_, s_ = fi[o], si[o]
                    item = (float(tv[o]), next(seq), dict(
                        pair=p, size=s, mode=m, red=r, entry=e, exec=x, k=k, filt=str(labels[f_]), exit=str(exits[s_]),
                        s1_n=int(c1[f_, s_]), s1_mean=float(mean1[f_, s_]), s1_t=float(tv[o]), s1_t_raw=float(t1raw[f_, s_]),
                        s2_n=int(st["s2"][0][f_, s_]), s2_mean=float(mean2[f_, s_]), s2_t=float(t2[f_, s_]),
                        h2_n=int(st["h2"][0][f_, s_]), h2_mean=float(meanh[f_, s_]), h2_t=float(th[f_, s_])))
                    if len(heap) < TOPK:
                        heapq.heappush(heap, item)
                    elif item[0] > heap[0][0]:
                        heapq.heapreplace(heap, item)
            mon = {mm: C.agg(G, Rz, V, km & (month == mm)) for mm in MONTHS}
            for name, (lb, nmin) in WF.items():
                for j in range(1, len(MONTHS)):
                    mm = MONTHS[j]
                    q = range(0 if lb is None else max(0, j - lb), j)
                    cnt = sum(mon[MONTHS[i]][0] for i in q)
                    s1 = sum(mon[MONTHS[i]][1] for i in q)
                    s2 = sum(mon[MONTHS[i]][2] for i in q)
                    mean, t = C.tstat(cnt, s1, s2, floor=C.SD_FLOOR)
                    t = np.where((cnt >= nmin) & (mean > 0) & np.isfinite(t), t, -np.inf)
                    a = np.unravel_index(np.argmax(t), t.shape)
                    if not np.isfinite(t[a]):
                        continue
                    cur = res["wf"][name].get(mm)
                    if cur is None or t[a] > cur["t"]:
                        res["wf"][name][mm] = dict(t=float(t[a]), pair=p, size=s, mode=m, red=r, entry=e, exec=x, k=k,
                                                   filt=str(labels[a[0]]), exit=str(exits[a[1]]), lb_n=int(cnt[a]),
                                                   lb_mean=float(mean[a]))
    res["top"] = [h[2] for h in heap]
    return res


def main(workers=7):
    t0 = time.time()
    ctxs = {}
    for b in S.ALL_BASES:
        ctxs.setdefault(b[:5], []).append(b[5])
    top, rel, combos, nfil = [], {}, 0, 0
    wf = {k: {} for k in WF}
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(work, c, tuple(xs)) for c, xs in ctxs.items()]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            combos += r["combos"]
            nfil = max(nfil, r["filters"])
            top = sorted(top + r["top"], key=lambda d: -d["s1_t"])[:TOPK]
            for bb, v in r["rel"].items():
                r0 = rel.setdefault(bb, [0, 0, 0.0])
                for q in range(3):
                    r0[q] += v[q]
            for name in wf:
                for mm, c in r["wf"][name].items():
                    if mm not in wf[name] or c["t"] > wf[name][mm]["t"]:
                        wf[name][mm] = c
            if i % 40 == 0:
                print(f"{i + 1}/{len(futs)} 맥락, 조합 {combos:,}, {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(top).to_parquet(OUT / "select_top.parquet")
    pd.DataFrame([dict(s1_score=BIN_LABELS[b - 1], cells=v[0], s2_pos=v[1] / v[0], s2_mean=v[2] / v[0])
                  for b, v in sorted(rel.items())]).to_csv(OUT / "select_reliability.csv", index=False, encoding="utf-8-sig")
    json.dump({k: dict(sorted(v.items())) for k, v in wf.items()}, open(OUT / "select_walkforward.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    json.dump(dict(bases=len(S.ALL_BASES), ks=list(S.KS), exits=len(E.EXIT_NAMES), filters=nfil, combos=combos,
                   sd_floor=C.SD_FLOOR, seconds=round(time.time() - t0)),
              open(OUT / "select_counts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"조합 {combos:,}, 필터 {nfil}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
