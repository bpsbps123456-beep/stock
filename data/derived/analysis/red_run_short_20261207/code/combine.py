"""결합 단계(2026-12-07): 6개 계열 원자를 모아 base × k × (필터 없음·원자 1개·원자 2개) × 청산 118 을 한꺼번에 잰다.

판정은 protocol.md §4(+ §4.1 결합 전 수정) 그대로:
  1) 고정 분할 — h1 고르는 점수(표준편차 하한 2% t값, n≥20, 평균>0) 상위 → h2·q4 를 그대로 적는다.
  2) 이동 전방 — 4~12월 매달 직전 3개월 점수 1위(n≥10, 평균>0)를 그 달에 쓴다. 누적(1월~직전 달, n≥15)도 함께.
  3) 신뢰도 곡선 — h1 점수 구간별 h2 평균>0 비율(고르는 점수가 다음 반기를 맞히는가).
사건 단위(겹침 허용)로 고르고, 고른 조합의 수익은 report.py 가 겹치지 않는 순차 거래로 다시 잰다.

사용: py combine.py wide   (624 base 전부, 원자 1개 전부 + 짧은 목록 원자 2개)
      py combine.py focus  (40분·24h·co, k 3·4)
결과: ../results/combine_<우주>_top.parquet, _reliability.csv, _walkforward.json, _counts.json
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # 여러 프로세스 동시 실행 때 BLAS 스레드 경합 방지(계열 에이전트 보고)

from concurrent.futures import ProcessPoolExecutor, as_completed
import heapq
import importlib
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

import engine as E
import scan as S

FAMS = ("vol", "ma", "osc", "htf", "mkt", "shape")
MONTHS = [f"2026-{m:02d}" for m in range(1, 13)]
WF_MONTHS = MONTHS[3:]          # 4~12월
TOPK = 3000
SD_FLOOR = 0.02                 # protocol §4.1: 고르는 점수의 거래당 표준편차 하한
# 사용자가 직접 말한 필터(EMA60 깨기·EMA 기울기 변화·RSI·주봉·거래량)는 유망 여부와 상관없이 2개 조합에 넣는다
USER_ATOMS = ("ma.cross_in_run_ema60", "ma.body_thru_ema60", "ma.last_break_ema60", "ma.slope_flip_ema60_j6",
              "ma.slope_flip_ema20_j6", "osc.rsi14_30_50", "osc.rsi14_lt30", "osc.rsi14_hot70_m16",
              "htf.w_last_red", "htf.w_below_ema10", "htf.w_red&px_below_dclose", "vol.rv_last>=1.5",
              "vol.run_vs_prior>=1")
BINS = [-np.inf, -2, -1, 0, 1, 2, 3, 4, np.inf]
BIN_LABELS = ["≤−2", "−2~−1", "−1~0", "0~1", "1~2", "2~3", "3~4", ">4"]


def atom_modules():
    return [importlib.import_module(f"atoms_{f}") for f in FAMS if (E.HERE / f"atoms_{f}.py").exists()]


def union_atoms(ctx, mods):
    out = {}
    for m in mods:
        out.update(m.atoms(ctx))
    return out


def shortlist(max_promising=40):
    """유망 기준(protocol §3: median_h1·h2·q4>0, pos_h2≥0.55, n_h2≥8) 통과 원자 중 세 창 최소 개선폭 상위 max_promising
    + 사용자 지정 원자(USER_ATOMS). lift_<계열>.csv 에서 읽는다."""
    L = pd.concat([pd.read_csv(E.RESULTS / f"lift_{f}.csv") for f in FAMS if (E.RESULTS / f"lift_{f}.csv").exists()],
                  ignore_index=True)
    L["floor"] = L[["median_h1", "median_h2", "median_q4"]].min(axis=1)
    ok = (L.median_h1 > 0) & (L.median_h2 > 0) & (L.median_q4 > 0) & (L.pos_h2 >= 0.55) & (L.n_h2 >= 8)
    pick = list(L[ok].sort_values("floor", ascending=False).atom)[:max_promising]
    return list(dict.fromkeys(pick + [a for a in USER_ATOMS if a in set(L.atom)])), int(ok.sum())


def filter_matrix(names, M, short):
    idx = {n: i for i, n in enumerate(names)}
    sl = [idx[n] for n in short if n in idx]
    cols = [np.ones(len(M), bool)] + [M[:, i] for i in range(M.shape[1])]
    labels = ["ALL"] + list(names)
    for a, b in itertools.combinations(sl, 2):
        cols.append(M[:, a] & M[:, b])
        labels.append(f"{names[a]} & {names[b]}")
    return np.column_stack(cols), labels


def agg(G, Rz, V, rows):
    g = G[rows].astype(np.float64)
    return g.T @ V[rows], g.T @ Rz[rows], g.T @ (Rz[rows] ** 2)


def tstat(cnt, s1, s2, floor=0.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / cnt
        var = (s2 - cnt * mean * mean) / (cnt - 1)
        sd = np.sqrt(np.maximum(var, 0))
        if floor:
            sd = np.maximum(sd, floor)
        return mean, mean / (sd / np.sqrt(cnt))


def work(ctx_key, execs, ks, short):
    """한 맥락(pair,size,mode,red,entry)의 두 실행 모드를 처리해 부분 결과를 돌려준다(프로세스 안에서 실행)."""
    p, s, m, r, e = ctx_key
    mods = atom_modules()
    raw = E.events(E.PAIRS[p][0], s, m, r, e)
    res = {"top": [], "rel": {}, "wf": {"trailing3": {}, "expanding": {}}, "combos": 0, "atoms": 0}
    if len(raw) < 20:
        return res
    A = union_atoms(E.Ctx(p, s, m, r, e, raw), mods)
    names = list(A)
    Mraw = np.column_stack([np.where(np.isnan(np.asarray(A[n], float)), False, np.asarray(A[n]).astype(bool))
                            for n in names])
    res["atoms"] = len(names)
    exits = np.array(E.EXIT_NAMES)
    seq = itertools.count()
    heap = []
    for x in execs:
        ev, R, _ = E.exit_matrix(p, s, m, r, e, x)
        if len(ev) < 20:
            continue
        pos = pd.Series(np.arange(len(raw)), index=pd.MultiIndex.from_arrays([raw.t_sig.values, raw.k.values]))
        ridx = pos.reindex(pd.MultiIndex.from_arrays([ev.t_sig.values, ev.k.values])).to_numpy().astype(int)
        G, labels = filter_matrix(names, Mraw[ridx], short)
        labels = np.array(labels)
        V = (~np.isnan(R)).astype(np.float64)
        Rz = np.where(V > 0, R, 0.0)
        sd = ev.sd_entry.to_numpy()
        month = E.month_of(sd)
        kk = ev.k.to_numpy()
        wm = {w: E.window_mask(sd, w) for w in S.WIN}
        for k in ks:
            km = kk == k
            if km.sum() < 20:
                continue
            st = {w: agg(G, Rz, V, km & wm[w]) for w in S.WIN}
            res["combos"] += G.shape[1] * R.shape[1]
            c1 = st["h1"][0]
            mean1, t1raw = tstat(*st["h1"])
            _, t1 = tstat(*st["h1"], floor=SD_FLOOR)
            mean2, t2 = tstat(*st["h2"])
            meanq, _ = tstat(*st["q4"])
            meany, ty = tstat(*st["y2026"])
            meana, _ = tstat(*st["aux2025"])
            ok = c1 >= 20
            okr = ok & (st["h2"][0] >= 10) & np.isfinite(t1)
            if okr.any():
                b = np.digitize(t1[okr], BINS)
                m2, mq, nq = mean2[okr], meanq[okr], st["q4"][0][okr]
                for bb in np.unique(b):
                    sel = b == bb
                    r0 = res["rel"].setdefault(int(bb), [0, 0, 0.0, 0, 0])
                    r0[0] += int(sel.sum())
                    r0[1] += int((m2[sel] > 0).sum())
                    r0[2] += float(m2[sel].sum())
                    q = nq[sel] >= 5
                    r0[3] += int((mq[sel][q] > 0).sum())
                    r0[4] += int(q.sum())
            cand = ok & (mean1 > 0) & np.isfinite(t1)
            fi, si = np.nonzero(cand)
            if len(fi):
                tv = t1[fi, si]
                for o in np.argsort(-tv)[:TOPK]:
                    f_, s_ = fi[o], si[o]
                    item = (float(tv[o]), next(seq), dict(
                        pair=p, size=s, mode=m, red=r, entry=e, exec=x, k=k, filt=str(labels[f_]), exit=str(exits[s_]),
                        h1_n=int(c1[f_, s_]), h1_mean=float(mean1[f_, s_]), h1_t=float(tv[o]), h1_t_raw=float(t1raw[f_, s_]),
                        h2_n=int(st["h2"][0][f_, s_]), h2_mean=float(mean2[f_, s_]), h2_t=float(t2[f_, s_]),
                        q4_n=int(st["q4"][0][f_, s_]), q4_mean=float(meanq[f_, s_]),
                        y_n=int(st["y2026"][0][f_, s_]), y_mean=float(meany[f_, s_]), y_t=float(ty[f_, s_]),
                        aux_n=int(st["aux2025"][0][f_, s_]), aux_mean=float(meana[f_, s_])))
                    if len(heap) < TOPK:
                        heapq.heappush(heap, item)
                    elif item[0] > heap[0][0]:
                        heapq.heapreplace(heap, item)
            mon = {mm: agg(G, Rz, V, km & (month == mm)) for mm in MONTHS}
            for mm in WF_MONTHS:
                j = MONTHS.index(mm)
                for name, lo, nmin in (("trailing3", j - 3, 10), ("expanding", 0, 15)):
                    cnt = sum(mon[MONTHS[q]][0] for q in range(lo, j))
                    s1 = sum(mon[MONTHS[q]][1] for q in range(lo, j))
                    s2 = sum(mon[MONTHS[q]][2] for q in range(lo, j))
                    mean, t = tstat(cnt, s1, s2, floor=SD_FLOOR)
                    t = np.where((cnt >= nmin) & (mean > 0) & np.isfinite(t), t, -np.inf)
                    a = np.unravel_index(np.argmax(t), t.shape)
                    if not np.isfinite(t[a]):
                        continue
                    cur = res["wf"][name].get(mm)
                    if cur is None or t[a] > cur["t"]:
                        oc, os1, os2 = mon[mm]
                        om, _ = tstat(oc, os1, os2)
                        res["wf"][name][mm] = dict(t=float(t[a]), pair=p, size=s, mode=m, red=r, entry=e, exec=x, k=k,
                                                   filt=str(labels[a[0]]), exit=str(exits[a[1]]), lb_n=int(cnt[a]),
                                                   lb_mean=float(mean[a]), oos_n=int(oc[a]), oos_mean_event=float(om[a]))
    res["top"] = [h[2] for h in heap]
    return res


def run(universe, workers=6):
    t0 = time.time()
    short, n_prom = shortlist()
    if universe == "wide":
        bases, ks = S.ALL_BASES, S.KS
    elif universe == "focus":
        bases, ks = S.FOCUS40, (3, 4)
    else:
        raise ValueError(universe)
    ctxs = {}
    for b in bases:
        ctxs.setdefault(b[:5], []).append(b[5])
    top, rel, combos, atoms = [], {}, 0, 0
    wf = {"trailing3": {}, "expanding": {}}
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(work, c, tuple(xs), ks, short) for c, xs in ctxs.items()]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            combos += r["combos"]
            atoms = max(atoms, r["atoms"])
            top.extend(r["top"])
            top = sorted(top, key=lambda d: -d["h1_t"])[:TOPK]
            for bb, v in r["rel"].items():
                r0 = rel.setdefault(bb, [0, 0, 0.0, 0, 0])
                for q in range(5):
                    r0[q] += v[q]
            for name in wf:
                for mm, c in r["wf"][name].items():
                    if mm not in wf[name] or c["t"] > wf[name][mm]["t"]:
                        wf[name][mm] = c
            if i % 20 == 0:
                print(f"{i + 1}/{len(futs)} 맥락, 조합 {combos:,}, {time.time() - t0:.0f}s", flush=True)
    tag = f"combine_{universe}"
    pd.DataFrame(top).to_parquet(E.RESULTS / f"{tag}_top.parquet")
    pd.DataFrame([dict(h1_score=BIN_LABELS[b - 1], cells=v[0], h2_pos=v[1] / v[0], h2_mean=v[2] / v[0],
                       q4_pos=(v[3] / v[4]) if v[4] else np.nan) for b, v in sorted(rel.items())]) \
        .to_csv(E.RESULTS / f"{tag}_reliability.csv", index=False, encoding="utf-8-sig")
    json.dump({k: dict(sorted(v.items())) for k, v in wf.items()},
              open(E.RESULTS / f"{tag}_walkforward.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    counts = dict(universe=universe, bases=len(bases), ks=list(ks), exits=len(E.EXIT_NAMES), atoms=atoms,
                  promising=n_prom, shortlist=short, pairs=len(short) * (len(short) - 1) // 2,
                  filter_sets=1 + atoms + len(short) * (len(short) - 1) // 2, combos=combos,
                  sd_floor=SD_FLOOR, seconds=round(time.time() - t0))
    json.dump(counts, open(E.RESULTS / f"{tag}_counts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in counts.items() if k != "shortlist"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "focus", int(sys.argv[2]) if len(sys.argv) > 2 else 6)
