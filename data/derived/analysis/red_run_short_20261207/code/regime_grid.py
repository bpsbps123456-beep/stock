"""대전제 A단계(2026-12-07, regime/protocol.md §2): base × k × (전제 없음 + SOXX 이평선 전제 60) × 청산 118.

같은 전제 안의 '아무 봉'(모든 봉 마감 진입) 평균도 같은 청산으로 함께 잰다(타이밍이 더하는 값 = 연속 음봉 − 아무 봉).
결과(../regime/):
  grid_cells.parquet  대표 청산 12개의 칸별 창 통계(+ 같은 전제 아무 봉 평균)   [Git 제외, 재생성]
  grid_summary.csv    전제별 요약(칸 중앙값·플러스 비율·아무 봉 대비 초과)
  grid_walkforward.json 이동 전방 선택(넓은 우주·사용자 초점)
  grid_counts.json    시험 개수
사용: py regime_grid.py [workers]
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import sys
import time

import numpy as np
import pandas as pd

import atoms_regime as AR
import combine as C
import engine as E
import scan as S

OUT = E.ROOT / "regime"
PAIRS = ("SOXL>SOXS", "SOXX>SOXS", "QQQ>SQQQ")
BASES = S.base_list(pairs=PAIRS)
FOCUS = set(S.base_list(pairs=("SOXL>SOXS", "SOXX>SOXS"), sizes=(40,), modes=("24h",), reds=("co",)))
STORE_EXITS = ("C0", "C1", "C2", "C4", "K_NEXT", "K_END", "H3", "H6", "G|C1", "SL5TP5|C1", "SL0TP5|C2", "SL0TP8|C2")
WIN = ("y2026", "h1", "h2", "q4", "aux2025")
MONTHS = C.MONTHS
WF_MONTHS = C.WF_MONTHS


def masks(ev):
    m = AR.regime_masks(ev["t_sig"].to_numpy())
    names = ["ALL"] + AR.NAMES
    G = np.column_stack([np.ones(len(ev), bool)] + [m[n] for n in AR.NAMES])
    return names, G


def work(base):
    p, s, mo, r, e, x = base
    ev, R, _ = E.exit_matrix(p, s, mo, r, e, x)
    evA, RA, _ = E.exit_matrix(p, s, mo, r, "all", x)
    res = {"rows": [], "wf": {"wide": {"trailing3": {}, "expanding": {}}, "focus": {"trailing3": {}, "expanding": {}}},
           "combos": 0}
    if len(ev) < 10:
        return res
    names, G = masks(ev)
    _, GA = masks(evA)
    V = (~np.isnan(R)).astype(float)
    Rz = np.where(V > 0, R, 0.0)
    VA = (~np.isnan(RA)).astype(float)
    RAz = np.where(VA > 0, RA, 0.0)
    sd, sdA = ev.sd_entry.to_numpy(), evA.sd_entry.to_numpy()
    month = E.month_of(sd)
    wm = {w: E.window_mask(sd, w) for w in WIN}
    wmA = {w: E.window_mask(sdA, w) for w in ("y2026", "h2", "q4")}
    anyb = {w: C.tstat(*C.agg(GA, RAz, VA, wmA[w]))[0] for w in wmA}
    store = [E.EXIT_NAMES.index(n) for n in STORE_EXITS]
    exits = np.array(E.EXIT_NAMES)
    kk = ev.k.to_numpy()
    for k in S.KS:
        km = kk == k
        if km.sum() < 8:
            continue
        res["combos"] += G.shape[1] * R.shape[1]
        st = {w: C.agg(G, Rz, V, km & wm[w]) for w in WIN}
        for fi, name in enumerate(names):
            for si in store:
                row = dict(pair=p, size=s, mode=mo, red=r, entry=e, exec=x, k=k, filt=name, exit=exits[si])
                for w in WIN:
                    cnt, s1, _ = st[w]
                    row[f"{w}_n"] = int(cnt[fi, si])
                    row[f"{w}_mean"] = float(s1[fi, si] / cnt[fi, si]) if cnt[fi, si] else np.nan
                for w in anyb:
                    row[f"any_{w}"] = float(anyb[w][fi, si])
                if row["y2026_n"] >= 5:
                    res["rows"].append(row)
        mon = {mm: C.agg(G, Rz, V, km & (month == mm)) for mm in MONTHS}
        for uni in ("wide", "focus"):
            if uni == "focus" and base not in FOCUS:
                continue
            for name_wf, nmin, lo_fn in (("trailing3", 8, lambda j: j - 3), ("expanding", 12, lambda j: 0)):
                for mm in WF_MONTHS:
                    j = MONTHS.index(mm)
                    q = range(lo_fn(j), j)
                    cnt = sum(mon[MONTHS[i]][0] for i in q)
                    s1 = sum(mon[MONTHS[i]][1] for i in q)
                    s2 = sum(mon[MONTHS[i]][2] for i in q)
                    mean, t = C.tstat(cnt, s1, s2, floor=C.SD_FLOOR)
                    t = np.where((cnt >= nmin) & (mean > 0) & np.isfinite(t), t, -np.inf)
                    a = np.unravel_index(np.argmax(t), t.shape)
                    if not np.isfinite(t[a]):
                        continue
                    cur = res["wf"][uni][name_wf].get(mm)
                    if cur is None or t[a] > cur["t"]:
                        res["wf"][uni][name_wf][mm] = dict(t=float(t[a]), pair=p, size=s, mode=mo, red=r, entry=e, exec=x,
                                                           k=k, filt=names[a[0]], exit=str(exits[a[1]]), lb_n=int(cnt[a]),
                                                           lb_mean=float(mean[a]))
    return res


def main(workers=7):
    t0 = time.time()
    rows, combos = [], 0
    wf = {"wide": {"trailing3": {}, "expanding": {}}, "focus": {"trailing3": {}, "expanding": {}}}
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(work, b) for b in BASES]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            rows.extend(r["rows"])
            combos += r["combos"]
            for u in wf:
                for nm in wf[u]:
                    for mm, c in r["wf"][u][nm].items():
                        if mm not in wf[u][nm] or c["t"] > wf[u][nm][mm]["t"]:
                            wf[u][nm][mm] = c
            if i % 40 == 0:
                print(f"{i + 1}/{len(futs)} base, 조합 {combos:,}, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    for c in ("pair", "mode", "red", "entry", "exec", "filt", "exit"):
        df[c] = df[c].astype("category")
    df.to_parquet(OUT / "grid_cells.parquet")
    # 전제별 요약: 칸 = (base, k, 청산), n_y2026 ≥ 10
    d = df[df.y2026_n >= 10].copy()
    for w in ("y2026", "h2", "q4"):
        d[f"ex_{w}"] = d[f"{w}_mean"] - d[f"any_{w}"]
    summ = d.groupby("filt", observed=True).agg(
        cells=("y2026_mean", "size"), med_y2026=("y2026_mean", "median"), pos_y2026=("y2026_mean", lambda v: (v > 0).mean()),
        med_q4=("q4_mean", "median"), med_ex_y2026=("ex_y2026", "median"), pos_ex_y2026=("ex_y2026", lambda v: (v > 0).mean()),
        med_ex_q4=("ex_q4", "median"), med_n=("y2026_n", "median")).reset_index()
    summ.to_csv(OUT / "grid_summary.csv", index=False, encoding="utf-8-sig")
    json.dump({u: {k: dict(sorted(v.items())) for k, v in wf[u].items()} for u in wf},
              open(OUT / "grid_walkforward.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(dict(bases=len(BASES), ks=list(S.KS), exits=len(E.EXIT_NAMES), filters=1 + len(AR.NAMES), combos=combos,
                   stored_rows=len(df), seconds=round(time.time() - t0)),
              open(OUT / "grid_counts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"조합 {combos:,}, 저장 {len(df):,}행, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
