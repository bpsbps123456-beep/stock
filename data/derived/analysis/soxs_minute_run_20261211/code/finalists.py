"""후보 관문·대조·본안 표·선택 편향(BRIEF §5~6). grid.py merge 뒤에 돈다.

사용: py finalists.py gates     → results/gates.csv, finalists_trades.csv, wf.json, reliability.csv, totals.json
      py finalists.py user      → results/user_table.csv (본안 360줄 + 무작위 백분위)
      py finalists.py base      → results/baselines.csv (아무 분 진입·보유)
      py finalists.py overfit   → results/overfit.json (표본 20,000설정 주별 수익 → gbrc.overfit)
"""
import json
import sys
import zlib
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

import engine as E
import grid as G

ROOT_REPO = E.ROOT.parents[3]
sys.path.insert(0, str(ROOT_REPO))
T = lambda s: pd.Timestamp(s, tz=E.ET).value
W = {"Y": (T("2026-01-02"), E.END_NS), "H1": (T("2026-01-02"), T("2026-07-01")), "H2": (T("2026-07-01"), E.END_NS),
     "Q3": (T("2026-07-01"), T("2026-10-01")), "Q4": (T("2026-10-01"), E.END_NS),
     "Y25": (T("2025-01-02"), T("2026-01-01")), "BEAR25": (T("2025-01-22"), T("2025-04-09"))}
REG = E.soxx_regime()
_BARS = {}


def bars(offs):
    if offs not in _BARS:
        B, S, EV = {}, {}, {}
        for k, tf in enumerate(E.TFS):
            b = E.tf_bars(tf, offs[k])
            s, ev = E.atom_states(b)
            B[tf], S[tf], EV[tf] = b, s, ev
        _BARS[offs] = (B, S, EV)
    return _BARS[offs]


def spec_from_id(i):
    s = G.spec_of(i)
    return dict(a=s["a"], sb=s["sb"], sc=s["sc"], ctx=s["ctx_i"], side=s["side"], x=s["x"])


def describe(sp):
    nm = lambda g: E.atom_name(E.TFS[g // E.NA], g % E.NA)
    st = " & ".join(nm(g) for g in (sp["sb"], sp["sc"]) if g >= 0)
    ctx = ("", "SOXX<EMA20", "SOXX≥EMA20")[sp["ctx"]]
    return f"{nm(sp['a'])}" + (f" | {st}" if st else "") + (f" | {ctx}" if ctx else "") + f" → {sp['side']} {E.EXIT_NAMES[sp['x']]}"


def tfs_used(sp):
    return {E.TFS[g // E.NA] for g in (sp["a"], sp["sb"], sp["sc"]) if g >= 0}


def events(sp, offs=(0, 0, 0), lo=W["Y"][0], hi=W["Y"][1], delay=0):
    """패턴을 만족한 방아쇠(겹침 허용, 순차 전) → (방아쇠 시각, 진입 봉)."""
    B, S, EV = bars(offs)
    ta, a = divmod(sp["a"], E.NA)
    b = B[E.TFS[ta]]
    ev = np.flatnonzero(EV[E.TFS[ta]][:, a] & (b["end"] >= lo) & (b["end"] < hi))
    t = b["end"][ev]
    ok = np.ones(len(t), bool)
    for g in (sp["sb"], sp["sc"]):
        if g >= 0:
            tg, ag = divmod(g, E.NA)
            ok &= E.asof_states(B[E.TFS[tg]], S[E.TFS[tg]][:, [ag]], t)[:, 0]
    if sp["ctx"]:
        cl, below = REG
        ci = np.searchsorted(cl, t, "right") - 1
        blw = np.where(ci >= 0, below[np.maximum(ci, 0)], False)
        ok &= blw if sp["ctx"] == 1 else ~blw
    m = E.load_1m(E.EXEC[sp["side"]])
    j = E.entry_index(m, t, delay)
    ok &= j >= 0
    return t[ok], j[ok]


@nb.njit(cache=True)
def seq(eb, ec, Xrow):
    took = np.empty(len(eb), np.int64)
    n, free = 0, -1
    for p in range(len(eb)):
        if eb[p] <= free:
            continue
        took[n] = p
        n += 1
        free = Xrow[ec[p]]
    return took[:n]


def trades_from_entries(side, x, j, cost=0.0):
    m = E.load_1m(E.EXEC[side])
    if len(j) == 0:
        return pd.DataFrame(columns=["entry_ns", "exit_ns", "ret", "kind", "beyond"])
    uj = np.unique(j)
    r, xx, k, bey = E.exit_table(E.EXEC[side], uj)
    ec = np.searchsorted(uj, j)
    took = seq(j.astype(np.int64), ec.astype(np.int64), xx[x].astype(np.int64))
    q = ec[took]
    return pd.DataFrame({"entry_ns": m["ns"][j[took]], "exit_ns": m["ns"][xx[x, q]], "ret": r[x, q].astype(float) - 2 * cost,
                         "kind": k[x, q], "beyond": bey[q]})


def sim(sp, offs=(0, 0, 0), lo=W["Y"][0], hi=W["Y"][1], delay=0, cost=0.0):
    t, j = events(sp, offs, lo, hi, delay)
    return trades_from_entries(sp["side"], sp["x"], j, cost)


def wstats(tr, lo=None, hi=None):
    r = tr["ret"].to_numpy() if lo is None else tr.loc[(tr.entry_ns >= lo) & (tr.entry_ns < hi), "ret"].to_numpy()
    return E.stats(r)


def monthly(tr):
    if len(tr) == 0:
        return pd.Series(dtype=float)
    mon = pd.to_datetime(tr.entry_ns, utc=True).dt.tz_convert(E.ET).dt.strftime("%Y-%m")
    return tr.groupby(mon.to_numpy())["ret"].apply(lambda r: float(np.prod(1 + r) - 1))


_POOL = {}


def pool(side, lo, hi):
    key = (side, lo, hi)
    if key not in _POOL:
        m = E.load_1m(E.EXEC[side])
        elig = np.flatnonzero(m["window"] & m["enter"] & (m["ns"] >= lo) & (m["ns"] < min(hi, E.END_NS)))
        r, x, k, bey = E.exit_table(E.EXEC[side], elig)
        cell = m["month"][elig] * 24 + m["khour"][elig]
        _POOL[key] = (elig, r, x, cell)
    return _POOL[key]


def rand_null(sp, lo, hi, draws=200, j=None):
    """같은 (월 × 한국 시각 1시간) 칸 분포의 무작위 진입 → 같은 청산 순차 누적 draws개."""
    if j is None:
        _, j = events(sp, (0, 0, 0), lo, hi)
    elig, r, x, cell = pool(sp["side"], lo, hi)
    m = E.load_1m(E.EXEC[sp["side"]])
    want = m["month"][j] * 24 + m["khour"][j]
    order = np.argsort(cell, kind="stable")
    cs = cell[order]
    rng = np.random.default_rng(zlib.crc32(f"{describe(sp)}|{lo}|{hi}".encode()))
    uc, cnt = np.unique(want, return_counts=True)
    out = np.empty(draws)
    Xrow = x[sp["x"]].astype(np.int64)
    for d in range(draws):
        picks = []
        for c, n in zip(uc, cnt):
            a, b = np.searchsorted(cs, c, "left"), np.searchsorted(cs, c, "right")
            if b > a:
                picks.append(order[a + rng.integers(0, b - a, n)])
        if not picks:
            out[d] = 0.0
            continue
        q = np.sort(np.concatenate(picks))
        took = seq(elig[q].astype(np.int64), q.astype(np.int64), Xrow)
        out[d] = np.prod(1 + r[sp["x"], q[took]].astype(float)) - 1
    return out


def atom_neighbors(a):
    s = E.ATOMS[a]
    out = []
    for b, t in enumerate(E.ATOMS):
        if t[0] != s[0] or t[1] != s[1] or b == a:
            continue
        if s[0] == "RUN" and abs(t[2] - s[2]) == 1:
            out.append(b)
        elif s[0] == "CNT" and t[2] == s[2] and abs(E.CNT_NM.index(t[2:]) - E.CNT_NM.index(s[2:])) == 1:
            out.append(b)
        elif s[0] == "RISE" and ((t[2] == s[2] and abs(E.RISE_R.index(t[3]) - E.RISE_R.index(s[3])) == 1)
                                 or (t[3] == s[3] and abs(E.RISE_N.index(t[2]) - E.RISE_N.index(s[2])) == 1)):
            out.append(b)
    return out


def neighbors(sp):
    out = []
    i, s, d = E.EXITS[sp["x"]]
    for di in (-1, 1):
        if 0 <= i + di < len(E.TP):
            out.append({**sp, "x": E.EXITS.index((i + di, s, d))})
    for key in ("a", "sb", "sc"):
        g = sp[key]
        if g < 0:
            continue
        tg, ag = divmod(g, E.NA)
        for nb_ in atom_neighbors(ag):
            out.append({**sp, key: tg * E.NA + nb_})
    return out


def offsets_for(sp):
    used = tfs_used(sp)
    o2 = (0, 1) if 2 in used else (0,)
    o3 = (0, 1, 2) if 3 in used else (0,)
    return [(0, a, b) for a in o2 for b in o3]


def gates(sp, split):
    lo, hi = W["H2"] if split == "A" else W["Q4"]
    tr = sim(sp, lo=lo, hi=hi)
    st = wstats(tr)
    q4 = wstats(sim(sp, lo=W["Q4"][0], hi=W["Q4"][1]))
    null = rand_null(sp, lo, hi)
    pct = float((null < st["cum"]).mean() * 100 + (null == st["cum"]).mean() * 50)
    nbs = neighbors(sp)
    nb_pos = [wstats(sim(n, lo=lo, hi=hi))["mean"] for n in nbs]
    nb_frac = float(np.mean([v > 0 for v in nb_pos if np.isfinite(v)])) if nb_pos else np.nan
    mon = monthly(tr)
    d1 = wstats(sim(sp, lo=lo, hi=hi, delay=1))
    c1 = wstats(sim(sp, lo=lo, hi=hi, cost=0.001))
    offs = offsets_for(sp)
    off_cum = [wstats(sim(sp, offs=o, lo=lo, hi=hi))["cum"] for o in offs]
    g = {"G1": st["cum"] > 0 and st["mean"] > 0, "G2": st["t"] >= 1.5, "G3": q4["n"] > 0 and q4["mean"] > 0,
         "G4": pct >= 90, "G5": nb_frac >= 0.5, "G6": len(mon) > 0 and (mon > 0).mean() >= 0.6,
         "G7": d1["cum"] > 0, "G8": c1["cum"] > 0, "G9": min(off_cum) > 0}
    yy = wstats(sim(sp))
    return dict(split=split, spec=describe(sp), **{f"conf_{k}": v for k, v in st.items()}, q4_n=q4["n"], q4_cum=q4["cum"],
                q4_mean=q4["mean"], null_pct=pct, null_med=float(np.median(null)), nb_n=len(nbs), nb_frac=nb_frac,
                months_pos=float((mon > 0).mean()) if len(mon) else np.nan, delay1_cum=d1["cum"], cost01_cum=c1["cum"],
                off_worst=float(min(off_cum)), off_mean=float(np.mean(off_cum)), n_off=len(offs),
                y_n=yy["n"], y_cum=yy["cum"], **g, passed=int(sum(g.values())), all_pass=all(g.values()))


def run_gates():
    z = np.load(E.RESULTS / "grid_merged.npz")
    rows, trades = [], []
    for split, key in (("A", "top_A"), ("B", "top_B")):
        ids = z[f"{key}_i"][:20]
        for rank, i in enumerate(ids, 1):
            sp = spec_from_id(i)
            r = gates(sp, split)
            r.update(rank=rank, id=int(i), score=float(z[f"{key}_s"][rank - 1]))
            rows.append(r)
            print(split, rank, r["spec"], "통과", r["passed"], flush=True)
            if rank <= 3:
                tr = sim(sp)
                tr["split"], tr["rank"], tr["spec"] = split, rank, r["spec"]
                trades.append(tr)
    pd.DataFrame(rows).to_csv(E.RESULTS / "gates.csv", index=False, encoding="utf-8-sig")
    pd.concat(trades).to_csv(E.RESULTS / "finalists_trades.csv", index=False, encoding="utf-8-sig")
    # 이동 전방
    wf = {}
    for key in ("trail", "cumul"):
        w = z[f"wf_{key}"]
        rows = []
        for mth in range(3, 12):
            if np.isfinite(w[mth, 0]):
                sp = spec_from_id(int(w[mth, 1]))
                lo = T(f"2026-{mth + 1:02d}-01") if mth else W["Y"][0]
                hi = T(f"2026-{mth + 2:02d}-01") if mth < 11 else E.END_NS
                st = wstats(sim(sp, lo=lo, hi=hi))
                rows.append(dict(month=f"2026-{mth + 1:02d}", spec=describe(sp), score=float(w[mth, 0]),
                                 grid_ret=float(np.expm1(w[mth, 2])), grid_n=int(w[mth, 3]), fresh_ret=st["cum"], fresh_n=st["n"]))
            else:
                rows.append(dict(month=f"2026-{mth + 1:02d}", spec="(없음)", fresh_ret=0.0, fresh_n=0))
        r = np.array([x["fresh_ret"] for x in rows])
        wf[key] = dict(rows=rows, cum=float(np.prod(1 + r) - 1), cum_q4=float(np.prod(1 + r[-3:]) - 1),
                       months_pos=int((r > 0).sum()))
    json.dump(wf, open(E.RESULTS / "wf.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    rel = []
    for key, lab in (("A", "H1 점수 → H2"), ("B", "Q3 점수 → Q4")):
        r = z[f"rel_{key}"]
        for b in range(len(G.BINS) - 1):
            rel.append(dict(split=lab, bin=f"{G.BINS[b]:g}~{G.BINS[b + 1]:g}", configs=int(r[b, 0]),
                            conf_traded=int(r[b, 2]), conf_pos=int(r[b, 1]),
                            pos_share=float(r[b, 1] / r[b, 2]) if r[b, 2] else np.nan))
    pd.DataFrame(rel).to_csv(E.RESULTS / "reliability.csv", index=False, encoding="utf-8-sig")
    t = z["tot"]
    json.dump(dict(configs=int(t[0]), n2026_ge20=int(t[1]), pos2026_of_ge20=int(t[2]), h2_pos=int(t[3]), h2_n5=int(t[4]),
                   q4_pos=int(t[5]), q4_n5=int(t[6]), all3_pos=int(t[7])),
              open(E.RESULTS / "totals.json", "w"), indent=1)


def user_specs():
    """본안 360줄(BRIEF §6)."""
    out = []
    for tf_i, tf in enumerate(E.TFS):
        for k in range(2, 7):
            for color, side in (("r", "S"), ("g", "S"), ("r", "L")):
                a = E.ATOMS.index(("RUN", color, k))
                for s in (0, 2):     # 손절 없음·3%
                    for d in range(4):
                        x = E.EXITS.index((E.TP.tolist().index(0.03), s, d))
                        out.append(dict(a=tf_i * E.NA + a, sb=-1, sc=-1, ctx=0, side=side, x=x))
    return out


def run_user():
    rows = []
    for sp in user_specs():
        tr = sim(sp)
        r = dict(spec=describe(sp))
        for k in ("Y", "H1", "H2", "Q3", "Q4"):
            st = wstats(tr, *W[k])
            r[f"{k}_n"], r[f"{k}_cum"] = st["n"], st["cum"]
        r["Y_mean"], r["Y_win"] = wstats(tr)["mean"], wstats(tr)["win"]
        r["tp_share"] = float((tr.kind == 1).mean()) if len(tr) else np.nan
        null = rand_null(sp, *W["Y"], draws=200)
        r["null_pct_Y"] = float((null < r["Y_cum"]).mean() * 100)
        r["null_med_Y"] = float(np.median(null))
        y25 = wstats(sim(sp, lo=W["Y25"][0], hi=W["Y25"][1]))
        bear = wstats(sim(sp, lo=W["BEAR25"][0], hi=W["BEAR25"][1]))
        r.update(Y25_n=y25["n"], Y25_cum=y25["cum"], BEAR25_n=bear["n"], BEAR25_cum=bear["cum"])
        rows.append(r)
        print(r["spec"], round(r["Y_cum"], 3), round(r["null_pct_Y"]), flush=True)
    pd.DataFrame(rows).to_csv(E.RESULTS / "user_table.csv", index=False, encoding="utf-8-sig")


def run_base():
    rows = []
    for side in E.SIDES:
        m = E.load_1m(E.EXEC[side])
        for x in range(E.NX):
            r = dict(side=side, exit=E.EXIT_NAMES[x])
            for k in ("Y", "H1", "H2", "Q3", "Q4"):
                lo, hi = W[k]
                elig, rr, xx, cell = pool(side, lo, hi)
                took = seq(elig.astype(np.int64), np.arange(len(elig), dtype=np.int64), xx[x].astype(np.int64))
                st = E.stats(rr[x, took].astype(float))
                r[f"{k}_n"], r[f"{k}_cum"], r[f"{k}_mean"] = st["n"], st["cum"], st["mean"]
            rows.append(r)
        for k in ("Y", "H1", "H2", "Q3", "Q4", "Y25", "BEAR25"):
            lo, hi = W[k]
            sel = np.flatnonzero((m["ns"] >= lo) & (m["ns"] < hi))
            rows.append(dict(side=side, exit=f"보유 {k}", **{f"{k}_cum": float(m["c"][sel[-1]] / m["o"][sel[0]] - 1)}))
    pd.DataFrame(rows).to_csv(E.RESULTS / "baselines.csv", index=False, encoding="utf-8-sig")


def run_overfit():
    from gbrc import overfit
    z = np.load(E.RESULTS / "grid_merged.npz")
    samp = z["sample"]
    ids = samp[:, 0].astype(np.int64)
    ok = samp[:, 1] >= 20                                   # 2026 거래 20건 이상
    rng = np.random.default_rng(20261211)
    pick = rng.choice(ids[ok], min(20000, ok.sum()), replace=False)
    chosen = [int(z["top_A_i"][0]), int(z["top_B_i"][0])]
    allids = np.r_[chosen, pick]
    weeks = pd.date_range("2026-01-05", "2026-12-14", freq="W-MON", tz=E.ET)
    wk_ns = weeks.as_unit("ns").asi8
    Rw = np.zeros((len(wk_ns) - 1 + 1, len(allids)))
    for c, i in enumerate(allids):
        tr = sim(spec_from_id(i))
        if len(tr):
            w = np.searchsorted(wk_ns, tr.entry_ns.to_numpy(), "right")
            lg = np.bincount(w, weights=np.log1p(tr.ret.to_numpy()), minlength=Rw.shape[0])
            Rw[:, c] = np.expm1(lg[:Rw.shape[0]])
        if c % 2000 == 0:
            print("overfit", c, flush=True)
    np.save(E.RESULTS / "overfit_weekly.npy", Rw.astype(np.float32))
    out = {"weeks": int(Rw.shape[0]), "configs": int(Rw.shape[1]), "sample_from": int(ok.sum())}
    for k, ch in (("A", 0), ("B", 1)):
        out[k] = overfit.report_line(Rw, ch, generation=5)
    pbo = overfit.cscv_pbo(Rw, 8)
    out["pbo"] = pbo
    json.dump(out, open(E.RESULTS / "overfit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(out, flush=True)


if __name__ == "__main__":
    {"gates": run_gates, "user": run_user, "base": run_base, "overfit": run_overfit}[sys.argv[1]]()
