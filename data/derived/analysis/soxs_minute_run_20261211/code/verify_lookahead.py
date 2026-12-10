"""미래정보·인과·논리 감사(반박 검증, 2026-12-11). 엔진·grid·finalists를 고치지 않고 불러서 잰다.

1. 자르기 시험: 2026 무작위 40개 + 표적 시각(정규장 종가 직후·04:00 정리 봉·12/06 20:00 경계)에서 1분봉 원자료를 자르고
   load_1m → 봉(1m, 2m off0·1, 3m off0·1·2) → 원자 상태·사건 → 시점 상태 → SOXX 맥락을 다시 계산해,
   끝 시각 ≤ 자른 시각인 값이 자르지 않은 계산과 같은지 본다.
2. 진입·청산 인과: 모든 사건 시각의 진입 봉 시작 ≥ 방아쇠 시각(+지연), 청산 봉 ≥ 진입 봉, 기한 앞 봉, 독립 무차별 재계산,
   청산 봉 끝에서 자료를 자른 뒤 같은 청산이 나오는지.
3. 선택 창: cid/decode 왕복, 합성 자료와 '미래 달 교란'으로 Tracker의 고정 분할 A·B·이동 전방이 앞 달만 쓰는지.
4. 달 귀속·순차: grid 상위 20(A·B) 달별 (n, Σlog)를 finalists.sim 재계산과 맞춤, 대상 거래표의 재진입 규칙.
5. 기타: 맥락(SOXX 종가) t == 종가 시각 경계, 달 경계에서 아직 안 끝난 거래의 선택 점수 누수, 시간대·반일장·격자·자료 끝.
결과: ../verify/lookahead_audit.json, ../verify/lookahead_cuts.csv
사용: py verify_lookahead.py
"""
import json
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

os.environ.pop("GRID_TAG", None)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

OUTD = E.ROOT / "verify"
SYMS = ("SOXS", "SOXL", "SOXX")
TFOFF = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2))
NS = E.NS_MIN
T = lambda s: pd.Timestamp(s, tz=E.ET).value
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

# ------------------------------------------------------------------ 원자료 + read_parquet 가로채기
_orig_read = pd.read_parquet
RAW = {s: _orig_read(E.CACHE / f"m1_{s}.parquet").sort_values("start").reset_index(drop=True) for s in SYMS}
RAW_NS = {s: RAW[s]["start"].dt.as_unit("ns").astype("int64").to_numpy() for s in SYMS}
CUT = {"v": None}


def _fake_read(path, *a, **k):
    sym = Path(path).stem.replace("m1_", "")
    if CUT["v"] is None:
        return RAW[sym].copy()
    keep = RAW_NS[sym] + NS <= CUT["v"]           # 자른 시각까지 끝난 1분봉만
    return RAW[sym][keep].copy()


def build(cut, syms=SYMS):
    pd.read_parquet = _fake_read
    try:
        CUT["v"] = cut
        E._M1.clear()
        ms = {s: E.load_1m(s) for s in syms}
    finally:
        pd.read_parquet = _orig_read
    sets = {}
    for tf, off in TFOFF:
        b = E.tf_bars(tf, off)
        S, EV = E.atom_states(b)
        sets[(tf, off)] = (b, S, EV)
    cl, below = E.soxx_regime()
    px, _ = E.auction_price(ms["SOXX"], cl)
    return ms, sets, (cl, below, px)


def compare_cut(cut, F, Tr, rng):
    msF, setsF, regF = F
    msT, setsT, regT = Tr
    row = dict(cut_utc=str(pd.Timestamp(cut, tz="UTC")), cut_et=str(pd.Timestamp(cut, tz="UTC").tz_convert(E.ET)))
    bad = 0
    # 1분봉 배열(자른 자료의 모든 봉 = 다 끝난 봉)
    for s in SYMS:
        mT, mF = msT[s], msF[s]
        n = mT["n"]
        ok = all(np.array_equal(mT[k], mF[k][:n]) for k in ("ns", "o", "h", "l", "c", "enter", "window", "kend", "month"))
        row[f"m1_{s}_n"] = n
        row[f"m1_{s}_ok"] = bool(ok)
        bad += not ok
    # 봉·상태·사건(끝 ≤ 자른 시각)
    Q = [np.array([cut]), cut - rng.integers(0, 3 * 1440 * NS, 300)]
    for key in TFOFF:
        bF = setsF[key][0]
        lo = np.searchsorted(bF["end"], cut - 3 * 1440 * NS, "left")
        hi = np.searchsorted(bF["end"], cut, "right")
        Q.append(bF["end"][lo:hi])
    Q = np.unique(np.concatenate(Q))
    for key in TFOFF:
        (bF, SF, EF), (bT, ST, ET_) = setsF[key], setsT[key]
        kF = np.searchsorted(bF["end"], cut, "right")
        kT = np.searchsorted(bT["end"], cut, "right")
        ok = kF == kT
        if ok:
            ok = all(np.array_equal(bT[k][:kT], bF[k][:kF]) for k in ("start", "end", "o", "h", "l", "c"))
            ok = ok and np.array_equal(ST[:kT], SF[:kF]) and np.array_equal(ET_[:kT], EF[:kF])
        aF = E.asof_states(bF, SF, Q)
        aT = E.asof_states(bT, ST, Q)
        ok_asof = np.array_equal(aF, aT)
        tag = f"{key[0]}m{key[1]}"
        row[f"bars_{tag}_n"] = int(kF)
        row[f"bars_{tag}_ok"] = bool(ok)
        row[f"asof_{tag}_ok"] = bool(ok_asof)
        bad += (not ok) + (not ok_asof)
    # SOXX 맥락: 종가 봉([cl, cl+1분))이 다 끝난 종가만 같아야 한다
    clF, belF, pxF = regF
    clT, belT, pxT = regT
    done = clF + NS <= cut
    nd = int(done.sum())
    iT = np.searchsorted(clT, clF[done])
    ok_reg = (len(clT) >= nd) and np.array_equal(clT[:nd], clF[:nd]) and np.array_equal(belT[:nd], belF[:nd]) \
        and np.allclose(pxT[:nd], pxF[:nd], rtol=0, atol=0)
    row["regime_closes_done"] = nd
    row["regime_done_ok"] = bool(ok_reg)
    bad += not ok_reg
    # 종가 시각 ≤ 자른 시각 < 종가 봉 끝: 엔진은 이 종가를 '알려진 값'으로 쓴다(trigger_data의 searchsorted right)
    edge = (clF <= cut) & (clF + NS > cut)
    row["regime_edge_close"] = int(edge.sum())
    if edge.any():
        i = int(np.flatnonzero(edge)[0])
        j = int(np.searchsorted(clT, clF[i]))
        row["edge_px_full"] = float(pxF[i])
        row["edge_px_trunc"] = float(pxT[j]) if j < len(clT) and clT[j] == clF[i] else np.nan
        row["edge_below_full"] = bool(belF[i])
        row["edge_below_trunc"] = bool(belT[j]) if j < len(clT) and clT[j] == clF[i] else None
    # 시점 맥락(trigger_data 방식) — 질의 t ≤ cut
    def reg_at(cl, bel, t):
        ci = np.searchsorted(cl, t, "right") - 1
        return np.where(ci >= 0, bel[np.maximum(ci, 0)], False)
    mis = reg_at(clF, belF, Q) != reg_at(clT, belT, Q)
    row["regime_asof_mismatch"] = int(mis.sum())
    row["regime_asof_mismatch_only_edge"] = bool(np.all(np.isin(Q[mis], clF[edge]))) if mis.any() else True
    row["bad"] = int(bad)
    return row


# ------------------------------------------------------------------ 1. 자르기 시험
log("전체 계산")
FULL = build(None)
msF, setsF, regF = FULL
rng = np.random.default_rng(20261211)
lo26, hi26 = T("2026-01-05"), E.END_NS
cuts = [("random", int(c)) for c in np.sort(rng.integers(lo26, hi26, 40))]
cl26 = regF[0][(regF[0] >= lo26) & (regF[0] < hi26)]
pick_cl = list(rng.choice(cl26, 6, replace=False))
half = [c for c in cl26 if pd.Timestamp(c, tz="UTC").tz_convert(E.ET).hour != 16]
pick_cl += half[:2]
for c in pick_cl:
    cuts.append(("close_exact", int(c)))
    cuts.append(("close_+30s", int(c) + 30_000_000_000))
for d in ("2026-02-10", "2026-03-09", "2026-07-15", "2026-11-03"):
    cuts.append(("0400_+30s", T(d + " 04:00:30")))
    cuts.append(("0401", T(d + " 04:01")))
cuts.append(("sip_night_boundary", T("2026-12-06 20:00:30")))
cuts.append(("dst_spring", T("2026-03-08 21:01:20")))
cuts.append(("dst_fall", T("2026-11-01 20:02:40")))
rows = []
for kind, c in cuts:
    Tr = build(c)
    r = compare_cut(c, FULL, Tr, rng)
    r["kind"] = kind
    rows.append(r)
    log(kind, r["cut_et"], "bad", r["bad"], "edge", r["regime_edge_close"], "asof_mis", r["regime_asof_mismatch"])
    del Tr
cutdf = pd.DataFrame(rows)
cutdf.to_csv(OUTD / "lookahead_cuts.csv", index=False, encoding="utf-8-sig")
E._M1.clear()
FULL = build(None)
msF, setsF, regF = FULL
AUD = {"truncation": dict(
    cuts=len(cutdf), random_cuts=int((cutdf.kind == "random").sum()),
    cuts_with_any_mismatch=int((cutdf.bad > 0).sum()),
    random_cuts_with_mismatch=int(((cutdf.bad > 0) & (cutdf.kind == "random")).sum()),
    regime_asof_mismatch_total=int(cutdf.regime_asof_mismatch.sum()),
    close_exact_cuts_px_differs=int(((cutdf.kind == "close_exact") & (cutdf.edge_px_full != cutdf.edge_px_trunc)).sum())
    if "edge_px_full" in cutdf else 0,
    close_exact_cuts_below_differs=int(((cutdf.kind == "close_exact") & (cutdf.edge_below_full != cutdf.edge_below_trunc)).sum())
    if "edge_below_full" in cutdf else 0,
)}
log("자르기 끝", AUD["truncation"])

# ------------------------------------------------------------------ 2a. 진입 인과(모든 사건 시각)
ent = {}
for (tf, off) in ((1, 0), (2, 0), (3, 0)):
    b, S, EV = setsF[(tf, off)]
    sel = EV.any(1) & (b["end"] >= E.Y2026) & (b["end"] < E.END_NS)
    t = b["end"][sel]
    for sd in E.SIDES:
        m = msF[E.EXEC[sd]]
        for dl in (0, 1, 2, 5):
            j = E.entry_index(m, t, dl)
            ok = j >= 0
            jj = j[ok]
            tt = t[ok] + dl * NS
            ent[f"{tf}m_{sd}_d{dl}"] = dict(
                events=int(len(t)), filled=int(ok.sum()),
                entry_before_trigger=int((m["ns"][jj] < tt).sum()),
                entry_later_than_5m=int((m["ns"][jj] >= tt + E.FILL_NS).sum()),
                entry_on_fixed_0400=int((~m["enter"][jj]).sum()),
                entry_outside_kst_window=int((~m["window"][jj]).sum()),
                entry_at_or_after_END=int((m["ns"][jj] >= E.END_NS).sum()),
                # 놓친 진입: 같은 5분 창에 진입 가능 봉이 있는데 -1
                missed=int(0))
            # 놓친 진입(미체결로 판정됐지만 [tt, tt+5분)에 진입 가능 봉이 있는 경우)
            miss = 0
            nf = np.flatnonzero(~ok)
            if len(nf):
                tq = t[nf] + dl * NS
                a = np.searchsorted(m["ns"], tq, "left")
                bnd = np.searchsorted(m["ns"], tq + E.FILL_NS, "left")
                elig = m["enter"] & m["window"] & (m["ns"] < E.END_NS)
                ce = np.r_[0, np.cumsum(elig)]
                miss = int(((ce[bnd] - ce[a]) > 0).sum())
            ent[f"{tf}m_{sd}_d{dl}"]["missed"] = miss
AUD["entry_causality"] = ent
log("진입 인과 끝")

# ------------------------------------------------------------------ 2b. 청산 인과(2026 전 진입 가능 봉 × 112)
cl_all = E.session_closes()
TPc = E.TP.astype(np.float32)


def deadlines(m, j):
    t0_ = m["ns"][j]
    i0 = np.searchsorted(cl_all, t0_, "right")
    kend = m["kend"][j]
    return np.stack([np.minimum(t0_ + 60 * NS, kend), kend, cl_all[i0], cl_all[i0 + 1]], 1)


exit_chk = {}
for sd in E.SIDES:
    m = msF[E.EXEC[sd]]
    elig = np.flatnonzero(m["window"] & m["enter"] & (m["ns"] >= E.Y2026) & (m["ns"] < E.END_NS))
    c = dict(entries=int(len(elig)), x_before_entry=0, x_start_after_deadline=0, tp_kind_wrong_ret=0,
             tp_bar_not_touching=0, sl_bar_not_touching=0, sl_ret_above_stop=0, deadline_bar_not_last=0,
             auction_bar_start_eq_close=0, kind0_beyond_data=0)
    for k0 in range(0, len(elig), 20000):
        j = elig[k0:k0 + 20000]
        r, x, k, bey = E.exit_table(E.EXEC[sd], j)
        dts = deadlines(m, j)
        e = m["o"][j]
        for col, (i, s, d) in enumerate(E.EXITS):
            X = x[col].astype(np.int64)
            kk = k[col]
            c["x_before_entry"] += int((X < j).sum())
            dl = dts[:, d]
            st = m["ns"][X]
            if d >= 2:
                c["x_start_after_deadline"] += int((st > dl).sum())
                c["auction_bar_start_eq_close"] += int(((st == dl) & (kk != 0)).sum())   # 목표·손절은 종가 봉 전이어야
            else:
                c["x_start_after_deadline"] += int((st >= dl).sum() - ((st >= dl) & (X == j)).sum())
            t1 = kk == 1
            c["tp_kind_wrong_ret"] += int((r[col][t1] != TPc[i]).sum())
            c["tp_bar_not_touching"] += int((m["h"][X[t1]] < e[t1] * (1 + E.TP[i]) * E.TOUCH).sum())
            t2 = kk == 2
            if t2.any():
                c["sl_bar_not_touching"] += int((m["l"][X[t2]] > e[t2] * (1 - E.SL[s])).sum())
                c["sl_ret_above_stop"] += int((r[col][t2] > -E.SL[s] + 1e-6).sum())
            t0k = (kk == 0) & (d < 2)
            nxt = np.minimum(X[t0k] + 1, m["n"] - 1)
            c["deadline_bar_not_last"] += int(((m["ns"][nxt] < dl[t0k]) & (nxt != X[t0k]) & (X[t0k] != j[t0k])).sum())
            c["kind0_beyond_data"] += int(((kk == 0) & (dl > E.END_NS)).sum())
        del r, x, k
    exit_chk[sd] = c
    log("청산 표 검사", sd, c)


def brute(m, j, col, dts_row):
    """독립 재계산(엔진 안 씀): 진입 j, 청산 col → (수익, 청산 봉, 종류)."""
    i, s, d = E.EXITS[col]
    e = m["o"][j]
    dl = dts_row[d]
    L = max(int(np.searchsorted(m["ns"], dl, "left")) - 1, j)
    hh, ll = m["h"][j:L + 1], m["l"][j:L + 1]
    tpx = e * (1 + E.TP[i]) * E.TOUCH
    th = np.flatnonzero(hh >= tpx)
    th = j + th[0] if len(th) else None
    sh = None
    if s > 0:
        q = np.flatnonzero(ll <= e * (1 - E.SL[s]))
        sh = j + q[0] if len(q) else None
    if sh is not None and (th is None or sh <= th):
        return min(m["o"][sh], e * (1 - E.SL[s])) / e - 1, sh, 2
    if th is not None:
        return E.TP[i], th, 1
    if d >= 2:
        a = int(np.searchsorted(m["ns"], dl, "left"))
        if a < m["n"] and m["ns"][a] == dl:
            return m["o"][a] / e - 1, a, 0
        return m["c"][a - 1] / e - 1, max(a - 1, j), 0
    return m["c"][L] / e - 1, L, 0


def slice_m(m, n):
    return {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in m.items()} | {"n": n}


brute_res, trunc_res = {}, {}
for sd in E.SIDES:
    sym = E.EXEC[sd]
    m = msF[sym]
    elig = np.flatnonzero(m["window"] & m["enter"] & (m["ns"] >= E.Y2026) & (m["ns"] < E.END_NS))
    js = np.sort(rng.choice(elig, 1500, replace=False))
    r, x, k, _ = E.exit_table(sym, js)
    mism = 0
    DT = deadlines(m, js)
    for q, j in enumerate(js):
        for col in range(E.NX):
            br, bx, bk = brute(m, j, col, DT[q])
            if not (abs(br - r[col, q]) < 2e-6 and bx == x[col, q] and bk == k[col, q]):
                mism += 1
    brute_res[sd] = dict(entries=1500, cells=1500 * E.NX, mismatches=mism)
    # 청산 봉 끝에서 자른 뒤 같은 청산인가(청산이 청산 봉 뒤 자료를 보지 않는가)
    pairs = [(int(js[q]), int(rng.integers(0, E.NX))) for q in rng.choice(len(js), 300, replace=False)]
    full_out = {(j, col): (float(r[col, np.searchsorted(js, j)]), int(x[col, np.searchsorted(js, j)]),
                           int(k[col, np.searchsorted(js, j)])) for j, col in pairs}
    tm = 0
    for (j, col), (fr, fx, fk) in full_out.items():
        E._M1[sym] = slice_m(m, fx + 1)
        rr, xx, kk, _ = E.exit_table(sym, np.array([j]))
        if not (rr[col, 0] == np.float32(fr) and xx[col, 0] == fx and kk[col, 0] == fk):
            tm += 1
    E._M1[sym] = m
    trunc_res[sd] = dict(pairs=len(full_out), mismatches=tm)
    log("무차별·청산 자르기", sd, brute_res[sd], trunc_res[sd])
AUD["exit_causality"] = dict(table_checks=exit_chk, brute_force=brute_res, truncate_at_exit_bar=trunc_res)

# ------------------------------------------------------------------ 3. 설정 번호·선택 창
import grid as G  # noqa: E402

lens = [len(G.combos(a)) for a in range(3 * E.NA)]
ids = rng.integers(0, int(G.cid(3 * E.NA - 1, G.STRIDE - 1, 2, 1, E.NX - 1)) + 1, 2_000_000)
rt_bad = sum(int(G.cid(*G.decode(i))) != int(i) for i in ids[:200000])
tup = [(int(rng.integers(0, 168)), int(rng.integers(0, G.STRIDE)), int(rng.integers(0, 3)), int(rng.integers(0, 2)),
        int(rng.integers(0, E.NX))) for _ in range(100000)]
rt_bad2 = sum(G.decode(G.cid(*u)) != u for u in tup)
corner = [(0, 0, 0, 0, 0), (167, max(lens) - 1, 2, 1, 111), (55, 3290, 1, 0, 57), (56, 0, 0, 1, 0)]
rt_bad3 = sum(G.decode(G.cid(*u)) != u for u in corner)
AUD["config_id"] = dict(combos_min=min(lens), combos_max=max(lens), stride=G.STRIDE, patterns_total=int(sum(lens) * 3),
                        brief_patterns=1655856, configs_total=int(sum(lens) * 3 * 2 * E.NX),
                        cid_decode_roundtrip_fail=rt_bad, decode_cid_roundtrip_fail=rt_bad2 + rt_bad3,
                        max_cid=int(G.cid(167, max(lens) - 1, 2, 1, 111)))
# 같은 분봉 다른 계열만인가, 다른 분봉 원자는 그 분봉인가
fam_bad = 0
for a in range(168):
    ta, aa = divmod(a, E.NA)
    for sb, sc in G.combos(a):
        for g in (sb, sc):
            if g >= 0 and g // E.NA == ta and E.ATOMS[g % E.NA][0] == E.ATOMS[aa][0]:
                fam_bad += 1
AUD["config_id"]["same_tf_same_family_states"] = fam_bad


def synth_tracker(o):
    tr = G.Tracker()
    C = o.shape[0] // (2 * E.NX)
    ids_ = np.arange(o.shape[0], dtype=np.int64).reshape(C, 2, E.NX)
    tr.add(o.reshape(C, 2, E.NX, G.MONTHS, 4).astype(np.float32), ids_)
    return tr


def rand_o(n, rng_):
    nn = rng_.integers(0, 40, (n, G.MONTHS)).astype(float)
    mu = rng_.normal(0, 0.01, (n, G.MONTHS))
    sd = 0.02
    S = nn * mu
    Q = nn * (mu ** 2 + sd ** 2)
    L = nn * (mu - sd ** 2 / 2)
    return np.stack([nn, S, Q, L], -1)


o = rand_o(2 * E.NX * 40, np.random.default_rng(1))
base = synth_tracker(o)
pert = {}
for k_from in (3, 6, 9, 11):
    o2 = o.copy()
    o2[:, k_from:, :] = rand_o(o.shape[0], np.random.default_rng(100 + k_from))[:, k_from:, :]
    p = synth_tracker(o2)
    wf_same = all(np.array_equal(base.wf[key][mth, :2], p.wf[key][mth, :2], equal_nan=True)
                  for key in ("trail", "cumul") for mth in range(3, k_from + 1))
    A_same = np.array_equal(base.top["A"][1], p.top["A"][1]) if k_from >= 6 else None
    B_same = np.array_equal(base.top["B"][1], p.top["B"][1]) if k_from >= 9 else None
    pert[f"perturb_months_ge_{k_from}"] = dict(wf_picks_up_to_month_unchanged=bool(wf_same), A_top_unchanged=A_same,
                                               B_top_unchanged=B_same)
# 반대로 앞 달을 바꾸면 고른 결과가 바뀌는지(검사가 무딘지 확인)
o3 = o.copy()
o3[:, :6, :] = rand_o(o.shape[0], np.random.default_rng(7))[:, :6, :]
p3 = synth_tracker(o3)
pert["control_perturb_H1_changes_A"] = bool(not np.array_equal(base.top["A"][1], p3.top["A"][1]))
AUD["selection_windows"] = pert
log("선택 창", pert)

# ------------------------------------------------------------------ 4. 달 귀속·순차(grid ↔ finalists.sim)
import finalists as F  # noqa: E402

F._BARS[(0, 0, 0)] = ({tf: setsF[(tf, 0)][0] for tf in E.TFS}, {tf: setsF[(tf, 0)][1] for tf in E.TFS},
                      {tf: setsF[(tf, 0)][2] for tf in E.TFS})
z = np.load(E.RESULTS / "grid_merged.npz")
ET_Z = ZoneInfo(E.ET)
mstart = [T(f"2026-{mm:02d}-01") for mm in range(1, 13)] + [E.END_NS]


def mon_idx(ns):
    return np.searchsorted(np.array(mstart[:12]), ns, "right") - 1


attr = []
for key in ("A", "B"):
    for rank in range(20):
        i = int(z[f"top_{key}_i"][rank])
        sp = F.spec_from_id(i)
        tr = F.sim(sp)
        og = z[f"top_{key}_o"][rank]
        mi = mon_idx(tr.entry_ns.to_numpy())
        n_m = np.bincount(mi, minlength=12)
        lg = np.bincount(mi, weights=np.log1p(tr.ret.to_numpy()), minlength=12)
        exit_m = mon_idx(tr.exit_ns.to_numpy())
        cut_m = 6 if key == "A" else 9
        sel_months = range(0, 6) if key == "A" else range(6, 9)
        in_sel = np.isin(mi, list(sel_months))
        attr.append(dict(split=key, rank=rank + 1, id=i, spec=F.describe(sp),
                         n_match=bool(np.array_equal(n_m, og[:, 0].astype(int))),
                         max_abs_dlog=float(np.max(np.abs(lg - og[:, 3]))),
                         sel_trades=int(in_sel.sum()),
                         sel_trades_exit_after_sel_window=int((in_sel & (exit_m >= cut_m)).sum()),
                         trades_exit_month_gt_entry_month=int((exit_m > mi).sum()), trades=int(len(tr))))
attr_df = pd.DataFrame(attr)
AUD["grid_vs_sim_monthly"] = dict(configs=len(attr_df), n_all_match=int(attr_df.n_match.sum()),
                                  max_abs_dlog=float(attr_df.max_abs_dlog.max()),
                                  sel_trades_total=int(attr_df.sel_trades.sum()),
                                  sel_trades_exit_after_window_total=int(attr_df.sel_trades_exit_after_sel_window.sum()),
                                  rows=attr)
log("달 귀속", AUD["grid_vs_sim_monthly"]["n_all_match"], AUD["grid_vs_sim_monthly"]["max_abs_dlog"])

# 이동 전방 고른 설정: 고를 때 쓴 앞 3달 거래 중 그 달 시작 뒤에 끝난 거래
wfl = []
for key in ("trail", "cumul"):
    w = z[f"wf_{key}"]
    for mth in range(3, 12):
        if not np.isfinite(w[mth, 0]):
            continue
        sp = F.spec_from_id(int(w[mth, 1]))
        tr = F.sim(sp)
        mi = mon_idx(tr.entry_ns.to_numpy())
        lo_m = mth - 3 if key == "trail" else 0
        sel = (mi >= lo_m) & (mi < mth)
        late = sel & (tr.exit_ns.to_numpy() >= mstart[mth])
        lr = tr.ret.to_numpy()[late]
        wfl.append(dict(key=key, month=mth + 1, spec=F.describe(sp), sel_trades=int(sel.sum()), sel_exit_in_or_after_month=int(late.sum()),
                        late_ret_sum=float(lr.sum())))
AUD["wf_open_trades_at_selection"] = wfl

# ------------------------------------------------------------------ 대상 거래표: 재현·인과·재진입
tg = json.load(open(OUTD / "targets.json", encoding="utf-8"))
name2g = {E.atom_name(E.TFS[g // E.NA], g % E.NA): g for g in range(168)}
tgt = {}
for nm, d in tg.items():
    sp = dict(a=name2g[d["trigger"]], sb=name2g[d["states"][0]] if len(d["states"]) > 0 else -1,
              sc=name2g[d["states"][1]] if len(d["states"]) > 1 else -1,
              ctx={"none": 0, "SOXX_below_EMA20": 1, "SOXX_ge_EMA20": 2}.get(d["context"], 0), side=d["side"],
              x=E.EXITS.index((E.TP.tolist().index(d["tp"]), E.SL.tolist().index(d["sl"]), E.DLS.index(d["deadline"]))))
    tt, jj = F.events(sp)
    tr = F.sim(sp)
    csv = pd.read_csv(OUTD / f"trades_{nm}.csv")
    ce = pd.to_datetime(csv.entry_utc, utc=True).astype("int64").to_numpy()
    cx = pd.to_datetime(csv.exit_utc, utc=True).astype("int64").to_numpy()
    m = msF[E.EXEC[d["side"]]]
    # 진입 봉 ↔ 그 진입을 만든 첫 방아쇠
    took_t = []
    for e_ns in tr.entry_ns.to_numpy():
        q = np.flatnonzero(m["ns"][jj] == e_ns)
        took_t.append(tt[q[0]])
    took_t = np.array(took_t)
    # 정정 맥락(종가 시각 == t 이면 그 종가 아직 모름 → 직전 종가)
    alt = None
    if sp["ctx"]:
        cl, below = F.REG
        B, S, EV = F.bars((0, 0, 0))
        ta, a = divmod(sp["a"], E.NA)
        b = B[E.TFS[ta]]
        ev = np.flatnonzero(EV[E.TFS[ta]][:, a] & (b["end"] >= F.W["Y"][0]) & (b["end"] < F.W["Y"][1]))
        t2 = b["end"][ev]
        ok = np.ones(len(t2), bool)
        for g in (sp["sb"], sp["sc"]):
            if g >= 0:
                tg_, ag = divmod(g, E.NA)
                ok &= E.asof_states(B[E.TFS[tg_]], S[E.TFS[tg_]][:, [ag]], t2)[:, 0]
        ci = np.searchsorted(cl, t2, "left") - 1
        blw = np.where(ci >= 0, below[np.maximum(ci, 0)], False)
        ok &= blw if sp["ctx"] == 1 else ~blw
        j2 = E.entry_index(m, t2, 0)
        ok &= j2 >= 0
        tr2 = F.trades_from_entries(d["side"], sp["x"], j2[ok])
        at_close = np.isin(t2, cl).sum()
        alt = dict(trigger_events_at_exact_close=int(at_close), n=int(len(tr2)), cum=float(np.prod(1 + tr2.ret) - 1),
                   same_trades=bool(len(tr2) == len(tr) and np.array_equal(tr2.entry_ns.to_numpy(), tr.entry_ns.to_numpy())))
    gaps = ce[1:] - cx[:-1]
    tgt[nm] = dict(text=d["text"], csv_n=int(len(csv)), sim_n=int(len(tr)), target_n=d["n_trades_2026"],
                   entries_match_csv=bool(len(csv) == len(tr) and np.array_equal(ce, tr.entry_ns.to_numpy())),
                   exits_match_csv=bool(len(csv) == len(tr) and np.array_equal(cx, tr.exit_ns.to_numpy())),
                   sim_cum=float(np.prod(1 + tr.ret) - 1), target_cum=d["cum_2026"],
                   entry_before_trigger=int((tr.entry_ns.to_numpy() < took_t).sum()),
                   entry_lag_min_max=float(((tr.entry_ns.to_numpy() - took_t) / NS).max()) if len(tr) else np.nan,
                   exit_before_entry=int((cx < ce).sum()), reentry_on_exit_bar=int((gaps == 0).sum()),
                   reentry_before_exit=int((gaps < 0).sum()),
                   open_at_END=int(((tr.kind == 0) & (tr.exit_ns >= E.END_NS - NS)).sum()),
                   beyond_flag=int(tr.beyond.sum()), ctx_close_fix=alt)
    log("대상", nm, tgt[nm]["entries_match_csv"], tgt[nm]["sim_n"], tgt[nm]["entry_before_trigger"], alt)
AUD["targets"] = tgt

# 상위 B 20개 중 맥락 있는 설정: 종가 경계 정정 영향
# ------------------------------------------------------------------ 5. 시간대·격자·반일장
mS = msF["SOXS"]
smp = rng.choice(np.flatnonzero(mS["ns"] >= E.Y2026), 5000, replace=False)
dt = pd.to_datetime(mS["ns"][smp], utc=True)
et = dt.tz_convert(E.ET)
kst = dt.tz_convert(E.KST)
kmid = (kst.normalize() + pd.Timedelta(days=1)).as_unit("ns").asi8
tz = dict(month_ok=bool(np.array_equal(mS["month"][smp], (et.year - 2025) * 12 + et.month - 1)),
          window_ok=bool(np.array_equal(mS["window"][smp], kst.hour >= 8)),
          kend_ok=bool(np.array_equal(mS["kend"][smp], kmid)))
for tf, off in TFOFF[1:]:
    st = pd.to_datetime(setsF[(tf, off)][0]["start"], utc=True).tz_convert(E.ET)
    mod = st.hour * 60 + st.minute
    tz[f"grid_{tf}m_off{off}_aligned_ET_midnight"] = bool(((mod - off) % tf == 0).all())
cl26 = cl_all[(cl_all >= E.Y2026) & (cl_all < E.END_NS)]
cle = pd.to_datetime(cl26, utc=True).tz_convert(E.ET)
tz["closes_2026"] = int(len(cl26))
tz["half_days_2026"] = [str(x) for x in cle[cle.hour != 16]]
for s in ("SOXS", "SOXL", "SOXX"):
    m = msF[s]
    a = np.searchsorted(m["ns"], cl26)
    tz[f"auction_bar_exists_{s}"] = int((m["ns"][np.minimum(a, m["n"] - 1)] == cl26).sum())
fixc = (~mS["enter"]).sum()
tz["fixed_0400_bars_SOXS"] = int(fixc)
tz["fixed_after_sip_night"] = int(((~mS["enter"]) & (mS["ns"] >= E.SIP_NIGHT_FROM)).sum())
tz["data_last_bar_et"] = str(pd.Timestamp(mS["ns"][-1], tz="UTC").tz_convert(E.ET))
# 정규장 종가 시각에 끝나는 방아쇠 사건 수(맥락 경계에 닿는 사건)
evc = {}
for tf in E.TFS:
    b, S, EV = setsF[(tf, 0)]
    sel = EV.any(1) & (b["end"] >= E.Y2026) & (b["end"] < E.END_NS)
    evc[f"{tf}m_event_bars"] = int(sel.sum())
    evc[f"{tf}m_event_bars_at_close"] = int((sel & np.isin(b["end"], cl26)).sum())
tz["events_at_close"] = evc
cl, below = F.REG
c26 = (cl >= E.Y2026) & (cl < E.END_NS)
flips = np.flatnonzero(c26[1:] & (below[1:] != below[:-1])) + 1
tz["regime_flips_2026"] = int(len(flips))
AUD["time_checks"] = tz
log("시간대", tz)

json.dump(AUD, open(OUTD / "lookahead_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v))
log("끝")
