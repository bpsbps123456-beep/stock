"""코드 감사 + 미래 정보 점검 (soxs_breakout_accel_20261211). code/·results/·BRIEF.md는 건드리지 않는다.

py data/derived/analysis/soxs_breakout_accel_20261211/verify/audit.py  → verify/audit.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import breakout as B  # noqa: E402

A, S = B.A, B.S
NB = B.NB
OUT = {}
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


B.check_manifest()
D = B.load()
dates = D["dates"]
H2 = np.flatnonzero(dates >= B.START)
CELLS = B.cells()

# ───────────── 0. 원자료에서 거래량 V를 다시 만든다(VWAP 재계산용) ─────────────
raw = pd.read_parquet(S.CACHE)
raw = raw[raw["feed"] == "sip"].sort_values("start").reset_index(drop=True)
ns = raw["start"].dt.as_unit("ns").astype("int64").to_numpy()
rv = raw["volume"].to_numpy(np.float64)
ro, rh, rl, rc = (raw[k].to_numpy(np.float64) for k in ("open", "high", "low", "close"))
V = np.zeros((D["n"], NB))
for k in range(D["n"]):
    op = D["open_ns"][k]
    a, b = np.searchsorted(ns, [op, op + NB * S.NS_MIN])
    V[k, ((ns[a:b] - op) // S.NS_MIN).astype(int)] = rv[a:b]


def vwap_row(O, H, L, C, v):
    tp = np.nan_to_num((H[:NB] + L[:NB] + C[:NB]) / 3)
    cv = np.cumsum(v)
    return np.where(cv > 0, np.cumsum(tp * v) / np.where(cv > 0, cv, 1), O[0])


# 0a. VWAP 공식: 원자료 직접 계산과 비교(H2 전 날)
mx = 0.0
for k in H2:
    op = D["open_ns"][k]
    a, b = np.searchsorted(ns, [op, op + NB * S.NS_MIN])
    tp = (rh[a:b] + rl[a:b] + rc[a:b]) / 3
    vw = np.cumsum(tp * rv[a:b]) / np.cumsum(rv[a:b])
    mi = ((ns[a:b] - op) // S.NS_MIN).astype(int)
    mx = max(mx, float(np.nanmax(np.abs(vw - D["VWAP"][k, mi]) / vw)))
OUT["vwap_formula"] = dict(days=int(len(H2)), max_rel_diff_vs_raw=mx,
                           note="(고+저+종)/3 × 거래량 누적, 09:30부터, 봉 i 포함(봉 i 종가 시점에 앎)")

# 0b. 전일 종가·09:29 프리장 출처
mins = []
for k in H2:
    p = np.searchsorted(ns, D["open_ns"][k]) - 1
    mins.append(int((D["open_ns"][k] - ns[p]) // S.NS_MIN))
prev_mis = [dict(date=str(dates[k].date()), PREV=float(D["PREV"][k]), close_prev_row=float(D["close"][k - 1]))
            for k in H2 if abs(D["PREV"][k] - D["close"][k - 1]) > 1e-9]
et = raw["start"].dt.tz_convert("America/New_York")
late = raw[(et >= "2026-12-06")]
OUT["price_sourcing"] = dict(
    pre_bar_minutes_before_open=pd.Series(mins).value_counts().to_dict(),
    pre_nan=int(np.isnan(D["PRE"][H2]).sum()), prev_nan=int(np.isnan(D["PREV"][H2]).sum()),
    prev_neq_prev_row_close=prev_mis,
    dropped_in_range=[x for x in D["dropped"] if x >= "2026-07-01"],
    sip_overnight_hours_from_2026_12_06=sorted(set(et[et >= "2026-12-06"].dt.hour.tolist())),
    note="23시간 세션(12/6~)에도 PRE는 09:29 봉(04:00 이후 제한), PREV는 직전 세션 종가 시각 봉 시가(없으면 직전 봉 종가). "
         "반일장 11/27 종가 52.94(13:00 봉 시가) → 11/30 PREV에만 쓰임")


# ───────────── 1. 자른 자료 재계산(미래 정보) ─────────────
Dt = dict(D)
for _key in ("O", "H", "L", "C", "HM", "nxt", "VWAP"):
    Dt[_key] = D[_key].copy()


def restore(k):
    for key in ("O", "H", "L", "C", "HM", "nxt", "VWAP"):
        Dt[key][k] = D[key][k]


def make_trunc(k, cut):
    """봉 cut은 시가만, cut 뒤는 모두 NaN. HM·nxt·VWAP는 자른 자료로 다시(Dt의 k행만 바꾼다)."""
    restore(k)
    O, H, L, C = Dt["O"][k], Dt["H"][k], Dt["L"][k], Dt["C"][k]
    O[cut + 1:] = np.nan; H[cut:] = np.nan; L[cut:] = np.nan; C[cut:] = np.nan
    Hn = np.where(np.isnan(H[:NB]), -np.inf, H[:NB])
    Dt["HM"][k] = np.maximum.accumulate(Hn)
    ex = ~np.isnan(O[:NB]); cur = -1
    for m in range(NB - 1, -1, -1):
        if ex[m]:
            cur = m
        Dt["nxt"][k, m] = cur
    v = V[k].copy(); v[cut:] = 0.0
    Dt["VWAP"][k] = vwap_row(O, H, L, C, v)
    return Dt


def ev_tuple(ev, e):
    return (int(ev["sig"][e]), int(ev["j"][e]), round(float(ev["p0"][e]), 9), int(ev["tref"][e]),
            round(float(ev["line"][e]), 9))


rng = np.random.default_rng(20261211)
NCUT = 6
trunc = {}
touch_lost = {}
for trig, delay in (("close", 1), ("close", 2), ("touch", 1)):
    tag = f"{trig}{'' if delay == 1 else '_delay2'}"
    full = {B.cname(c): B.detect(D, c, trig=trig, delay=delay) for c in CELLS}
    res = {}
    # 원래 사건 날·컷 목록을 칸마다 만든다(무작위 6 + 사건 진입 봉 j 정확히 + j−1)
    for c in CELLS:
        nm = B.cname(c); ev = full[nm]
        byday = {int(d): e for e, d in enumerate(ev["day"])}
        n_cmp = n_mis = n_extra = 0
        mis = []
        for k in H2:
            cuts = list(rng.integers(1, NB, NCUT))
            if k in byday:
                jj = int(ev["j"][byday[k]]); cuts += [jj, max(jj - 1, 1)]
            for cut in cuts:
                cut = int(cut)
                make_trunc(k, cut)
                et_ = B.detect(Dt, c, trig=trig, delay=delay, days=np.array([k]))
                restore(k)
                orig = ev_tuple(ev, byday[k]) if k in byday and ev["j"][byday[k]] <= cut else None
                new = ev_tuple(et_, 0) if len(et_["day"]) else None
                if new is not None and new[1] > cut:
                    raise RuntimeError("truncated event entered after cut")
                if orig is not None:
                    n_cmp += 1
                    if new != orig:
                        n_mis += 1
                        if len(mis) < 5:
                            mis.append(dict(date=str(dates[k].date()), cut=cut, orig=orig, trunc=new))
                elif new is not None:
                    n_extra += 1
                    if len(mis) < 5:
                        mis.append(dict(date=str(dates[k].date()), cut=cut, orig=None, trunc=new))
        res[nm] = dict(events=int(len(ev["day"])), compared=n_cmp, mismatched=n_mis, extra_in_trunc=n_extra,
                       examples=mis)
    trunc[tag] = res
    log("trunc", tag, {k: (v["compared"], v["mismatched"], v["extra_in_trunc"]) for k, v in res.items()})
OUT["truncation"] = dict(method=f"H2 {len(H2)}일 × 칸 14 × (무작위 컷 {NCUT} + 진입 봉 j + j−1). 컷 봉은 시가만 남기고 "
                                f"고저종·거래량·뒤 봉 NaN, HM·nxt·VWAP 재계산. 원래 사건 중 j ≤ 컷인 것이 같은지 비교",
                         res=trunc,
                         totals={tg: dict(compared=sum(v["compared"] for v in r_.values()),
                                          mismatched=sum(v["mismatched"] for v in r_.values()),
                                          extra=sum(v["extra_in_trunc"] for v in r_.values()))
                                 for tg, r_ in trunc.items()})


# ───────────── 2. 닿음 방아쇠: 실시간 판정(나중 종가 돌파 조건 없음)과 비교 ─────────────
def rt_touch(D, k, cell):
    """실시간 닿음: 선이 있는 동안 고가 ≥ 선인 첫 봉. 나중에 종가로 뚫었는지는 묻지 않는다."""
    c, hi, lo = D["C"][k, :NB], D["H"][k, :NB], D["L"][k, :NB]
    if cell[0] == "A":
        _, d, a, f = cell
        k0 = B.crash_bar(D, k, d)
        if k0 is None:
            return None
        low, peak, line, tf = lo[k0], -np.inf, None, None
        for i in range(k0, NB):
            if lo[i] < low:
                low, peak, line, tf = lo[i], -np.inf, None, None
            if line is not None and hi[i] >= line:
                return i, tf, line, line
            peak = max(peak, hi[i])
            if peak >= low * (1 + a) and c[i] <= peak * (1 - f):
                line, tf, peak = peak, i, -np.inf
        return None
    k0 = B.crash_bar(D, k, cell[1])
    if k0 is None:
        return None
    lvl = B.level_of(D, k, cell[0])
    if np.isnan(lvl).all():
        return None
    lv_prev = np.r_[lvl[0], lvl[:-1]] if cell[0] == "VWAP" else lvl
    been = np.maximum.accumulate((c <= lvl) & (np.arange(NB) >= k0))
    ok = np.zeros(NB, bool)
    ok[k0 + 1:] = hi[k0 + 1:] >= lv_prev[k0 + 1:]
    ok &= np.r_[False, been[:-1].astype(bool)]
    if not ok.any():
        return None
    i = int(ok.argmax())
    return i, k0, lv_prev[i], lv_prev[i]


def ev_from(rows):
    dt = dict(day=int, sig=int, j=int, p0=float, refv=float, tref=int, line=float)
    out = {kk: [] for kk in dt}
    for r in rows:
        for kk in dt:
            out[kk].append(r[kk])
    return {kk: np.array(v, dtype=dt[kk]) for kk, v in out.items()}


def eff_stats(df, tag):
    h = df[df["date"] >= B.START]
    e = h["F30"] - h["N_F30"]
    b = S.boot(e, h["week"], S.seed_of("audit", tag))
    p = B.signflip(e, h["week"], S.seed_of("audit-sf", tag))
    a = df[(df["date"] >= "2026-07-01") & (df["date"] <= "2026-09-30")]
    q = df[df["date"] >= "2026-10-01"]
    return dict(n=int(e.notna().sum()), eff=float(e.mean()) if len(e) else None, lo=b["lo"], hi=b["hi"], p_signflip=p,
                A=float((a["F30"] - a["N_F30"]).mean()) if len(a) else None,
                Q4=float((q["F30"] - q["N_F30"]).mean()) if len(q) else None)


Sm = pd.read_csv(ROOT / "results/summary.csv")


def sm_get(tag, per, key):
    x = Sm[(Sm.tag == tag) & (Sm.period == per) & (Sm.outcome == key)]
    return None if not len(x) else x.iloc[0].to_dict()


touch_cmp = {}
for c in CELLS:
    nm = B.cname(c)
    code_ev = B.detect(D, c, trig="touch")
    rows = []
    for k in H2:
        r = rt_touch(D, k, c)
        if r is None:
            continue
        i, tref, lv, _ = r
        if i + 1 >= NB or D["nxt"][k, i + 1] < 0:
            continue
        j = int(D["nxt"][k, i + 1])
        rows.append(dict(day=int(k), sig=int(i), j=j, p0=float(max(D["O"][k, i], lv)), refv=float(D["HM"][k, i]),
                         tref=int(tref), line=float(lv)))
    rt = ev_from(rows)
    code_set = {(int(d), int(s)) for d, s in zip(code_ev["day"], code_ev["sig"])}
    rt_set = {(int(d), int(s)) for d, s in zip(rt["day"], rt["sig"])}
    # 원 코드 닿음 사건 중 '닿은 봉 < 종가 돌파 봉'인 것(돌파가 나중에 일어났다는 조건에 기대는 사건)
    close_ev = B.detect(D, c, trig="close")
    cs = {int(d): int(s) for d, s in zip(close_ev["day"], close_ev["sig"])}
    before = sum(1 for d, s in zip(code_ev["day"], code_ev["sig"]) if s < cs.get(int(d), -1))
    df_rt = B.outcomes(D, rt, trig="touch")
    df_code = B.outcomes(D, code_ev, trig="touch")
    st_rt, st_code = eff_stats(df_rt, nm + "rt"), eff_stats(df_code, nm + "code")
    smr = sm_get(f"P|{nm}|touch", "H2", "F30")
    touch_cmp[nm] = dict(code_n=int(len(code_ev["day"])), realtime_n=int(len(rt["day"])),
                         same=len(code_set & rt_set), only_realtime=len(rt_set - code_set),
                         only_code=len(code_set - rt_set), code_touch_before_close_break=int(before),
                         code_eff=st_code["eff"], code_eff_summary_csv=None if smr is None else smr["effect"],
                         realtime_eff=st_rt["eff"], realtime_lo=st_rt["lo"], realtime_hi=st_rt["hi"],
                         realtime_p=st_rt["p_signflip"], realtime_A=st_rt["A"], realtime_Q4=st_rt["Q4"],
                         G4_touch_sign_code=bool(st_code["eff"] is not None and st_code["eff"] > 0),
                         G4_touch_sign_realtime=bool(st_rt["eff"] is not None and st_rt["eff"] > 0))
log("touch", {k: (v["code_n"], v["realtime_n"], round(v["code_eff"] * 100, 3),
                  round((v["realtime_eff"] or np.nan) * 100, 3)) for k, v in touch_cmp.items()})
OUT["touch_lookahead"] = dict(note="원 코드의 닿음 사건은 detect가 먼저 종가 돌파(선 A는 line_A, B~D는 cross_from_below)를 "
                                   "찾아야만 만들어진다 → 그날 나중에 종가로 뚫리는 날만 남는다(미래 조건). 실시간 판정은 그 조건 없이 "
                                   "선이 있는 동안 고가가 처음 닿은 봉", res=touch_cmp)


# ───────────── 3. 선 A 정의 점검 ─────────────
def line_A_instr(D, k, d, a, f, own_bar=True):
    """원 코드 복제 + 기록. own_bar=False면 저점 봉 자신의 고가는 peak에서 뺀다(저점 '뒤' 최고가 엄격 해석)."""
    k0 = B.crash_bar(D, k, d)
    if k0 is None:
        return None
    lo, hi, c = D["L"][k, :NB], D["H"][k, :NB], D["C"][k, :NB]
    low, lowbar, peak, pkbar, line, tf, lbar, nfail, first_line = lo[k0], k0, -np.inf, -1, None, None, -1, 0, None
    for i in range(k0, NB):
        newlow = False
        if lo[i] < low:
            low, lowbar, peak, pkbar, line, tf, nfail, first_line = lo[i], i, -np.inf, -1, None, None, 0, None
            newlow = True
        if line is not None and c[i] > line:
            return dict(i=i, tf=tf, line=line, k0=k0, lowbar=lowbar, peakbar=lbar, nfail=nfail, first_line=first_line)
        if own_bar or not (newlow or i == k0):
            if hi[i] > peak:
                peak, pkbar = hi[i], i
        if peak >= low * (1 + a) and c[i] <= peak * (1 - f):
            nfail += 1
            first_line = peak if first_line is None else first_line
            line, tf, lbar, peak, pkbar = peak, i, pkbar, -np.inf, -1
    return None


lineA = {}
for c in [x for x in CELLS if x[0] == "A"]:
    nm = B.cname(c)
    rep_ok = 0; n = 0; same_bar = 0; tf_eq_low = 0; k0_bar = 0; repl = 0; repl_lower = 0
    strict_rows = []
    for k in H2:
        r0 = B.line_A(D, k, *c[1:])
        r1 = line_A_instr(D, k, *c[1:])
        if (r0 is None) != (r1 is None):
            raise RuntimeError("replica mismatch")
        if r0 is not None:
            n += 1
            rep_ok += int(r0 == (r1["i"], r1["tf"], r1["line"]))
            same_bar += int(r1["peakbar"] == r1["lowbar"])
            tf_eq_low += int(r1["tf"] == r1["lowbar"])
            k0_bar += int(r1["peakbar"] == r1["k0"] == r1["lowbar"])
            repl += int(r1["nfail"] > 1)
            repl_lower += int(r1["nfail"] > 1 and r1["line"] < r1["first_line"])
        r2 = line_A_instr(D, k, *c[1:], own_bar=False)
        if r2 is not None:
            i = r2["i"]; m = i + 1
            if m < NB and D["nxt"][k, m] >= 0:
                j = int(D["nxt"][k, m])
                strict_rows.append(dict(day=int(k), sig=int(i), j=j, p0=float(D["O"][k, j]), refv=float(D["HM"][k, i]),
                                        tref=int(r2["tf"]), line=float(r2["line"])))
    st = eff_stats(B.outcomes(D, ev_from(strict_rows)), nm + "strict")
    jg = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))["judge"][nm]
    lineA[nm] = dict(events=n, replica_identical=rep_ok, peak_from_low_bar_itself=same_bar,
                     failure_on_low_bar=tf_eq_low, peak_is_crash_bar_high=k0_bar,
                     line_replaced_by_later_failure=repl, replaced_line_lower=repl_lower,
                     code_eff=jg["eff"], strict_after_low_n=st["n"], strict_after_low_eff=st["eff"],
                     strict_lo=st["lo"], strict_p=st["p_signflip"], strict_A=st["A"], strict_Q4=st["Q4"])
log("lineA", {k: (v["events"], v["peak_from_low_bar_itself"], v["failure_on_low_bar"], v["line_replaced_by_later_failure"],
                  round(v["code_eff"] * 100, 3), round(v["strict_after_low_eff"] * 100, 3)) for k, v in lineA.items()})
OUT["line_A"] = dict(note="peak_from_low_bar_itself = 선(peak)이 저점이 찍힌 그 봉의 고가(봉 안 순서 모름, 급락 봉이면 급락 전 "
                          "고가일 수 있음). strict = 저점 봉 고가를 peak에서 뺀 해석으로 다시 잰 F30 − 대조 ①", res=lineA)


# ───────────── 4. 결과 열 재계산: F30·N_F30·U330·N_U330·FALSEBO·가짜 선 ─────────────
E = pd.read_csv(ROOT / "results/events.csv", parse_dates=["date"])
recomp = {}
for c in CELLS:
    nm = B.cname(c)
    ev = B.detect(D, c)
    x = E[E.cell == nm].reset_index(drop=True)
    assert len(x) == len(ev["day"]) and (x["day"].to_numpy() == ev["day"]).all() and (x["j"].to_numpy() == ev["j"]).all()
    day, j, p0 = ev["day"], ev["j"], ev["p0"]
    f30 = np.array([A.price_at(D, k, m + 30) / p for k, m, p in zip(day, j, p0)]) - 1
    # 대조 ①: 같은 달 묶음, 자기 날 뺌, 같은 분 j
    nf30, u330, nu330, fb, fbdyn = [], [], [], [], []
    for k, m, p, i, lv in zip(day, j, p0, ev["sig"], ev["line"]):
        mem = D["pools"][int(D["month"][k])]; mem = mem[mem != k]
        o = D["O"][mem, m]; tgt = np.array([A.price_at(D, q, m + 30) for q in mem])
        ok = ~np.isnan(o) & ~np.isnan(tgt)
        nf30.append(np.mean(tgt[ok] / o[ok] - 1))
        hh = D["H"][k, m:min(m + 30, NB + 1)]
        u330.append(float(np.nanmax(hh) >= p * 1.03))
        vals = []
        for q in mem:
            if np.isnan(D["O"][q, m]):
                continue
            vals.append(float(np.nanmax(D["H"][q, m:min(m + 30, NB + 1)]) >= D["O"][q, m] * 1.03))
        nu330.append(np.mean(vals))
        cc = D["C"][k, i + 1:min(i + 16, NB)]
        fb.append(float((cc < lv).any()))
        if c[0] == "VWAP":
            fbdyn.append(float((cc < D["VWAP"][k, i + 1:min(i + 16, NB)]).any()))
    # 가짜 선 독립 재구현
    pl = np.full((len(day), 4), np.nan)
    for e, (k, tref, lv) in enumerate(zip(day, ev["tref"], ev["line"])):
        cc = D["C"][k, :NB]
        base = D["VWAP"][k] if c[0] == "VWAP" else np.full(NB, lv)
        for q, dl in enumerate(B.DELTAS):
            L_ = base * (1 + dl); seen = False
            for i in range(tref, NB):
                if seen and cc[i] > L_[i]:
                    if i + 1 < NB and D["nxt"][k, i + 1] >= 0:
                        jj = int(D["nxt"][k, i + 1])
                        pl[e, q] = A.price_at(D, k, jj + 30) / D["O"][k, jj] - 1
                    break
                if cc[i] <= L_[i]:
                    seen = True
    plm = np.nanmean(pl, 1)

    def rel(a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        both = ~np.isnan(a) & ~np.isnan(b)
        nanmis = int((np.isnan(a) != np.isnan(b)).sum())
        return dict(maxabs=float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0, nan_mismatch=nanmis)
    h2 = x["date"] >= B.START
    recomp[nm] = dict(F30=rel(f30, x["F30"]), N_F30=rel(nf30, x["N_F30"]), U330=rel(u330, x["U330"]),
                      N_U330=rel(nu330, x["N_U330"]), FALSEBO=rel(fb, x["FALSEBO"]), PL_F30=rel(plm, x["PL_F30"]),
                      PL_each=rel(pl.ravel(), x[["PL-1.5", "PL-0.75", "PL+0.75", "PL+1.5"]].to_numpy().ravel()),
                      F30_nan=int(np.isnan(f30).sum()), placebo_missing_by_delta=np.isnan(pl).sum(0).tolist(),
                      placebo_all_missing=int(np.isnan(pl).all(1).sum()),
                      falsebo_rate=float(np.mean(fb)),
                      falsebo_dynamic_vwap_rate=float(np.mean(fbdyn)) if fbdyn else None,
                      U330_event=float(np.mean(u330)), U330_null=float(np.mean(nu330)))
log("recomp done")
OUT["recompute_outcomes"] = dict(note="events.csv(유효 숫자 6자리)와 독립 재계산의 최대 절대 차", res=recomp)

# 4b. 가짜 선 기준 시각 점검: 진짜 진입 분과 가짜 선 진입 분의 차(분), δ별 평균
# (G3 비교는 대조 ①로 시각 효과를 빼지 않은 날 F30 끼리의 차)
tdiff = {}
for c in CELLS:
    nm = B.cname(c)
    ev = B.detect(D, c)
    diffs = {dl: [] for dl in B.DELTAS}
    for k, tref, lv, j in zip(ev["day"], ev["tref"], ev["line"], ev["j"]):
        cc = D["C"][k, :NB]
        base = D["VWAP"][k] if c[0] == "VWAP" else np.full(NB, lv)
        for dl in B.DELTAS:
            i = B.cross_from_below(cc, base * (1 + dl), tref)
            if i is not None and i + 1 < NB and D["nxt"][k, i + 1] >= 0:
                diffs[dl].append(int(D["nxt"][k, i + 1]) - int(j))
    tdiff[nm] = {f"{dl*100:+g}": (float(np.median(v)) if v else None) for dl, v in diffs.items()}
OUT["placebo_entry_minute_minus_real_median"] = tdiff


# 4c. G3를 같은 분 대조로 보정했을 때(참고): (F30 − N_F30) − (PL − N_PL)
def null_f30(k, m):
    mem = D["pools"][int(D["month"][k])]; mem = mem[mem != k]
    v = D["T"]["F30"][mem, m]
    return np.nanmean(v) if (~np.isnan(v)).any() else np.nan


g3adj = {}
for c in CELLS:
    nm = B.cname(c)
    ev = B.detect(D, c)
    x = E[E.cell == nm].reset_index(drop=True)
    plN = np.full((len(ev["day"]), 4), np.nan)
    for e, (k, tref, lv) in enumerate(zip(ev["day"], ev["tref"], ev["line"])):
        cc = D["C"][k, :NB]
        base = D["VWAP"][k] if c[0] == "VWAP" else np.full(NB, lv)
        for q, dl in enumerate(B.DELTAS):
            i = B.cross_from_below(cc, base * (1 + dl), tref)
            if i is None or i + 1 >= NB or D["nxt"][k, i + 1] < 0:
                continue
            plN[e, q] = null_f30(k, int(D["nxt"][k, i + 1]))
    adj = (x["F30"] - x["N_F30"]) - (x["PL_F30"] - np.nanmean(plN, 1))
    raw_ = x["F30"] - x["PL_F30"]
    g3adj[nm] = dict(raw_mean=float(raw_.mean()), null_adjusted_mean=float(adj.mean()),
                     p_adj=B.signflip(adj, x["week"], S.seed_of("g3adj", nm)))
OUT["G3_null_adjusted_reference"] = g3adj
log("g3adj", {k: (round(v["raw_mean"] * 100, 3), round(v["null_adjusted_mean"] * 100, 3), round(v["p_adj"], 3))
              for k, v in g3adj.items()})


# ───────────── 5. 2부 점검 ─────────────
P2 = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))["part2"]
r = D["close"] / D["O"][:, 0] - 1
feat_mis = {}
for k in H2:
    # 시가 전에 알 수 있는 자료만: 행 k−1까지의 정규장 종가·수익 + PRE[k]·PREV[k]
    rr, cl = r[:k], D["close"][:k]
    f = {}
    for kk in (1, 3, 5, 10):
        s = rr[-kk:].sum(); f[f"prev{kk}_up"] = s > 0; f[f"prev{kk}_dn"] = s < 0
    g = D["PRE"][k] / D["PREV"][k] - 1
    for xx in (0.0, 0.01, 0.03):
        f[f"gap_up{xx*100:g}"] = g > xx; f[f"gap_dn{xx*100:g}"] = g < -xx
    for m in (5, 10, 20):
        sma = cl[-m:].mean(); f[f"sma{m}_above"] = cl[-1] > sma; f[f"sma{m}_below"] = cl[-1] < sma
    feat_mis[int(k)] = f
# 코드 함수 안 feats를 다시 만든다(같은 식) → 비교
rs, cls = pd.Series(r), pd.Series(D["close"])
gap = D["PRE"] / D["PREV"] - 1
code_feats = {}
for kk in (1, 3, 5, 10):
    s = rs.shift(1).rolling(kk).sum().to_numpy(); code_feats[f"prev{kk}_up"] = s > 0; code_feats[f"prev{kk}_dn"] = s < 0
for xx in (0.0, 0.01, 0.03):
    code_feats[f"gap_up{xx*100:g}"] = gap > xx; code_feats[f"gap_dn{xx*100:g}"] = gap < -xx
for m in (5, 10, 20):
    sma = cls.shift(1).rolling(m).mean().to_numpy()
    code_feats[f"sma{m}_above"] = cls.shift(1).to_numpy() > sma; code_feats[f"sma{m}_below"] = cls.shift(1).to_numpy() < sma
nmis = sum(int(code_feats[nm][k] != feat_mis[k][nm]) for k in H2 for nm in code_feats)

# 반일장(11/27)을 포함하면 라벨이 바뀌는 날
half_k = None
import exchange_calendars as xc  # noqa: E402
sch = xc.get_calendar("XNYS").schedule.loc["2026-11-27":"2026-11-27"]
op_h, cl_h = sch["open"].iloc[0].value, sch["close"].iloc[0].value
a_, b_ = np.searchsorted(ns, [op_h, cl_h])
half_open, half_close = ro[a_], (ro[b_] if ns[b_] == cl_h else rc[b_ - 1])
half_r = half_close / half_open - 1
ins = int(np.searchsorted(dates.values, np.datetime64("2026-11-27")))
r2_ = np.insert(r, ins, half_r); c2_ = np.insert(D["close"], ins, half_close)
rs2, cl2 = pd.Series(r2_), pd.Series(c2_)
flips = {}
for nm in code_feats:
    if nm.startswith("prev"):
        kk = int(nm[4:].split("_")[0]); s = rs2.shift(1).rolling(kk).sum().to_numpy()
        v2 = s > 0 if nm.endswith("up") else s < 0
    elif nm.startswith("sma"):
        m = int(nm[3:].split("_")[0]); sma = cl2.shift(1).rolling(m).mean().to_numpy(); pc = cl2.shift(1).to_numpy()
        v2 = pc > sma if nm.endswith("above") else pc < sma
    else:
        continue
    v2 = np.delete(v2, ins)
    fl = [str(dates[k].date()) for k in H2 if v2[k] != code_feats[nm][k]]
    if fl:
        flips[nm] = fl
OUT["part2_features"] = dict(
    preopen_recompute_mismatches=nmis, compared=int(len(H2) * len(code_feats)),
    gap_nan_H2=int(np.isnan(gap[H2]).sum()), half_day_2026_11_27=dict(open=float(half_open), close=float(half_close),
                                                                      ret=float(half_r)),
    label_flips_if_half_day_included=flips,
    note="prev_k·SMA는 D 행(반일장 11/27 제외)을 쓰고 gap의 PREV는 반일장 종가를 쓴다")

# 순열 검정 재구현(다른 난수) + BRIEF의 주 단위 부호 뒤집기 변형 3종
sel = dates >= B.START
idx = np.flatnonzero(sel); rr = r[idx]; ym = (dates.year * 100 + dates.month)[idx]; wk = D["week"][idx]
rng2 = np.random.default_rng(7)
perm = {}
for x in P2["rules"]:
    nm = x["rule"]; lab = np.asarray(code_feats[nm], bool)[idx]
    diff = rr[lab].mean() - rr[~lab].mean()
    Bn = 20000
    PL = np.zeros((Bn, len(idx)), bool)
    for u in np.unique(ym):
        w = np.flatnonzero(ym == u)
        PL[:, w] = lab[w][np.argsort(rng2.random((Bn, len(w))), 1)]
    dd = (PL @ rr) / np.maximum(PL.sum(1), 1) - ((~PL) @ rr) / np.maximum((~PL).sum(1), 1)
    p_re = float(((np.abs(dd) >= abs(diff) - 1e-15).sum() + 1) / (Bn + 1))
    # 변형 1: 고른 날마다 (수익 − 같은 달 안 고른 날 평균), 주 부호 뒤집기
    e1 = np.array([rr[t] - rr[(ym == ym[t]) & ~lab].mean() if ((ym == ym[t]) & ~lab).any() else np.nan
                   for t in range(len(rr))])[lab]
    p1 = B.signflip(e1, wk[lab], 11)
    # 변형 2: 주마다 (고른 날 평균 − 안 고른 날 평균), 둘 다 있는 주만, 주 부호 뒤집기
    wd = []
    for u in np.unique(wk):
        w = wk == u
        if (w & lab).any() and (w & ~lab).any():
            wd.append(rr[w & lab].mean() - rr[w & ~lab].mean())
    wd = np.array(wd)
    p2 = B.signflip(wd, np.arange(len(wd)), 12)
    perm[nm] = dict(diff=float(diff), p_code=x["p_perm"], p_reimpl=p_re, p_week_signflip_vs_month_null=p1,
                    p_week_diff_signflip=p2, weeks_with_both=int(len(wd)))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); out = np.empty(m); run = 0
    for r_, i in enumerate(o):
        run = max(run, min(1.0, (m - r_) * p[i])); out[i] = run
    return out


names2 = [x["rule"] for x in P2["rules"]]
h_code = holm([x["p_perm"] for x in P2["rules"]])
OUT["part2_tests"] = dict(
    holm_reimpl_max_diff=float(np.max(np.abs(h_code - np.array([x["p_holm"] for x in P2["rules"]])))),
    min_holm={"code_perm": float(min(h_code)),
              "reimpl_perm": float(min(holm([perm[n]["p_reimpl"] for n in names2]))),
              "week_signflip_vs_month_null": float(min(holm([perm[n]["p_week_signflip_vs_month_null"] for n in names2]))),
              "week_diff_signflip": float(min(holm([perm[n]["p_week_diff_signflip"] for n in names2])))},
    rules=perm,
    note="BRIEF §4는 '주 단위 부호 뒤집기 p의 20규칙 Holm'인데 코드는 달 안 라벨 순열을 쓴다(사전 등록 이탈)")

# 7~9월 1위 → 10~12월, 이동 전방 재계산
def sc(mask):
    a = r[mask]
    return -np.inf if len(a) < 10 else a.mean() / max(a.std(ddof=1), 0.01) * np.sqrt(len(a))


dts = dates; ym_all = dts.year * 100 + dts.month
mA = sel & (dts <= "2026-09-30"); mB = sel & (dts >= "2026-10-01")
scores = {nm: sc(mA & np.asarray(code_feats[nm], bool)) for nm in names2}
best = max(scores, key=scores.get)
fb_ = np.asarray(code_feats[best], bool)
fwd = dict(pick=best, A_ret=float(np.prod(1 + r[mA & fb_]) - 1), Q4_ret=float(np.prod(1 + r[mB & fb_]) - 1),
           Q4_every=float(np.prod(1 + r[mB]) - 1), matches_code=bool(best == P2["fwd"]["pick"] and
                                                                     abs(np.prod(1 + r[mB & fb_]) - 1 - P2["fwd"]["Q4_ret"]) < 1e-12),
           top3_A=sorted(((nm, round(float(v), 3)) for nm, v in scores.items()), key=lambda t: -t[1])[:3])
wf = []
for cur in (202609, 202610, 202611, 202612):
    tr = sel & (ym_all >= cur - 2) & (ym_all < cur); te = sel & (ym_all == cur)
    bn = max(names2, key=lambda nm: sc(tr & np.asarray(code_feats[nm], bool)))
    fm = np.asarray(code_feats[bn], bool)
    wf.append(dict(month=cur, train_months=sorted(set(ym_all[tr].tolist())), pick=bn,
                   ret=float(np.prod(1 + r[te & fm]) - 1), every=float(np.prod(1 + r[te]) - 1)))
wf_match = all(a_["pick"] == b_["pick"] and abs(a_["ret"] - b_["ret"]) < 1e-12 for a_, b_ in zip(wf, P2["wf"]["months"]))
OUT["part2_forward"] = dict(fwd=fwd, wf=wf, wf_matches_code=bool(wf_match))
log("part2 done")


# ───────────── 6. 매매 번역 ─────────────
def trade_ref(k, j, ex):
    p0 = D["O"][k, j]; c = D["close"][k]
    if ex.startswith("f"):
        return A.price_at(D, k, j + int(ex[1:])) / p0 - 1
    if ex == "close":
        return c / p0 - 1
    up, dn = p0 * 1.03, p0 * 0.98
    for m in range(j, NB + 1):
        if np.isnan(D["H"][k, m]):
            continue
        if D["L"][k, m] <= dn:               # 같은 봉이면 손절 먼저
            return min(D["O"][k, m], dn) / p0 - 1
        if D["H"][k, m] >= up:
            return max(D["O"][k, m], up) / p0 - 1
    return c / p0 - 1


evs = {B.cname(c): B.detect(D, c) for c in CELLS}
mxd = 0.0; nan_cells = 0; zero_ret = 0; ntr = 0
for nm, ev in evs.items():
    for ex in B.EXITS:
        t_code = B.trade(D, ev["day"], ev["j"], ex)
        t_ref = np.array([trade_ref(k, j, ex) for k, j in zip(ev["day"], ev["j"])])
        nan_cells += int(np.isnan(t_code).sum()); zero_ret += int((t_code == 0).sum()); ntr += len(t_code)
        mxd = max(mxd, float(np.nanmax(np.abs(t_code - t_ref))) if len(t_code) else 0.0)
# null_trade 점검: f30은 N_F30과 같아야 한다
nl_d = 0.0
for nm, ev in evs.items():
    nl = B.null_trade(D, ev["day"], ev["j"], "f30")
    x = E[E.cell == nm]
    nl_d = max(nl_d, float(np.nanmax(np.abs(nl - x["N_F30"].to_numpy()))))
M = json.loads((ROOT / "results/main.json").read_text(encoding="utf-8"))
T1 = B.part1_trading(D, evs)
same = dict(fwd=T1["fwd"] == M["trading"]["fwd"], wf=T1["wf"] == M["trading"]["wf"],
            overfit_line=T1["overfit"]["line"] == M["trading"]["overfit"]["line"])
# 이동 전방 창 점검
days = np.flatnonzero(dates >= B.START); ymd = dates[days].year * 100 + dates[days].month
wins = {cur: sorted(set(ymd[(ymd >= cur - 2) & (ymd < cur)].tolist())) for cur in (202609, 202610, 202611, 202612)}
# 7~9월 1위의 7~9월·10~12월 장세 대조 차이
pk_cell, pk_ex = M["trading"]["fwd"]["pick"].split("|")
ev = evs[pk_cell]; qa = dates[ev["day"]] < "2026-10-01"
tA = B.trade(D, ev["day"][qa], ev["j"][qa], pk_ex); nA = B.null_trade(D, ev["day"][qa], ev["j"][qa], pk_ex)
OUT["trading"] = dict(trade_vs_reference_maxabs=mxd, trade_nan=nan_cells, trades_exactly_zero=zero_ret, trades=ntr,
                      null_trade_f30_vs_N_F30_maxabs=nl_d, rerun_identical=same, wf_train_windows=wins,
                      pick_A_trade_mean=float(tA.mean()), pick_A_null_mean=float(np.nanmean(nA)),
                      pick_Q4=dict(trade=M["trading"]["fwd"]["Q4_trade"], null=M["trading"]["fwd"]["Q4_null"],
                                   p=M["trading"]["fwd"]["Q4_diff_p"]))
log("trading done", OUT["trading"])

# ───────────── 7. 판정 재현 ─────────────
J = M["judge"]
regs = {}
for c in CELLS:
    nm = B.cname(c)
    x = E[(E.cell == nm) & (E.date >= B.START)]
    e = x["F30"] - x["N_F30"]
    regs[nm] = dict(eff_recalc=float(e.mean()), eff_json=J[nm]["eff"], n=int(e.notna().sum()), n_json=J[nm]["n"])
h = holm([M["signflip"][B.cname(c)]["p_null"] for c in CELLS])
OUT["judge_recompute"] = dict(max_eff_diff=float(max(abs(v["eff_recalc"] - v["eff_json"]) for v in regs.values())),
                              holm_max_diff=float(max(abs(h[i] - J[B.cname(c)]["p_holm"]) for i, c in enumerate(CELLS))),
                              min_p_holm=float(min(h)), any_cell_all_gates=bool(any(J[k]["all"] for k in J)),
                              G1_pass=[k for k in J if J[k]["gates"]["G1"]], G3_pass=[k for k in J if J[k]["gates"]["G3"]])

# ───────────── 8. U330 표의 '안 닿음' 표지(NB+1=391) 처리 ─────────────
# add_u330: v = FUP − m < 30. 안 닿으면 FUP = 391이라 m ≥ 362인 진입은 '닿음'으로 잘못 센다.
FUP = D["FUP"][0.03]
m_ = np.arange(NB)
v_fix = ((FUP <= NB) & (FUP - m_[None, :] < 30)).astype(float)
v_fix[np.isnan(D["O"][:, :NB])] = np.nan
bad_cells = int(((D["T"]["U330"] == 1) & (v_fix == 0))[H2].sum())
u330 = {}
for c in CELLS:
    nm = B.cname(c)
    ev = B.detect(D, c)
    ev_fix, nl_fix = [], []
    for k, j in zip(ev["day"], ev["j"]):
        ev_fix.append(v_fix[k, j])
        mem = D["pools"][int(D["month"][k])]; mem = mem[mem != k]
        nl_fix.append(np.nanmean(v_fix[mem, j]))
    ev_fix, nl_fix = np.array(ev_fix), np.array(nl_fix)
    s = sm_get(f"P|{nm}", "H2", "U330")
    u330[nm] = dict(late_entries_j_ge_362=int((ev["j"] >= NB - 29).sum()),
                    code_event=s["event"], code_null=s["null"], code_effect=s["effect"],
                    fixed_event=float(ev_fix.mean()), fixed_null=float(np.nanmean(nl_fix)),
                    fixed_effect=float(np.nanmean(ev_fix - nl_fix)))
OUT["U330_sentinel_bug"] = dict(table_cells_wrong_in_H2=bad_cells, per_cell=u330,
                                note="code/breakout.py add_u330 줄 79: (FUP − m < 30)에 FUP ≤ NB 조건이 없다. 닿음 방아쇠의 "
                                     "U330(사건 쪽)은 직접 계산이라 맞지만 N_U330은 같은 표를 쓴다")
log("u330", {k: (v["late_entries_j_ge_362"], round(v["code_effect"], 4), round(v["fixed_effect"], 4)) for k, v in u330.items()})


# ───────────── 9. 선 A 해석 민감도: 첫 실패 선을 새 저점까지 유지 ─────────────
def line_A_first(D, k, d, a, f):
    k0 = B.crash_bar(D, k, d)
    if k0 is None:
        return None
    lo, hi, c = D["L"][k, :NB], D["H"][k, :NB], D["C"][k, :NB]
    low, peak, line, tf = lo[k0], -np.inf, None, None
    for i in range(k0, NB):
        if lo[i] < low:
            low, peak, line, tf = lo[i], -np.inf, None, None
        if line is not None and c[i] > line:
            return i, tf, line
        if line is None:
            peak = max(peak, hi[i])
            if peak >= low * (1 + a) and c[i] <= peak * (1 - f):
                line, tf = peak, i
    return None


first = {}
for c in [x for x in CELLS if x[0] == "A"]:
    nm = B.cname(c); rows = []
    for k in H2:
        r_ = line_A_first(D, k, *c[1:])
        if r_ is None:
            continue
        i, tf, lv = r_
        if i + 1 < NB and D["nxt"][k, i + 1] >= 0:
            j = int(D["nxt"][k, i + 1])
            rows.append(dict(day=int(k), sig=int(i), j=j, p0=float(D["O"][k, j]), refv=float(D["HM"][k, i]),
                             tref=int(tf), line=float(lv)))
    st = eff_stats(B.outcomes(D, ev_from(rows)), nm + "first")
    first[nm] = dict(n=st["n"], eff=st["eff"], lo=st["lo"], p=st["p_signflip"], A=st["A"], Q4=st["Q4"],
                     code_eff=M["judge"][nm]["eff"], code_n=M["judge"][nm]["n"])
OUT["line_A_first_failure_kept"] = first
log("first", {k: (v["n"], round(v["eff"] * 100, 3), round(v["p"], 3)) for k, v in first.items()})


# ───────────── 10. 닿음 결과의 봉 안 몫: O[j]/p0 − 1 (대조 ①은 O[j]부터 잰다) ─────────────
intrabar = {}
for c in CELLS:
    nm = B.cname(c)
    ev = B.detect(D, c, trig="touch")
    h = dates[ev["day"]] >= B.START
    part = D["O"][ev["day"], ev["j"]] / ev["p0"] - 1
    f30_from_j = np.array([A.price_at(D, k, j + 30) / D["O"][k, j] - 1 for k, j in zip(ev["day"], ev["j"])])
    nl = np.array([null_f30(k, j) for k, j in zip(ev["day"], ev["j"])])
    intrabar[nm] = dict(n=int(h.sum()), mean_intrabar=float(part[h].mean()),
                        eff_touch_code=float((A.price_at(D, ev["day"], ev["j"] + 30) / ev["p0"] - 1 - nl)[h].mean()),
                        eff_from_open_j=float((f30_from_j - nl)[h].mean()))
OUT["touch_intrabar_component"] = intrabar
log("intrabar", {k: (round(v["mean_intrabar"] * 100, 3), round(v["eff_touch_code"] * 100, 3),
                     round(v["eff_from_open_j"] * 100, 3)) for k, v in intrabar.items()})

# 11. 가짜 선 효과(G3) 재현: main.json placebo_eff와 events.csv F30 − PL_F30 평균
OUT["G3_reproduce"] = {B.cname(c): dict(json=M["judge"][B.cname(c)]["placebo_eff"],
                                        csv=float((E[E.cell == B.cname(c)]["F30"] - E[E.cell == B.cname(c)]["PL_F30"]).mean()),
                                        p=M["signflip"][B.cname(c)]["p_placebo"]) for c in CELLS}

OUT["summary"] = dict(
    lookahead_close=OUT["truncation"]["totals"]["close"], lookahead_close_delay2=OUT["truncation"]["totals"]["close_delay2"],
    lookahead_touch=OUT["truncation"]["totals"]["touch"],
    issues=["[major] 닿음 방아쇠(G4)는 detect가 먼저 그날 나중의 종가 돌파를 찾아야만 사건을 만든다(미래 조건). 실시간 판정으로 "
            "다시 재면 선 A·시가 칸의 닿음 효과가 0.04~0.94%p 줄지만(VWAP_D7·전일 종가 칸은 같음) G4 부호는 14칸 모두 그대로",
            "[minor] add_u330: FUP=391('안 닿음') 표지를 걸러내지 않아 진입 분 ≥ 362면 U330=1. 사건·대조 수준이 부풀고 효과는 2칸에서 약 2.5%p 작아짐. 판정 관문은 U330을 안 씀",
            "[minor] 2부 검정: BRIEF는 주 단위 부호 뒤집기, 코드는 달 안 라벨 순열. 부호 뒤집기 두 변형도 Holm 최소 0.37·0.50으로 결론 같음",
            "[minor] 선 A: 같은 저점에서 다음 실패가 선을 바꾼다(사건의 38~47%, 그중 84~93%는 선이 내려감). 첫 실패 선 유지 해석이면 효과 0.03~0.62%p, p 0.30~0.97",
            "[minor] 2부 prev_k·SMA는 반일장 11/27을 빼고 gap은 넣는다. 10규칙에서 1~2일 라벨이 바뀜",
            "[info] 선 A peak에 저점 봉 자신의 고가 포함(칸마다 0~2건), G3는 같은 분 보정 없이 비교(보정해도 선 A 8칸 모두 ≤ 0), 수익이 정확히 0인 거래 28/2845건은 score에서 빠짐"])
(HERE / "audit.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
log("saved", HERE / "audit.json")
