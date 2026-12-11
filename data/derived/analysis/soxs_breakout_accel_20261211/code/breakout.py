"""SOXS 급락 뒤 '그 선' 돌파 가속(1부) + 오를 날 미리 고르기(2부). BRIEF.md(사전 등록 7df55e92), 7월 이후.

py data/derived/analysis/soxs_breakout_accel_20261211/code/breakout.py main    # 1·2부 → results/
py data/derived/analysis/soxs_breakout_accel_20261211/code/breakout.py rw 100  # 무작위 걸음 점검 → results/rw_null.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "data/derived/analysis/soxs_rebound_accel_20261211/code"))
import accel as A  # noqa: E402
S = A.S
A.H_FWD = (5, 15, 30, 60)
RESULTS = ROOT / "results"
NB = S.NB
NS_MIN = S.NS_MIN
START = "2026-07-01"
PERS = A.PERS                                   # H2=7월~, A=7~9월, Q4=10~12월
D_GRID = (0.05, 0.07)
A_GRID = (0.02, 0.03)
F_GRID = (0.01, 0.02)
DELTAS = (-0.015, -0.0075, 0.0075, 0.015)
KEYS = ("F30", "F5", "F15", "F60", "RC", "RACE3", "U330")
EXITS = ("f15", "f30", "f60", "close", "B32")


def check_manifest():
    from gbrc import manifest
    return manifest.sha12(manifest.verify(ROOT / "inputs_manifest.json", REPO))


# ───────────────────────── 자료 ─────────────────────────

def load():
    D = A.load()
    raw = pd.read_parquet(S.CACHE)
    raw = raw[raw["feed"] == "sip"].sort_values("start").reset_index(drop=True)
    ns = raw["start"].dt.as_unit("ns").astype("int64").to_numpy()
    o, h, lo, c, v = (raw[k].to_numpy(np.float64) for k in ("open", "high", "low", "close", "volume"))
    n = D["n"]
    V = np.zeros((n, NB))
    pre = np.full(n, np.nan)
    prev = np.full(n, np.nan)
    import exchange_calendars as xc
    sch = xc.get_calendar("XNYS").schedule.loc["2025-01-01":"2026-12-09"]
    cl_all = sch["close"].dt.as_unit("ns").astype("int64").to_numpy()
    for k in range(n):
        op = D["open_ns"][k]
        a, b = np.searchsorted(ns, [op, op + NB * NS_MIN])
        V[k, ((ns[a:b] - op) // NS_MIN).astype(int)] = v[a:b]
        p = a - 1                                       # 09:29 프리장 마지막 봉(시가 전 5.5시간 안)
        if p >= 0 and ns[p] >= op - 330 * NS_MIN:
            pre[k] = c[p]
        prior = cl_all[cl_all < op]                     # 직전 정규장(반일장 포함) 종가 경매가
        if len(prior):
            t = prior[-1]
            j = np.searchsorted(ns, t)
            prev[k] = o[j] if j < len(ns) and ns[j] == t else c[j - 1]
    tp = (D["H"][:, :NB] + D["L"][:, :NB] + D["C"][:, :NB]) / 3
    cv = np.cumsum(V, 1)
    D["VWAP"] = np.where(cv > 0, np.cumsum(np.nan_to_num(tp) * V, 1) / np.where(cv > 0, cv, 1), D["O"][:, :1])
    D["PRE"], D["PREV"] = pre, prev
    add_u330(D)
    return D


def add_u330(D):
    """30분 안 +3% 닿음 표(진입 봉 시가 기준)와 같은 달 대조 합."""
    m = np.arange(NB)
    fu = D["FUP"][0.03]
    v = ((fu <= NB) & (fu - m[None, :] < 30)).astype(float)                 # 못 닿음(NB+1)은 0
    v[np.isnan(D["O"][:, :NB])] = np.nan
    D["T"]["U330"] = v
    D["S"]["U330"] = {g: (np.nansum(v[mem], 0), (~np.isnan(v[mem])).sum(0)) for g, mem in D["pools"].items()}


def crash_bar(D, k, d):
    lo = np.where(np.isnan(D["L"][k, :NB]), np.inf, D["L"][k, :NB])
    with np.errstate(invalid="ignore"):
        cr = lo <= D["HM"][k] * (1 - d)
    return int(cr.argmax()) if cr.any() else None


def line_A(D, k, d, a, f, shift=0.0, touch=False):
    """고꾸러진 반등 고점 돌파(BRIEF §3 글자대로). peak = 저점 봉 뒤 최고가(실패 뒤에도 이어서 셈),
    실패하면 선 = 그때 peak, 새 저점이면 모두 지움. 처음으로 종가 > 선 × (1+shift)면 돌파.
    touch=True면 선이 생긴 다음 봉부터 고가 ≥ 선 × (1+shift)인 첫 봉(실시간 매수 스탑).
    반환 (봉, 실패 확정 봉, 선 × (1+shift)) 또는 None."""
    k0 = crash_bar(D, k, d)
    if k0 is None:
        return None
    lo, hi, c = D["L"][k, :NB], D["H"][k, :NB], D["C"][k, :NB]
    low, lowbar, peak, line, tf = lo[k0], k0, -np.inf, None, None
    for i in range(k0, NB):
        if lo[i] < low:                                   # 새 저점: 시도·선 지움(그 봉의 고가는 저점 뒤가 아님)
            low, lowbar, peak, line, tf = lo[i], i, -np.inf, None, None
            continue
        if line is not None:
            lv = line * (1 + shift)
            if touch and i > tf and hi[i] >= lv:
                return i, tf, lv
            if not touch and c[i] > lv:
                return i, tf, lv
        if i > lowbar:
            peak = max(peak, hi[i])
        if peak >= low * (1 + a) and c[i] <= peak * (1 - f):
            line, tf = peak, i
    return None


def level_of(D, k, kind):
    if kind == "VWAP":
        return D["VWAP"][k]
    v = D["O"][k, 0] if kind == "OPEN" else D["PREV"][k]
    return np.full(NB, v)


def cross_from_below(c, lvl, t0):
    """t0 이후 종가가 선 아래(이하)였다가 처음으로 위로 올라선 봉."""
    below = np.maximum.accumulate((c[t0:] <= lvl[t0:]).astype(int))
    prevb = np.r_[0, below[:-1]]
    hit = (prevb == 1) & (c[t0:] > lvl[t0:])
    return t0 + int(hit.argmax()) if hit.any() else None


def detect(D, cell, trig="close", delay=1, days=None, shift=0.0):
    """칸 하나의 사건. cell = ('A', d, a, f) 또는 (kind, d). 반환 ev dict + ref·line·kind."""
    out = dict(day=[], sig=[], j=[], p0=[], refv=[], tref=[], line=[])
    days = np.flatnonzero(D["dates"] >= START) if days is None else days
    for k in days:
        c = D["C"][k, :NB]
        if cell[0] == "A":
            r = line_A(D, k, *cell[1:], shift=shift, touch=(trig == "touch"))
            if r is None:
                continue
            i, tref, lv = r
            lvl = np.full(NB, lv)
        else:
            k0 = crash_bar(D, k, cell[1])
            if k0 is None:
                continue
            lvl = level_of(D, k, cell[0]) * (1 + shift)
            if np.isnan(lvl).all():
                continue
            tref = k0
            if trig == "close":
                i = cross_from_below(c, lvl, k0)
                if i is None:
                    continue
                lv = lvl[i]
        if trig == "touch" and cell[0] == "A":
            if i + 1 >= NB or D["nxt"][k, i + 1] < 0:
                continue
            j = D["nxt"][k, i + 1]
            p0 = max(D["O"][k, i], lv)
        elif trig == "close":
            m = i + delay
            if m >= NB or D["nxt"][k, m] < 0:
                continue
            j = D["nxt"][k, m]
            p0 = D["O"][k, j]
        else:   # 닿음(B~D, 실시간): k0 뒤 종가가 선 아래였던 다음, 고가가 선(VWAP은 직전 봉 값)에 닿은 첫 봉
            hh = D["H"][k, :NB]
            lv_prev = np.r_[lvl[0], lvl[:-1]] if cell[0] == "VWAP" else lvl
            ok = np.zeros(NB, bool)
            ok[tref + 1:] = hh[tref + 1:] >= lv_prev[tref + 1:]
            been = np.maximum.accumulate((c <= lvl) & (np.arange(NB) >= tref))
            ok &= np.r_[False, been[:-1].astype(bool)]
            if not ok.any():
                continue
            i = int(ok.argmax())
            if i + 1 >= NB or D["nxt"][k, i + 1] < 0:
                continue
            j = D["nxt"][k, i + 1]
            p0 = max(D["O"][k, i], lv_prev[i])
            lv = lv_prev[i]
        out["day"].append(k); out["sig"].append(i); out["j"].append(j); out["p0"].append(p0)
        out["refv"].append(D["HM"][k, i]); out["tref"].append(tref); out["line"].append(lv)
    dt = dict(day=int, sig=int, j=int, p0=float, refv=float, tref=int, line=float)
    return {key: np.array(v, dtype=dt[key]) for key, v in out.items()}


def placebo_f30(D, cell, ev):
    """같은 날 같은 기준 시각부터 선 × (1+δ)를 아래에서 뚫은 첫 봉 다음 시가 진입 F30. (사건 × δ)."""
    out = np.full((len(ev["day"]), len(DELTAS)), np.nan)
    for e, (k, tref, lv) in enumerate(zip(ev["day"], ev["tref"], ev["line"])):
        c = D["C"][k, :NB]
        base = D["VWAP"][k] if cell[0] == "VWAP" else np.full(NB, lv)
        for q, dl in enumerate(DELTAS):
            i = cross_from_below(c, base * (1 + dl), tref)
            if i is None or i + 1 >= NB:
                continue
            j = D["nxt"][k, i + 1]
            if j < 0:
                continue
            out[e, q] = D["T"]["F30"][k, j]
    return out


def outcomes(D, ev, trig="close"):
    df = A.outcomes(D, ev, trig=trig)
    if trig == "close":
        df["U330"] = D["T"]["U330"][ev["day"], ev["j"]]
    else:
        df["U330"] = [float(np.nanmax(D["H"][k, j:min(j + 30, NB)]) >= p * 1.03) for k, j, p in
                      zip(ev["day"], ev["j"], ev["p0"])]
    s_all, T = D["S"]["U330"], D["T"]["U330"]
    nv = np.empty(len(df))
    for e, (a, m) in enumerate(zip(ev["day"], ev["j"])):
        g = int(D["month"][a]); s, c = s_all[g][0][m], s_all[g][1][m]
        own = T[a, m]
        if not np.isnan(own):
            s, c = s - own, c - 1
        nv[e] = s / c if c > 0 else np.nan
    df["N_U330"] = nv
    # 15분 안 종가로 선 아래 복귀(가짜 돌파)
    fb = []
    for k, i, lv in zip(ev["day"], ev["sig"], ev["line"]):
        cc = D["C"][k, i + 1:min(i + 16, NB)]
        fb.append(float((cc < lv).any()) if len(cc) else np.nan)
    df["FALSEBO"] = fb
    df["line"] = ev["line"]
    return df


# ───────────────────────── 통계 ─────────────────────────

def signflip(eff, wk, seed, B=20000):
    eff = np.asarray(eff, float); ok = ~np.isnan(eff)
    eff, wk = eff[ok], np.asarray(wk)[ok]
    if len(eff) < 3:
        return np.nan
    _, inv = np.unique(wk, return_inverse=True)
    s = np.bincount(inv, eff)
    obs = abs(s.sum())
    rng = np.random.default_rng(seed)
    sg = rng.choice([-1.0, 1.0], size=(B, len(s)))
    return float(((np.abs(sg @ s) >= obs - 1e-15).sum() + 1) / (B + 1))


def cells():
    return [("A", d, a, f) for d in D_GRID for a in A_GRID for f in F_GRID] + \
           [(kind, d) for kind in ("VWAP", "OPEN", "PREV") for d in D_GRID]


def cname(cell):
    if cell[0] == "A":
        return f"A_D{cell[1]*100:g}_a{cell[2]*100:g}_f{cell[3]*100:g}"
    return f"{cell[0]}_D{cell[1]*100:g}"


def per_mask(dates, per):
    lo, hi = S.PERIODS[per]
    return (dates >= lo) & (dates <= hi)


# ───────────────────────── 매매 번역 ─────────────────────────

def trade(D, day, j, ex):
    O = D["O"]; p0 = O[day, j]; c = D["close"][day]
    if ex.startswith("f"):
        return A.price_at(D, day, j + int(ex[1:])) / p0 - 1
    if ex == "close":
        return c / p0 - 1
    fu, fd = D["FUP"][0.03][day, j], D["FDN"][0.02][day, j]
    out = np.empty(len(day))
    for e in range(len(day)):
        a, b = fu[e], fd[e]
        if b <= NB and b <= a:
            px = min(O[day[e], b], p0[e] * 0.98)
        elif a <= NB:
            px = max(O[day[e], a], p0[e] * 1.03)
        else:
            px = c[e]
        out[e] = px / p0[e] - 1
    return out


def null_trade(D, day, j, ex):
    out = np.full(len(day), np.nan)
    for e, (k, m) in enumerate(zip(day, j)):
        mem = D["pools"][int(D["month"][k])]
        mem = mem[(mem != k) & ~np.isnan(D["O"][mem, m])]
        if len(mem):
            out[e] = np.nanmean(trade(D, mem, np.full(len(mem), m), ex))
    return out


def score(r, floor=0.01, nmin=3):
    r = r[r != 0]
    if len(r) < nmin:
        return -np.inf
    return r.mean() / max(r.std(ddof=1), floor) * np.sqrt(len(r))


def part1_trading(D, evs):
    days = np.flatnonzero(D["dates"] >= START)
    pos = {d: i for i, d in enumerate(days)}
    cols, names, adj = [], [], []
    for cell, ev in evs.items():
        rows = np.array([pos[x] for x in ev["day"]], int)
        for ex in EXITS:
            col = np.zeros(len(days)); col[rows] = trade(D, ev["day"], ev["j"], ex)
            cols.append(col); names.append(f"{cell}|{ex}")
    R = np.column_stack(cols)
    ym = D["dates"][days].year * 100 + D["dates"][days].month
    a = ym <= 202609
    sc = np.array([score(R[a, c]) for c in range(R.shape[1])])
    b = int(np.argmax(sc))
    cell, ex = names[b].split("|")
    ev = evs[cell]
    q4 = D["dates"][ev["day"]] >= "2026-10-01"
    t = trade(D, ev["day"][q4], ev["j"][q4], ex)
    nl = null_trade(D, ev["day"][q4], ev["j"][q4], ex)
    wk = D["week"][ev["day"][q4]]
    fwd = dict(pick=names[b], A_trades=int((R[a, b] != 0).sum()), A_ret=float(np.prod(1 + R[a, b]) - 1),
               Q4_trades=int(len(t)), Q4_ret=float(np.prod(1 + t) - 1), Q4_trade=float(t.mean()) if len(t) else None,
               Q4_null=float(np.nanmean(nl)) if len(t) else None,
               Q4_diff_p=signflip(t - nl, wk, S.seed_of("p1fwd")) if len(t) >= 3 else None)
    res = []
    for cur in (202609, 202610, 202611, 202612):
        tr = (ym >= cur - 2) & (ym < cur); te = ym == cur
        s2 = np.array([score(R[tr, c]) for c in range(R.shape[1])])
        bb = int(np.argmax(s2)); r = R[te, bb]
        res.append(dict(month=cur, pick=names[bb], trades=int((r != 0).sum()), ret=float(np.prod(1 + r) - 1)))
    wf = dict(months=res, total=float(np.prod([1 + x["ret"] for x in res]) - 1),
              q4=float(np.prod([1 + x["ret"] for x in res if x["month"] >= 202610]) - 1))
    from gbrc import overfit
    live = np.flatnonzero((R != 0).sum(0) >= 5)
    sc_all = np.array([score(R[:, c], nmin=5) for c in range(R.shape[1])])
    ch = int(np.argmax(sc_all)); chl = int(np.flatnonzero(live == ch)[0])
    ov = dict(line=overfit.report_line(R[:, live], chl, generation=4), chosen=names[ch],
              chosen_total=float(np.prod(1 + R[:, ch]) - 1), chosen_trades=int((R[:, ch] != 0).sum()),
              live=int(len(live)), configs=len(names))
    # 칸별 장세 대조(30분 청산)
    for cell, ev in evs.items():
        t = trade(D, ev["day"], ev["j"], "f30"); nl = null_trade(D, ev["day"], ev["j"], "f30")
        adj.append(dict(cell=cell, n=int(len(t)), trade=float(t.mean()), null=float(np.nanmean(nl)),
                        p=signflip(t - nl, D["week"][ev["day"]], S.seed_of("adj", cell))))
    return dict(fwd=fwd, wf=wf, overfit=ov, adj_f30=adj)


# ───────────────────────── 2부 ─────────────────────────

def part2(D):
    dates = D["dates"]; n = D["n"]
    r = D["close"] / D["O"][:, 0] - 1
    gap = D["PRE"] / D["PREV"] - 1
    cl = pd.Series(D["close"])
    rs = pd.Series(r)
    feats = {}
    for k in (1, 3, 5, 10):
        s = rs.shift(1).rolling(k).sum().to_numpy()
        feats[f"prev{k}_up"] = s > 0; feats[f"prev{k}_dn"] = s < 0
    for x in (0.0, 0.01, 0.03):
        feats[f"gap_up{x*100:g}"] = gap > x; feats[f"gap_dn{x*100:g}"] = gap < -x
    for m in (5, 10, 20):
        sma = cl.shift(1).rolling(m).mean().to_numpy()
        feats[f"sma{m}_above"] = cl.shift(1).to_numpy() > sma; feats[f"sma{m}_below"] = cl.shift(1).to_numpy() < sma
    sel = dates >= START
    wk = D["week"]; ym = dates.year * 100 + dates.month
    rows = []
    rng = np.random.default_rng(S.seed_of("part2"))
    for name, f in feats.items():
        f = np.asarray(f, bool)
        res = dict(rule=name)
        for per in PERS:
            m = sel & per_mask(dates, per)
            a, b = r[m & f], r[m & ~f]
            diff = a.mean() - b.mean() if len(a) and len(b) else np.nan
            # 달 안에서 고름 표시를 섞는 순열(2만 회) — 달 장세는 그대로
            if per == "H2" and len(a) >= 3 and len(b) >= 3:
                idx = np.flatnonzero(m); lab = f[idx]; rr = r[idx]; mo = ym[idx]
                B = 20000
                PL = np.zeros((B, len(idx)), bool)
                for u in np.unique(mo):          # 달 안에서만 고름 표시를 섞는다(달 장세 유지)
                    w = np.flatnonzero(mo == u)
                    order = np.argsort(rng.random((B, len(w))), 1)
                    PL[:, w] = lab[w][order]
                ns_, nn_ = PL.sum(1), (~PL).sum(1)
                dd = (PL @ rr) / np.maximum(ns_, 1) - ((~PL) @ rr) / np.maximum(nn_, 1)
                res["p_perm"] = float(((np.abs(dd) >= abs(diff) - 1e-15).sum() + 1) / (B + 1))
            if per == "H2" and len(a) >= 3 and len(b) >= 3:
                idx = np.flatnonzero(m); wkk = wk[idx]; lab = f[idx]; rr = r[idx]
                wd = []
                for u in np.unique(wkk):
                    w = wkk == u
                    if lab[w].any() and (~lab[w]).any():
                        wd.append(rr[w & lab].mean() - rr[w & ~lab].mean())
                wd = np.array(wd)
                res["weeks_both"] = int(len(wd))
                res["p_signflip"] = signflip(wd, np.arange(len(wd)), S.seed_of("p2sf", name)) if len(wd) >= 3 else 1.0
            res[f"{per}_n"] = int(len(a)); res[f"{per}_diff"] = float(diff) if diff == diff else None
            res[f"{per}_sel_ret"] = float(np.prod(1 + a) - 1)
            res[f"{per}_all_ret"] = float(np.prod(1 + r[m]) - 1)
        rows.append(res)
    adj = S.holm([x.get("p_signflip", 1.0) for x in rows])            # BRIEF §4: 주 단위 부호 뒤집기, 20규칙 Holm
    adj2 = S.holm([x.get("p_perm", 1.0) for x in rows])               # 참고: 달 안 순열
    for x, p, p2 in zip(rows, adj, adj2):
        x["p_holm"] = float(p); x["p_holm_perm"] = float(p2)
    # 7~9월 1위(고른 날 평균/표준편차 점수) → 10~12월, 이동 전방
    def sc(mask):
        a = r[mask]
        return -np.inf if len(a) < 10 else a.mean() / max(a.std(ddof=1), 0.01) * np.sqrt(len(a))
    mA = sel & per_mask(dates, "A"); mB = sel & per_mask(dates, "Q4")
    best = max(feats, key=lambda nm: sc(mA & np.asarray(feats[nm], bool)))
    fb = np.asarray(feats[best], bool)
    fwd = dict(pick=best, A_ret=float(np.prod(1 + r[mA & fb]) - 1), A_days=int((mA & fb).sum()),
               Q4_ret=float(np.prod(1 + r[mB & fb]) - 1), Q4_days=int((mB & fb).sum()),
               Q4_every=float(np.prod(1 + r[mB]) - 1), Q4_skip_ret=float(np.prod(1 + r[mB & ~fb]) - 1))
    wf = []
    for cur in (202609, 202610, 202611, 202612):
        tr = sel & (ym >= cur - 2) & (ym < cur); te = sel & (ym == cur)
        bn = max(feats, key=lambda nm: sc(tr & np.asarray(feats[nm], bool)))
        fm = np.asarray(feats[bn], bool)
        wf.append(dict(month=cur, pick=bn, days=int((te & fm).sum()), ret=float(np.prod(1 + r[te & fm]) - 1),
                       every=float(np.prod(1 + r[te]) - 1)))
    tot = float(np.prod([1 + x["ret"] for x in wf]) - 1)
    every = float(np.prod([1 + x["every"] for x in wf]) - 1)
    return dict(rules=rows, fwd=fwd, wf=dict(months=wf, total=tot, every_total=every))


# ───────────────────────── 공정한 가짜 선(검증 뒤 추가) ─────────────────────────

FAIR = (-0.03, -0.02, -0.015, -0.01, -0.0075, -0.005, -0.0025, 0.0, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.03)


def fair_placebo(D, cell, B=5000):
    """같은 규칙에서 방아쇠만 선 × (1+δ)로 옮겨 따로 사건을 만든다(진짜 선을 뚫은 날로 제한하지 않음).
    δ마다 7월 이후 F30 − 같은 분 대조 평균, 그리고 주 묶음 부트스트랩 대비."""
    sets = {}
    for dl in FAIR:
        ev = detect(D, cell, shift=dl)
        df = A.outcomes(D, ev)
        x = (df["F30"] - df["N_F30"]).to_numpy()
        sets[dl] = (x, D["week"][ev["day"]])
    curve = {f"{dl*100:+g}": dict(n=int(len(sets[dl][0])), excess=float(np.nanmean(sets[dl][0])) if len(sets[dl][0]) else None)
             for dl in FAIR}
    weeks = np.unique(np.concatenate([w for _, w in sets.values()]))
    pos = {w: i for i, w in enumerate(weeks)}
    sums = {dl: np.bincount([pos[w] for w in ww], np.nan_to_num(xx), len(weeks)) for dl, (xx, ww) in sets.items()}
    cnts = {dl: np.bincount([pos[w] for w in ww], ~np.isnan(xx), len(weeks)) for dl, (xx, ww) in sets.items()}
    rng = np.random.default_rng(S.seed_of("fair", cell))
    idx = rng.integers(0, len(weeks), (B, len(weeks)))
    mean = lambda dl: sums[dl][idx].sum(1) / np.maximum(cnts[dl][idx].sum(1), 1)
    def contrast(others):
        v = mean(0.0) - np.mean([mean(o) for o in others], 0)
        point = curve["+0"]["excess"] - np.mean([curve[f"{o*100:+g}"]["excess"] for o in others])
        return dict(point=float(point), lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)))
    return dict(curve=curve, vs_brief4=contrast([-0.015, -0.0075, 0.0075, 0.015]),
                vs_near=contrast([-0.0025, 0.0025]), vs_above=contrast([0.0075, 0.015]))


# ───────────────────────── 실행 ─────────────────────────

def run_cell(D, cell):
    ev = detect(D, cell)
    df = outcomes(D, ev)
    pl = placebo_f30(D, cell, ev)
    df["PL_F30"] = np.nanmean(pl, 1) if len(df) else []
    for q, dl in enumerate(DELTAS):
        df[f"PL{dl*100:+g}"] = pl[:, q] if len(df) else []
    return ev, df


def main():
    RESULTS.mkdir(exist_ok=True)
    man = check_manifest()
    D = load()
    rows, evs, allev, sf = [], {}, [], {}
    for cell in cells():
        nm = cname(cell)
        ev, df = run_cell(D, cell)
        evs[nm] = ev
        df["cell"] = nm
        allev.append(df)
        rows += S.summarize(df, f"P|{nm}", periods=PERS, keys=KEYS)
        x = df.copy(); x["PLX"] = x["F30"]; x["N_PLX"] = x["PL_F30"]
        rows += S.summarize(x, f"P|{nm}|placebo", periods=PERS, keys=("PLX",))
        for dl in (2,):
            rows += S.summarize(outcomes(D, detect(D, cell, delay=dl)), f"P|{nm}|delay2", periods=PERS, keys=("F30", "RC"))
        rows += S.summarize(outcomes(D, detect(D, cell, trig="touch"), trig="touch"), f"P|{nm}|touch",
                            periods=PERS, keys=("F30", "RC"))
        h2 = df[per_mask(df["date"], "H2")]
        sf[nm] = dict(p_null=signflip(h2["F30"] - h2["N_F30"], h2["week"], S.seed_of("sf", nm)),
                      p_placebo=signflip(h2["F30"] - h2["PL_F30"], h2["week"], S.seed_of("sfp", nm)),
                      falsebo=float(h2["FALSEBO"].mean()) if len(h2) else None,
                      placebo_n=int(h2["PL_F30"].notna().sum()))
        print(nm, len(df), flush=True)
    E = pd.concat(allev, ignore_index=True)
    E.to_csv(RESULTS / "events.csv", index=False, float_format="%.6g")
    Sm = pd.DataFrame(rows)
    Sm.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")
    J = judge(Sm, sf)
    FP = {cname(c): fair_placebo(D, c) for c in cells()}
    T1 = part1_trading(D, evs)
    P2 = part2(D)
    out = dict(info=dict(manifest=man, days_jul=int((D["dates"] >= START).sum())), judge=J, signflip=sf,
               trading=T1, part2=P2, fair_placebo=FP)
    (RESULTS / "main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: (v["gates"], round(v["eff"] * 100, 2), v["n"]) for k, v in J.items()}, ensure_ascii=False))


def judge(Sm, sf):
    def get(tag, per, key):
        x = Sm[(Sm.tag == tag) & (Sm.period == per) & (Sm.outcome == key)]
        return x.iloc[0] if len(x) else None
    names = [cname(c) for c in cells()]
    adj = S.holm([sf[nm]["p_null"] for nm in names])
    res = {}
    for nm, ph in zip(names, adj):
        f, a, b = get(f"P|{nm}", "H2", "F30"), get(f"P|{nm}", "A", "F30"), get(f"P|{nm}", "Q4", "F30")
        pl = get(f"P|{nm}|placebo", "H2", "PLX")
        rob = [get(f"P|{nm}|{v}", "H2", "F30") for v in ("delay2", "touch")]
        pos = lambda x: x is not None and not pd.isna(x["effect"]) and x["effect"] > 0
        g = dict(G1=bool(pos(f) and f["lo"] > 0 and ph < 0.05), G2=bool(pos(a) and pos(b)),
                 G3=bool(pos(pl) and pl["lo"] > 0 and sf[nm]["p_placebo"] < 0.05), G4=bool(all(pos(x) for x in rob)))
        res[nm] = dict(n=int(f["n"]), f30=f["event"], f30_null=f["null"], eff=f["effect"], lo=f["lo"], hi=f["hi"],
                       p_signflip=sf[nm]["p_null"], p_holm=float(ph),
                       A=None if a is None else a["effect"], nA=None if a is None else int(a["n"]),
                       Q4=None if b is None else b["effect"], nQ4=None if b is None else int(b["n"]),
                       placebo_eff=None if pl is None else pl["effect"], placebo_p=sf[nm]["p_placebo"],
                       robust=[None if x is None else x["effect"] for x in rob], gates=g, all=bool(all(g.values())))
    return res


def rw(reps=100):
    check_manifest()
    D = load()
    use = [c for c in cells() if c[0] != "VWAP"]
    acc = {cname(c): [] for c in use}
    for rep in range(reps):
        G = S.synth(D, S.seed_of("bo-rw", rep))
        A.add_fwd(G)
        G["PREV"] = np.r_[np.nan, G["close"][:-1]]
        G["VWAP"] = np.full((G["n"], NB), np.nan)
        for c in use:
            ev = detect(G, c)
            df = A.outcomes(G, ev)
            acc[cname(c)].append(float((df["F30"] - df["N_F30"]).mean()) if len(df) else np.nan)
        print("rw", rep, flush=True)
    M = json.loads((RESULTS / "main.json").read_text(encoding="utf-8"))
    out = {}
    for k, v in acc.items():
        v = np.array(v); v = v[~np.isnan(v)]
        out[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), q95=float(np.quantile(v, .95)),
                      real=M["judge"][k]["eff"], pct_real=float((v <= M["judge"][k]["eff"]).mean()),
                      unbiased=bool(abs(v.mean()) < 3 * v.std(ddof=1) / np.sqrt(len(v))))
    (RESULTS / "rw_null.json").write_text(json.dumps(dict(reps=reps, res=out), indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1)[:2000])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "main"
    if cmd == "main":
        main()
    elif cmd == "rw":
        rw(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
