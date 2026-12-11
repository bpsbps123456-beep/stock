"""변동성 줄이기 — 목표·손절, 프리·애프터·야간까지 보기, 큰 시점 필터 (BRIEF_vol.md, 사전 등록 4def1f70).

py data/derived/analysis/soxs_early_low_hold_20261211/code/vol.py   → results/vol.json·vol_grid.csv.gz·vol_trades.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hold as Hd  # noqa: E402
import raw as RW  # noqa: E402

S = Hd.S
NB, ET = Hd.NB, Hd.ET
MIN = 60_000_000_000
SIP_NIGHT_FROM = pd.Timestamp("2026-12-06 20:00", tz=ET).value
PS, WS, XS = ("reg", "pre"), (60, 90, 120), (0.03, 0.04, 0.05, 0.06, 0.07)
TS, SS = (None, 0.02, 0.03, 0.05, 0.07, 0.10), (None, 0.05, 0.10)
MS = ("reg", "ext", "night")
FILTERS = ("none", "sma5_up", "sma5_dn", "sma20_up", "sma20_dn", "prev_up", "prev_dn", "r3_up", "r3_dn",
           "gap_up", "gap_dn", "dip", "nodip")
NMIN = 15
TAGS = {"reg": (0,), "ext": (0, 1, 3), "night": (0, 1, 2, 3)}


# ───────────────────────── 자료 ─────────────────────────

def bars():
    d = pd.read_parquet(Hd.COMBINED).sort_values("start")
    ns = d["start"].dt.as_unit("ns").astype("int64").to_numpy()
    feed = d["feed"].to_numpy()
    sip = feed == "sip"
    night_ok = (sip & (ns >= SIP_NIGHT_FROM)) | (~sip & (ns < SIP_NIGHT_FROM))
    out = {}
    for name, m in (("sip", sip), ("night", night_ok)):
        out[name] = dict(ns=ns[m], o=d["open"].to_numpy(float)[m], h=d["high"].to_numpy(float)[m],
                         l=d["low"].to_numpy(float)[m])
    return out


def sessions():
    import exchange_calendars as xc
    s = xc.get_calendar("XNYS").schedule.loc["2025-01-01":Hd.EXAMPLE]
    return dict(dates=np.array(s.index.strftime("%Y-%m-%d")),
                open=s["open"].dt.as_unit("ns").astype("int64").to_numpy(),
                close=s["close"].dt.as_unit("ns").astype("int64").to_numpy())


def et_ns(date, hhmm):
    return pd.Timestamp(f"{date} {hhmm}", tz=ET).value


def win(B, a, b):
    i, j = np.searchsorted(B["ns"], [a, b])
    return slice(i, j)


# ───────────────────────── 신호 ─────────────────────────

def premarket_low(D, B):
    """진입일마다 04:00~09:29 ET SIP 저가 최소(없으면 inf)."""
    out = np.full(D["n"], np.inf)
    for k in range(D["n"]):
        o = int(D["open_ns"][k])
        date = pd.Timestamp(o, tz="UTC").tz_convert(ET).strftime("%Y-%m-%d")
        sl = win(B["sip"], et_ns(date, "04:00"), o)
        if sl.stop > sl.start:
            out[k] = B["sip"]["l"][sl].min()
    return out


def detect(D, X, W, P, PL):
    if P == "reg":
        ev = Hd.detect(D, X, W)
        return [(int(k), int(j), float(p), float(lo)) for k, j, p, lo in zip(ev["day"], ev["j"], ev["p0"], ev["low"])]
    O, L, C = D["O"], D["L"], D["C"]
    out = []
    ar = np.arange(NB)
    for k in Hd.eval_days(D):
        lo = np.where(np.isnan(L[k, :NB]), np.inf, L[k, :NB])
        RLr = np.minimum.accumulate(lo)
        new = np.r_[True, lo[1:] < RLr[:-1]]
        LBr = np.maximum.accumulate(np.where(new, ar, 0))
        pl = PL[k]
        RL = np.minimum(RLr, pl)
        LB = np.where(pl <= RLr, -1, LBr)                    # 같으면 먼저 나온 프리장 저점
        c = C[k, :NB]
        with np.errstate(invalid="ignore"):
            cond = (LB <= W - 1) & np.isfinite(RL) & ~np.isnan(c) & (c >= RL * (1 + X))
        if not cond.any():
            continue
        i = int(cond.argmax())
        if i + 1 > NB - 1:
            continue
        j = int(D["nxt"][k, i + 1])
        if j < 0:
            continue
        out.append((int(k), j, float(O[k, j]), float(RL[i])))
    return out


# ───────────────────────── 경로·청산 ─────────────────────────

def path(D, B, SE, k, j):
    """진입 봉부터 다음 날 종가까지 봉(시각, 시가, 고가, 저가, 꼬리표 0 정규·1 애프터·2 야간·3 프리)."""
    o_k = int(D["open_ns"][k]); entry = o_k + j * MIN
    q = int(np.searchsorted(SE["open"], o_k))
    c_k, o_n, c_n = int(SE["close"][q]), int(SE["open"][q + 1]), int(SE["close"][q + 1])
    d_k, d_n = SE["dates"][q], SE["dates"][q + 1]
    segs = []

    def add(Bn, a, b, tag):
        sl = win(B[Bn], a, b)
        n = sl.stop - sl.start
        if n:
            segs.append((B[Bn]["ns"][sl], B[Bn]["o"][sl], B[Bn]["h"][sl], B[Bn]["l"][sl], np.full(n, tag)))

    add("sip", entry, c_k, 0)
    c0 = float(D["EX"]["C0"][k])
    segs.append((np.array([c_k]), np.array([c0]), np.array([c0]), np.array([c0]), np.array([0])))   # 종가 경매
    add("sip", c_k + 1, et_ns(d_k, "20:00"), 1)
    add("night", et_ns(d_k, "20:00"), et_ns(d_n, "04:00"), 2)
    add("sip", et_ns(d_n, "04:00"), o_n, 3)
    add("sip", o_n, c_n, 0)
    t, o, h, l, g = (np.concatenate(x) for x in zip(*segs))
    return dict(t=t, o=o, h=h, l=l, g=g, c0_t=c_k, c1_t=c_n, c0=c0, c1=float(D["EX"]["C1"][k]))


def exits(P, p0):
    """청산 70개: 키 (E, T, S, M) → (수익, 청산 시각, 같은 봉 동시 여부)."""
    res = {}
    reg_end = P["t"] <= P["c0_t"]
    for E in ("C0", "C1"):
        for M in (("reg",) if E == "C0" else MS):
            m = np.isin(P["g"], TAGS[M]) & (reg_end if E == "C0" else True)
            t, o, h, l = P["t"][m], P["o"][m], P["h"][m], P["l"][m]
            end_px, end_t = (P["c0"], P["c0_t"]) if E == "C0" else (P["c1"], P["c1_t"])
            hit_t, hit_s = {}, {}
            for T in TS[1:]:
                lv = p0 * (1 + T); x = h >= lv
                hit_t[T] = (int(x.argmax()), max(o[x.argmax()], lv)) if x.any() else None
            for Sx in SS[1:]:
                lv = p0 * (1 - Sx); x = l <= lv
                hit_s[Sx] = (int(x.argmax()), min(o[x.argmax()], lv)) if x.any() else None
            for T in TS:
                for Sx in SS:
                    if T is None and Sx is None and M != MS[0] and E == "C1":
                        continue
                    a = hit_t.get(T); b = hit_s.get(Sx)
                    tie = a is not None and b is not None and a[0] == b[0]
                    if b is not None and (a is None or b[0] <= a[0]):
                        px, tt = b[1], t[b[0]]
                    elif a is not None:
                        px, tt = a[1], t[a[0]]
                    else:
                        px, tt = end_px, end_t
                    key = (E, T, Sx, M if E == "C1" and not (T is None and Sx is None) else "reg")
                    res[key] = (px / p0 - 1, int(tt), bool(tie))
    return res


# ───────────────────────── 필터 ─────────────────────────

def day_features(D, SE, k, low, p0):
    q = int(np.searchsorted(SE["open"], int(D["open_ns"][k])))
    cl, op = SE["cl"], SE["op"]
    pc = cl[q - 1]
    sma5, sma20 = np.nanmean(cl[q - 5:q]), np.nanmean(cl[q - 20:q])
    o0 = D["O"][k, 0]
    return dict(sma5_up=pc > sma5, sma5_dn=pc < sma5, sma20_up=pc > sma20, sma20_dn=pc < sma20,
                prev_up=cl[q - 1] > op[q - 1], prev_dn=cl[q - 1] < op[q - 1],
                r3_up=cl[q - 1] > cl[q - 4], r3_dn=cl[q - 1] < cl[q - 4],
                gap_up=o0 > pc, gap_dn=o0 < pc, dip=low <= o0 * 0.97, nodip=low > o0 * 0.97, none=True)


def session_prices(SE, B):
    n = len(SE["dates"]); op, cl = np.full(n, np.nan), np.full(n, np.nan)
    s = B["sip"]
    for q in range(n):
        a, b = np.searchsorted(s["ns"], [SE["open"][q], SE["close"][q]])
        if b > a:
            op[q] = s["o"][a]
            cl[q] = s["o"][b] if b < len(s["ns"]) and s["ns"][b] == SE["close"][q] else np.nan
    SE["op"], SE["cl"] = op, cl


# ───────────────────────── 회계·지표 ─────────────────────────

def kept_ns(entry_t, exit_t):
    out = np.zeros(len(entry_t), bool); last = -1
    for i, (a, b) in enumerate(zip(entry_t, exit_t)):
        if a > last:
            out[i] = True; last = b
    return out


def metrics(R, ym):
    if not len(R):
        return dict(n=0)
    cum, mdd = RW.equity(R)
    q = ym >= 202610
    return dict(n=int(len(R)), cum=cum, mdd=mdd, calmar=cum / max(abs(mdd), 0.01), win=float((R > 0).mean()),
                mean=float(R.mean()), sd=float(R.std(ddof=1)) if len(R) > 1 else 0.0,
                A_cum=RW.equity(R[~q])[0], Q4_cum=RW.equity(R[q])[0], Q4_n=int(q.sum()))


def main():
    h = Hd.check_manifest()
    D = Hd.load()
    B, SE = bars(), sessions()
    session_prices(SE, B)
    PL = premarket_low(D, B)
    days = Hd.eval_days(D); pos = {d: i for i, d in enumerate(days)}
    ymd = D["dates"].year * 100 + D["dates"].month
    cache, rows, cols, names, ties = {}, [], [], [], 0
    trade_store = {}
    for P in PS:
        for W in WS:
            for X in XS:
                ev = detect(D, X, W, P, PL)
                if not ev:
                    continue
                k_arr = np.array([e[0] for e in ev]); j_arr = np.array([e[1] for e in ev])
                p0 = np.array([e[2] for e in ev]); low = np.array([e[3] for e in ev])
                entry_t = D["open_ns"][k_arr] + j_arr * MIN
                ex = []
                for k, j, p in zip(k_arr, j_arr, p0):
                    key = (int(k), int(j))
                    if key not in cache:
                        cache[key] = exits(path(D, B, SE, int(k), int(j)), p)
                    ex.append(cache[key])
                feats = [day_features(D, SE, int(k), lo, p) for k, lo, p in zip(k_arr, low, p0)]
                for ekey in ex[0]:
                    R_all = np.array([x[ekey][0] for x in ex]); T_all = np.array([x[ekey][1] for x in ex])
                    ties += sum(x[ekey][2] for x in ex) if (P, W, X) == ("reg", 120, 0.04) else 0
                    for F in FILTERS:
                        fm = np.array([bool(f[F]) for f in feats])
                        kk = np.zeros(len(ev), bool)
                        idx = np.flatnonzero(fm)
                        kk[idx[kept_ns(entry_t[idx], T_all[idx])]] = True
                        R = R_all[kk]
                        m = metrics(R, ymd[k_arr[kk]])
                        E, T, Sx, M = ekey
                        name = f"{P}_W{W}_X{Hd.xs(X)}|{E}_T{'-' if T is None else Hd.xs(T)}_S{'-' if Sx is None else Hd.xs(Sx)}_{M}|{F}"
                        rows.append(dict(name=name, P=P, W=W, X=X, E=E, T=T, S=Sx, M=M, F=F, **m))
                        col = np.zeros(len(days)); col[[pos[x] for x in k_arr[kk]]] = R
                        cols.append(col.astype(np.float32)); names.append(name)
                        trade_store[name] = (k_arr[kk], R, T_all[kk])
    G = pd.DataFrame(rows)
    Rm = np.column_stack(cols).astype(float)
    ok = G["n"] >= NMIN
    base = G[G.name == "reg_W120_X4|C1_T-_S-_reg|none"].iloc[0]
    top_cal = G[ok].sort_values("calmar", ascending=False).head(15)
    top_cum = G[ok].sort_values("cum", ascending=False).head(10)
    top_dd = G[ok & (G.mdd >= -0.25)].sort_values("cum", ascending=False).head(10)
    best = top_cal.iloc[0]
    # 앞→뒤
    def window_metrics(mask_fn, nmin, test_start):
        out = np.full(len(names), -np.inf)
        for c, nm in enumerate(names):
            k, R, te = trade_store[nm]
            m = mask_fn(ymd[k]) & (te < pd.Timestamp(test_start, tz=ET).value)
            if m.sum() >= nmin:
                cum, mdd = RW.equity(R[m]); out[c] = cum / max(abs(mdd), 0.01)
        return out
    sa = window_metrics(lambda y: y <= 202609, 8, "2026-10-01")
    ba = int(np.argmax(sa)); k, R, _ = trade_store[names[ba]]
    q = ymd[k] >= 202610
    fwd = dict(pick=names[ba], A=metrics(R[~q], ymd[k][~q]), Q4=metrics(R[q], ymd[k][q]),
               Q4_cost={str(c): float(np.prod(1 + R[q] - 2 * c) - 1) for c in (0.001, 0.0025)})
    roll = []
    for cur in (202609, 202610, 202611, 202612):
        st = window_metrics(lambda y: (y >= cur - 2) & (y < cur), 5, f"{cur // 100}-{cur % 100:02d}-01")
        bb = int(np.argmax(st)); k, R, _ = trade_store[names[bb]]
        m = ymd[k] == cur
        roll.append(dict(month=cur, pick=names[bb], n=int(m.sum()), ret=float(np.prod(1 + R[m]) - 1)))
    roll_tot = float(np.prod([1 + r["ret"] for r in roll]) - 1)
    from gbrc import overfit
    live = np.flatnonzero((Rm != 0).sum(0) >= NMIN)
    b_idx = int(np.flatnonzero(np.array(names) == best["name"])[0])
    ov = overfit.report_line(Rm[:, live], int(np.flatnonzero(live == b_idx)[0]), generation=7)
    bk, bR, bT = trade_store[best["name"]]
    tl = pd.DataFrame(dict(date=D["dates"][bk].strftime("%Y-%m-%d"), R=bR,
                           exit_et=pd.to_datetime(bT, utc=True).tz_convert(ET).strftime("%m-%d %H:%M")))
    tl.to_csv(Hd.RESULTS / "vol_trades.csv", index=False, float_format="%.6g")
    G.to_csv(Hd.RESULTS / "vol_grid.csv.gz", index=False, float_format="%.6g")
    cols_show = ["name", "n", "cum", "mdd", "calmar", "win", "mean", "sd", "A_cum", "Q4_cum"]
    out = dict(manifest=h, configs=len(G), live=int(len(live)), ties_base_signal=int(ties), base=base[cols_show].to_dict(),
               best=best[cols_show].to_dict(), top_calmar=top_cal[cols_show].to_dict("records"),
               top_cum=top_cum[cols_show].to_dict("records"), top_mdd25=top_dd[cols_show].to_dict("records"),
               forward=fwd, rolling=dict(months=roll, total=roll_tot), overfit=ov)
    json.dump(out, open(Hd.RESULTS / "vol.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print("base", base[cols_show].to_dict())
    for t, df in (("calmar", top_cal), ("cum", top_cum), ("mdd25", top_dd)):
        print("==", t); print(df[cols_show].round(3).to_string())
    print(json.dumps(dict(fwd=fwd, roll=roll, roll_tot=roll_tot, ov=ov, ties=ties), ensure_ascii=False, default=float, indent=0)[:3000])


if __name__ == "__main__":
    main()
