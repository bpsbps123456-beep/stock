"""독립 재계산 — BRIEF_vol.md(변동성 줄이기) 격자를 parquet·XNYS 달력에서 다시 만든다.

vol.py·hold.py·raw.py·study.py를 불러오지 않는다. 결과를 results/vol_grid.csv.gz·vol.json·vol_ablation.json·
vol_trades.csv와 맞대고, 미래 정보·낙관 편향(진입 봉·필터·프리장 저점·종가 경매 점·손절·목표 순서·야간 봉·
앞→뒤 확인)을 점검한다.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/vol_check.py   → verify/vol_check.json
"""
from __future__ import annotations

import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ET = "America/New_York"
MIN = 60_000_000_000
START, LAST, CAL_END = "2026-07-01", "2026-12-09", "2026-12-10"
SNF = pd.Timestamp("2026-12-06 20:00", tz=ET).value          # 이 시각부터 야간은 SIP, 앞은 Blue Ocean
PS, WS, XS = ("reg", "pre"), (60, 90, 120), (0.03, 0.04, 0.05, 0.06, 0.07)
TS, SS, MS = (None, 0.02, 0.03, 0.05, 0.07, 0.10), (None, 0.05, 0.10), ("reg", "ext", "night")
FILTERS = ("none", "sma5_up", "sma5_dn", "sma20_up", "sma20_dn", "prev_up", "prev_dn", "r3_up", "r3_dn",
           "gap_up", "gap_dn", "dip", "nodip")
TAG = dict(reg0=0, auc0=1, post=2, night=3, pre=4, reg1=5)
TAGNAME = {v: k for k, v in TAG.items()}
SETS = {("C0", "reg"): (0, 1), ("C1", "reg"): (0, 1, 5), ("C1", "ext"): (0, 1, 2, 4, 5),
        ("C1", "night"): (0, 1, 2, 3, 4, 5)}
CHECK = ["reg_W120_X7|C1_T2_S10_reg|sma20_up", "reg_W90_X6|C1_T3_S-_ext|prev_dn",
         "reg_W120_X4|C1_T-_S-_reg|none", "reg_W120_X4|C1_T2_S-_reg|none", "reg_W120_X4|C1_T-_S10_reg|none",
         "reg_W120_X4|C1_T-_S-_reg|r3_dn", "pre_W120_X4|C1_T-_S-_reg|none", "reg_W120_X4|C1_T5_S-_ext|none"]
CLAIM = {CHECK[0]: dict(n=28, win=1.0, cum=0.988, mdd=0.0), CHECK[2]: dict(cum=1.968), CHECK[3]: dict(cum=-0.272),
         CHECK[4]: dict(cum=1.350), CHECK[5]: dict(cum=0.927, mdd=-0.161), CHECK[6]: dict(cum=4.177),
         CHECK[7]: dict(cum=0.551)}


def pct(x):
    return f"{x * 100:g}"


def et(date, hhmm):
    return pd.Timestamp(f"{date} {hhmm}", tz=ET).value


def ts(ns_):
    return pd.Timestamp(int(ns_), tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M")


# ───────────────────────── 자료 ─────────────────────────

d = pd.read_parquet(ROOT / "cache/m1_SOXS_combined.parquet")
d = d.sort_values(["start", "feed"]).reset_index(drop=True)
d["ns"] = pd.DatetimeIndex(d["start"]).as_unit("ns").asi8


def arr(df):
    return dict(ns=df["ns"].to_numpy(), o=df["open"].to_numpy(float), h=df["high"].to_numpy(float),
                l=df["low"].to_numpy(float), c=df["close"].to_numpy(float), v=df["volume"].to_numpy(),
                n=df["trades"].to_numpy())


SIP, BOATS = arr(d[d.feed == "sip"]), arr(d[d.feed == "boats"])
sch = xc.get_calendar("XNYS").schedule.loc["2025-01-01":CAL_END]
OPEN = pd.DatetimeIndex(sch["open"]).as_unit("ns").asi8
CLOSE = pd.DatetimeIndex(sch["close"]).as_unit("ns").asi8
DATES = np.array(sch.index.strftime("%Y-%m-%d"))
NQ = len(DATES)
AUC, AUC_SRC, OP1, NREG, HAS0930 = np.full(NQ, np.nan), [""] * NQ, np.full(NQ, np.nan), np.zeros(NQ, int), np.zeros(NQ, bool)
for q in range(NQ):
    a, b = np.searchsorted(SIP["ns"], [OPEN[q], CLOSE[q]])
    NREG[q] = b - a
    if b > a:
        OP1[q] = SIP["o"][a]
        HAS0930[q] = SIP["ns"][a] == OPEN[q]
        if b < len(SIP["ns"]) and SIP["ns"][b] == CLOSE[q]:
            AUC[q], AUC_SRC[q] = SIP["o"][b], "close_bar_open"
        else:
            AUC[q], AUC_SRC[q] = SIP["c"][b - 1], "last_bar_close"
FULL = (CLOSE - OPEN) == 390 * MIN
in_rng = (DATES >= START) & (DATES <= LAST)
EVAL = np.flatnonzero(in_rng & FULL & (NREG >= 300) & HAS0930)
dropped = [dict(date=DATES[q], full=bool(FULL[q]), nreg=int(NREG[q]), has0930=bool(HAS0930[q]))
           for q in np.flatnonzero(in_rng) if q not in set(EVAL)]
YM = np.array([int(x[:4]) * 100 + int(x[5:7]) for x in DATES])

# 정규장 390칸 배열과 프리장 저점
REG = {}
PREL = np.full(NQ, np.inf)
for q in EVAL:
    a, b = np.searchsorted(SIP["ns"], [OPEN[q], CLOSE[q]])
    mi = ((SIP["ns"][a:b] - OPEN[q]) // MIN).astype(int)
    O, H, L, C = (np.full(390, np.nan) for _ in range(4))
    O[mi], H[mi], L[mi], C[mi] = SIP["o"][a:b], SIP["h"][a:b], SIP["l"][a:b], SIP["c"][a:b]
    REG[q] = (O, H, L, C)
    pa, pb = np.searchsorted(SIP["ns"], [et(DATES[q], "04:00"), OPEN[q]])
    if pb > pa:
        PREL[q] = SIP["l"][pa:pb].min()
        assert SIP["ns"][pb - 1] < OPEN[q]


# ───────────────────────── 신호 ─────────────────────────

def detect(P, W, X):
    ev = []
    for q in EVAL:
        O, H, L, C = REG[q]
        if P == "pre" and np.isfinite(PREL[q]):
            rl, lt = PREL[q], -1
        else:
            rl, lt = np.inf, 10 ** 9
        sig = None
        for i in range(390):
            if np.isnan(L[i]):
                continue
            if L[i] < rl:
                rl, lt = L[i], i
            if i <= 388 and lt <= W - 1 and C[i] >= rl * (1 + X):
                sig = i
                break
        if sig is None:
            continue
        nx = [m for m in range(sig + 1, 390) if not np.isnan(O[m])]
        if not nx:
            continue
        j = nx[0]
        ev.append(dict(q=int(q), sig=sig, j=j, p0=float(O[j]), low=float(rl), lowbar=lt, entry_t=int(OPEN[q] + j * MIN)))
    return ev


# ───────────────────────── 경로·청산 ─────────────────────────

def seg(A, a, b, tag, src):
    i, j = np.searchsorted(A["ns"], [a, b])
    j = max(i, j)
    n = j - i
    return (A["ns"][i:j], A["o"][i:j], A["h"][i:j], A["l"][i:j], A["v"][i:j], A["n"][i:j],
            np.full(n, tag), np.full(n, src))


def build_path(q, j, incl1600):
    oq, cq, on, cn = OPEN[q], CLOSE[q], OPEN[q + 1], CLOSE[q + 1]
    dq, dn = DATES[q], DATES[q + 1]
    parts = [seg(SIP, oq + j * MIN, cq, TAG["reg0"], 0),
             (np.array([cq]), np.array([AUC[q]]), np.array([AUC[q]]), np.array([AUC[q]]), np.array([-1]),
              np.array([-1]), np.array([TAG["auc0"]]), np.array([0])),
             seg(SIP, cq if incl1600 else cq + 1, et(dq, "20:00"), TAG["post"], 0)]
    a, b = et(dq, "20:00"), et(dn, "04:00")
    parts.append(seg(BOATS, a, min(b, SNF), TAG["night"], 1))
    parts.append(seg(SIP, max(a, SNF), b, TAG["night"], 0))
    parts.append(seg(SIP, et(dn, "04:00"), on, TAG["pre"], 0))
    parts.append(seg(SIP, on, cn, TAG["reg1"], 0))
    t, o, h, l, v, n, g, src = (np.concatenate(x) for x in zip(*parts))
    assert (np.diff(t) >= 0).all()
    return dict(t=t, o=o, h=h, l=l, v=v, n=n, g=g, src=src, q=q)


def exit_keys():
    keys = []
    for E in ("C0", "C1"):
        for M in (("reg",) if E == "C0" else MS):
            for T in TS:
                for S in SS:
                    if E == "C1" and M != "reg" and T is None and S is None:
                        continue
                    keys.append((E, T, S, M))
    return keys


EKEYS = exit_keys()
assert len(EKEYS) == 70


def exits(Pth, p0):
    q = Pth["q"]
    out = {}
    for (E, T, S, M) in EKEYS:
        idx = np.flatnonzero(np.isin(Pth["g"], SETS[(E, M)]))
        o, h, l = Pth["o"][idx], Pth["h"][idx], Pth["l"][idx]
        it = is_ = None
        if T is not None:
            x = np.flatnonzero(h >= p0 * (1 + T))
            it = int(x[0]) if len(x) else None
        if S is not None:
            x = np.flatnonzero(l <= p0 * (1 - S))
            is_ = int(x[0]) if len(x) else None
        tie = it is not None and is_ is not None and it == is_
        if is_ is not None and (it is None or is_ <= it):
            px, gi, kind = min(o[is_], p0 * (1 - S)), int(idx[is_]), "stop"
        elif it is not None:
            px, gi, kind = max(o[it], p0 * (1 + T)), int(idx[it]), "target"
        else:
            px, gi, kind = (AUC[q], -1, "end") if E == "C0" else (AUC[q + 1], -2, "end")
        tt = int(Pth["t"][gi]) if gi >= 0 else int(CLOSE[q] if gi == -1 else CLOSE[q + 1])
        out[(E, T, S, M)] = (px / p0 - 1, tt, tie, gi, kind)
    return out


# ───────────────────────── 필터 ─────────────────────────

def feats(e, r3_lag=4):
    q, low = e["q"], e["low"]
    pc = AUC[q - 1]
    s5, s20 = np.mean(AUC[q - 5:q]), np.mean(AUC[q - 20:q])
    o0 = REG[q][0][0]
    r3b = AUC[q - r3_lag]
    return dict(none=True, sma5_up=pc > s5, sma5_dn=pc < s5, sma20_up=pc > s20, sma20_dn=pc < s20,
                prev_up=pc > OP1[q - 1], prev_dn=pc < OP1[q - 1], r3_up=pc > r3b, r3_dn=pc < r3b,
                gap_up=o0 > pc, gap_dn=o0 < pc, dip=low <= o0 * 0.97, nodip=low > o0 * 0.97)


# ───────────────────────── 회계·지표 ─────────────────────────

def account(entry_t, exit_t):
    keep, last = np.zeros(len(entry_t), bool), -1
    for i, (a, b) in enumerate(zip(entry_t, exit_t)):
        if a > last:
            keep[i], last = True, b
    return keep


def metrics(R, ym):
    if len(R) == 0:
        return dict(n=0)
    eq = np.cumprod(np.r_[1.0, 1 + R])
    q4 = ym >= 202610
    return dict(n=int(len(R)), cum=float(eq[-1] - 1), mdd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                win=float((R > 0).mean()), mean=float(R.mean()),
                A_cum=float(np.prod(1 + R[~q4]) - 1), Q4_cum=float(np.prod(1 + R[q4]) - 1))


def name_of(P, W, X, key, F):
    E, T, S, M = key
    Mn = M if E == "C1" and not (T is None and S is None) else "reg"
    return f"{P}_W{W}_X{pct(X)}|{E}_T{'-' if T is None else pct(T)}_S{'-' if S is None else pct(S)}_{Mn}|{F}"


def run_grid(incl1600, r3_lag=4):
    cache, rows, store, evs = {}, [], {}, {}
    for P in PS:
        for W in WS:
            for X in XS:
                ev = detect(P, W, X)
                evs[(P, W, X)] = ev
                if not ev:
                    continue
                ex = []
                for e in ev:
                    ck = (e["q"], e["j"])
                    if ck not in cache:
                        cache[ck] = (build_path(e["q"], e["j"], incl1600), None)
                        cache[ck] = (cache[ck][0], exits(cache[ck][0], e["p0"]))
                    ex.append(cache[ck][1])
                fs = [feats(e, r3_lag) for e in ev]
                ent = np.array([e["entry_t"] for e in ev])
                ym = np.array([YM[e["q"]] for e in ev])
                for key in EKEYS:
                    R_all = np.array([x[key][0] for x in ex])
                    T_all = np.array([x[key][1] for x in ex])
                    for F in FILTERS:
                        fi = np.flatnonzero([bool(f[F]) for f in fs])
                        kk = fi[account(ent[fi], T_all[fi])]
                        nm = name_of(P, W, X, key, F)
                        rows.append(dict(name=nm, **metrics(R_all[kk], ym[kk])))
                        store[nm] = dict(idx=kk, R=R_all[kk], exit_t=T_all[kk], ym=ym[kk], key=key, PWX=(P, W, X))
    return pd.DataFrame(rows), store, evs, cache


def compare(G, F):
    m = G.merge(F, on="name", suffixes=("", "_f"), how="outer", indicator=True)
    out = dict(rows_mine=len(G), rows_file=len(F), only_one_side=int((m["_merge"] != "both").sum()))
    m = m[m["_merge"] == "both"]
    bad = m["n"] != m["n_f"]
    for c in ("cum", "mdd", "win", "mean", "A_cum", "Q4_cum"):
        a, b = m[c].to_numpy(float), m[c + "_f"].to_numpy(float)
        both_nan = np.isnan(a) & np.isnan(b)
        bad |= ~(both_nan | np.isclose(a, b, rtol=2e-5, atol=2e-6))
    out["mismatch"] = int(bad.sum())
    mm = m[bad]
    out["mismatch_by_M"] = mm["name"].str.extract(r"_(reg|ext|night)\|")[0].value_counts().to_dict()
    out["mismatch_examples"] = mm[["name", "n", "n_f", "cum", "cum_f", "mdd", "mdd_f"]].head(12).round(6).to_dict("records")
    return out, set(mm["name"])


def calmar_window(store, names, sel_months, nmin, before_ns):
    sc = np.full(len(names), -np.inf)
    for c, nm in enumerate(names):
        s = store[nm]
        m = sel_months(s["ym"]) & (s["exit_t"] < before_ns)
        if m.sum() >= nmin:
            eq = np.cumprod(np.r_[1.0, 1 + s["R"][m]])
            cum, mdd = eq[-1] - 1, (eq / np.maximum.accumulate(eq) - 1).min()
            sc[c] = cum / max(abs(mdd), 0.01)
    return sc


def trade_rows(nm, store, evs, cache):
    s = store[nm]; P, W, X = s["PWX"]; key = s["key"]; ev = evs[(P, W, X)]
    rows = []
    for ii in s["idx"]:
        e = ev[ii]; pth, ex = cache[(e["q"], e["j"])]
        r, tt, tie, gi, kind = ex[key]
        allb = np.flatnonzero((pth["t"] >= e["entry_t"]) & (pth["t"] < tt))
        worst = int(allb[np.argmin(pth["l"][allb])]) if len(allb) else -1
        rows.append(dict(date=DATES[e["q"]], entry_et=ts(e["entry_t"])[11:], R=float(r), exit_et=ts(tt)[5:], kind=kind,
                         exit_session=TAGNAME[int(pth["g"][gi])] if gi >= 0 else "end",
                         exit_src="boats" if gi >= 0 and pth["src"][gi] == 1 else "sip",
                         mae=float(pth["l"][worst] / e["p0"] - 1) if worst >= 0 else 0.0,
                         mae_bar=ts(pth["t"][worst]) if worst >= 0 else None,
                         mae_session=TAGNAME[int(pth["g"][worst])] if worst >= 0 else None))
    return pd.DataFrame(rows)


def tie_report(G, store, names):
    """앞→뒤·이동 전방에서 1위 동률 설정들의 확인 구간 결과가 같은가."""
    out = {}
    sa = calmar_window(store, names, lambda y: y <= 202609, 8, pd.Timestamp("2026-10-01", tz=ET).value)
    top = np.flatnonzero(sa == sa.max())
    out["forward_tied"] = []
    for c in top:
        s = store[names[c]]; q4 = s["ym"] >= 202610
        out["forward_tied"].append(dict(name=names[c], Q4_n=int(q4.sum()), Q4_cum=round(float(np.prod(1 + s["R"][q4]) - 1), 5)))
    out["rolling_tied"] = {}
    for cur in (202609, 202610, 202611, 202612):
        st = calmar_window(store, names, lambda y: (y >= cur - 2) & (y < cur), 5,
                           pd.Timestamp(f"{cur // 100}-{cur % 100:02d}-01", tz=ET).value)
        top = np.flatnonzero(st == st.max())
        out["rolling_tied"][cur] = [dict(name=names[c], n=int((store[names[c]]["ym"] == cur).sum()),
                                         ret=round(float(np.prod(1 + store[names[c]]["R"][store[names[c]]["ym"] == cur]) - 1), 5))
                                    for c in top]
    ok = G[G.n >= 15].copy()
    ok["calmar"] = ok["cum"] / np.maximum(ok["mdd"].abs(), 0.01)
    out["best_tied"] = ok[ok.calmar == ok.calmar.max()]["name"].tolist()
    return out


def pick_trades_check(store, evs, cache):
    pk = pd.read_csv(ROOT / "results/vol_pick_trades.csv")
    vj = json.load(open(ROOT / "results/vol.json", encoding="utf-8"))
    names = {"best": vj["best"]["name"], "forward": vj["forward"]["pick"], "base": CHECK[2], "base_T2": CHECK[3],
             "base_T3": "reg_W120_X4|C1_T3_S-_reg|none"}
    out = {}
    for tag, nm in names.items():
        mine = trade_rows(nm, store, evs, cache)
        f = pk[pk.config == tag].reset_index(drop=True)
        same = len(f) == len(mine) and (f.date.to_numpy() == mine.date.to_numpy()).all()
        out[tag] = dict(name=nm, n_mine=len(mine), n_file=len(f), same_dates=bool(same),
                        R_match=bool(same and np.allclose(f.R, mine.R, atol=1e-5)),
                        exit_match=bool(same and (f.exit_et.to_numpy() == mine.exit_et.to_numpy()).all()),
                        mae_match=bool(same and np.allclose(f.mae, mine.mae, atol=1e-5)),
                        mae_worst=float(mine.mae.min()), mae_worst_at=mine.loc[mine.mae.idxmin(), ["date", "mae_bar", "mae_session"]].to_dict(),
                        exit_sessions=mine.exit_session.value_counts().to_dict(),
                        boats_exits=int((mine.exit_src == "boats").sum()))
    return out


def boats_neighbor_check(store, evs, cache):
    """Blue Ocean 봉에서 난 체결가가 같은 밤 앞뒤 10개 봉(±30분) 종가 중앙값에서 얼마나 떨어졌나."""
    seen = {}
    for nm, s in store.items():
        if not nm.split("|")[1].endswith("night"):
            continue
        P, W, X = s["PWX"]; key = s["key"]; ev = evs[(P, W, X)]
        for ii in s["idx"]:
            e = ev[ii]; pth, ex = cache[(e["q"], e["j"])]
            r, tt, tie, gi, kind = ex[key]
            if gi >= 0 and pth["src"][gi] == 1:
                fill = e["p0"] * (1 + r)
                seen.setdefault((int(pth["t"][gi]), kind, round(fill, 4)), set()).add(nm)
    rows = []
    for (t, kind, fill), cfgs in seen.items():
        k = int(np.searchsorted(BOATS["ns"], t))
        lo, hi = max(0, k - 10), min(len(BOATS["ns"]), k + 11)
        nb = [i for i in range(lo, hi) if i != k and abs(BOATS["ns"][i] - t) <= 30 * MIN]
        med = float(np.median(BOATS["c"][nb])) if nb else np.nan
        rows.append(dict(bar_et=ts(t), kind=kind, fill=fill, neighbor_median=med, dev=fill / med - 1 if nb else np.nan,
                         trades=int(BOATS["n"][k]), vol=int(BOATS["v"][k]), n_configs=len(cfgs)))
    df = pd.DataFrame(rows)
    big = df[df.dev.abs() > 0.02].sort_values("dev", key=np.abs, ascending=False)
    return dict(unique_fills=len(df), dev_abs_gt_2pct=int(len(big)), dev_abs_max=float(df.dev.abs().max()),
                median_trades=float(df.trades.median()), worst=big.head(10).round(4).to_dict("records"))


def main():
    Ff = pd.read_csv(ROOT / "results/vol_grid.csv.gz")
    out = dict(data=dict(rows=len(d), sip=len(SIP["ns"]), boats=len(BOATS["ns"]),
                         dup_start_feed=int(d.duplicated(["start", "feed"]).sum()),
                         eval_days=len(EVAL), eval_first=DATES[EVAL[0]], eval_last=DATES[EVAL[-1]], dropped=dropped,
                         auction_fallback_sessions=[DATES[q] for q in range(NQ) if AUC_SRC[q] == "last_bar_close"
                                                    and DATES[q] >= "2026-05-01"]))
    G, store, evs, cache = run_grid(incl1600=True)
    G2, store2, _, cache2 = run_grid(incl1600=False)
    G3, _, _, _ = run_grid(incl1600=False, r3_lag=3)
    out["grid_literal_incl_1600bar"], mis1 = compare(G, Ff)
    out["grid_excl_1600bar_like_vol"], mis2 = compare(G2, Ff)
    r3cmp, _ = compare(G3[G3.name.str.endswith(("r3_up", "r3_dn"))], Ff[Ff.name.str.endswith(("r3_up", "r3_dn"))])
    out["r3_alt_lag3_vs_file"] = dict(mismatch=r3cmp["mismatch"], rows=r3cmp["rows_mine"])
    # 1600 봉 포함/제외 차이가 큰 설정
    diff = G.merge(G2, on="name", suffixes=("_lit", "_x"))
    diff["dcum"] = diff["cum_lit"] - diff["cum_x"]
    dd = diff[np.abs(diff["dcum"].fillna(0)) > 1e-9]
    out["literal_vs_excl1600"] = dict(configs_differ=int(len(dd)),
                                      largest=dd.reindex(dd["dcum"].abs().sort_values(ascending=False).index)
                                      [["name", "n_lit", "cum_lit", "n_x", "cum_x"]].head(6).round(4).to_dict("records"))
    # 확인할 8개 설정
    chk = []
    for nm in CHECK:
        r = G2[G2.name == nm].iloc[0].to_dict(); rl = G[G.name == nm].iloc[0].to_dict()
        f = Ff[Ff.name == nm].iloc[0].to_dict()
        chk.append(dict(name=nm, mine=dict(n=r["n"], cum=round(r["cum"], 4), mdd=round(r["mdd"], 4), win=round(r["win"], 4)),
                        mine_literal_1600=dict(n=rl["n"], cum=round(rl["cum"], 4), mdd=round(rl["mdd"], 4)),
                        file=dict(n=int(f["n"]), cum=round(f["cum"], 4), mdd=round(f["mdd"], 4), win=round(f["win"], 4)),
                        claim=CLAIM.get(nm)))
    out["checked_configs"] = chk
    # 본 순위 1위
    ok = G2[G2.n >= 15].copy()
    ok["calmar"] = ok["cum"] / np.maximum(ok["mdd"].abs(), 0.01)
    top = ok.sort_values("calmar", ascending=False, kind="stable")
    out["top_calmar_mine"] = top[["name", "n", "cum", "mdd", "win"]].head(8).round(4).to_dict("records")
    out["zero_mdd_configs_n15"] = int((ok["mdd"] == 0).sum())
    # 앞→뒤·이동 전방 (vol.py와 같은 이름 순서로 동률 처리)
    names = list(G2["name"])
    sa = calmar_window(store2, names, lambda y: y <= 202609, 8, pd.Timestamp("2026-10-01", tz=ET).value)
    ba = int(np.argmax(sa)); pick = names[ba]
    s = store2[pick]; q4 = s["ym"] >= 202610
    sa_noexit = calmar_window(store2, names, lambda y: y <= 202609, 8, np.iinfo(np.int64).max)
    out["forward"] = dict(pick=pick, ties_at_top=int((sa == sa[ba]).sum()), score=float(sa[ba]),
                          A=metrics(s["R"][~q4], s["ym"][~q4]), Q4=metrics(s["R"][q4], s["ym"][q4]),
                          pick_if_exit_cutoff_ignored=names[int(np.argmax(sa_noexit))],
                          A_trades_exit_after_0930=int(((~q4) & (s["exit_t"] >= pd.Timestamp("2026-10-01", tz=ET).value)).sum()))
    roll = []
    for cur in (202609, 202610, 202611, 202612):
        st = calmar_window(store2, names, lambda y: (y >= cur - 2) & (y < cur), 5,
                           pd.Timestamp(f"{cur // 100}-{cur % 100:02d}-01", tz=ET).value)
        bb = int(np.argmax(st)); s = store2[names[bb]]; m = s["ym"] == cur
        roll.append(dict(month=cur, pick=names[bb], ties_at_top=int((st == st[bb]).sum()), n=int(m.sum()),
                         ret=float(np.prod(1 + s["R"][m]) - 1)))
    out["rolling"] = dict(months=roll, total=float(np.prod([1 + r["ret"] for r in roll]) - 1))
    # 1위 설정 거래 하나하나: 청산 봉·장·거래량, 최대 역행
    best = CHECK[0]
    P, W, X = store2[best]["PWX"]
    ev = evs[(P, W, X)]
    key = store2[best]["key"]
    tl = []
    for ii in store2[best]["idx"]:
        e = ev[ii]
        pth, ex = cache2[(e["q"], e["j"])]
        pthL, _ = cache[(e["q"], e["j"])]
        r, tt, tie, gi, kind = ex[key]
        mon = np.flatnonzero(np.isin(pth["g"], SETS[(key[0], key[3])]))
        mon_upto = mon[mon <= gi] if gi >= 0 else mon
        allb = np.flatnonzero((pthL["t"] >= e["entry_t"]) & (pthL["t"] < tt))
        allb_like_abl = np.flatnonzero((pth["t"] >= e["entry_t"]) & (pth["t"] < tt))
        lv = e["p0"] * 1.02
        row = dict(date=DATES[e["q"]], signal_et=ts(OPEN[e["q"]] + e["sig"] * MIN), entry_et=ts(e["entry_t"]),
                   low=e["low"], lowbar=e["lowbar"], p0=e["p0"], R=round(float(r), 6), kind=kind, exit_et=ts(tt),
                   exit_session=TAGNAME[int(pth["g"][gi])] if gi >= 0 else "end",
                   exit_bar_open=float(pth["o"][gi]) if gi >= 0 else None,
                   exit_bar_high=float(pth["h"][gi]) if gi >= 0 else None, target=round(lv, 4),
                   exit_bar_volume=int(pth["v"][gi]) if gi >= 0 else None,
                   exit_bar_trades=int(pth["n"][gi]) if gi >= 0 else None,
                   same_bar_as_entry=bool(gi >= 0 and pth["t"][gi] == e["entry_t"]),
                   gap_fill_above_target=bool(gi >= 0 and pth["o"][gi] > lv),
                   mae_monitored_incl_exit_bar=float(pth["l"][mon_upto].min() / e["p0"] - 1),
                   mae_all_sessions_like_ablation=float(pth["l"][allb_like_abl].min() / e["p0"] - 1) if len(allb_like_abl) else 0.0,
                   mae_all_sessions_incl1600=float(pthL["l"][allb].min() / e["p0"] - 1) if len(allb) else 0.0)
        tl.append(row)
    tdf = pd.DataFrame(tl)
    vt = pd.read_csv(ROOT / "results/vol_trades.csv")
    pk = pd.read_csv(ROOT / "results/vol_pick_trades.csv")
    pk = pk[pk.config == "best"].reset_index(drop=True)
    out["best_trades"] = dict(
        n=len(tdf), wins=int((tdf.R > 0).sum()), cum=float(np.prod(1 + tdf.R) - 1),
        match_vol_trades_csv=bool(len(vt) == len(tdf) and (vt.date.to_numpy() == tdf.date.to_numpy()).all()
                                  and np.allclose(vt.R, tdf.R, atol=1e-5)),
        exit_sessions=tdf.exit_session.value_counts().to_dict(), kinds=tdf.kind.value_counts().to_dict(),
        min_exit_bar_volume=int(tdf.exit_bar_volume.min()), min_exit_bar_trades=int(tdf.exit_bar_trades.min()),
        same_bar_as_entry=int(tdf.same_bar_as_entry.sum()), gap_fills_above_target=int(tdf.gap_fill_above_target.sum()),
        mae_worst_monitored=float(tdf.mae_monitored_incl_exit_bar.min()),
        mae_worst_like_ablation=float(tdf.mae_all_sessions_like_ablation.min()),
        mae_worst_all_incl1600=float(tdf.mae_all_sessions_incl1600.min()),
        mae_ablation_file_worst=float(pk.mae.min()),
        mae_match_ablation=bool(np.allclose(pk.mae.to_numpy(), tdf.mae_all_sessions_like_ablation.to_numpy(), atol=1e-5)),
        trades=tdf.round(5).to_dict("records"))
    # 감사: 손절·목표 같은 봉, 종가 경매 점 체결, 진입 봉 체결, Blue Ocean 체결
    aud = dict(ties_stop_first=0, auction_fills=0, auction_fills_by_kind={}, entry_bar_fills=0,
               boats_exits=0, boats_exit_bars=[], night_configs_with_boats_exit=0)
    seen_boats = {}
    for nm, s in store2.items():
        P, W, X = s["PWX"]; key = s["key"]; ev = evs[(P, W, X)]
        has_boats = False
        for ii in s["idx"]:
            e = ev[ii]; pth, ex = cache2[(e["q"], e["j"])]
            r, tt, tie, gi, kind = ex[key]
            aud["ties_stop_first"] += int(tie)
            if gi >= 0 and pth["g"][gi] == TAG["auc0"]:
                aud["auction_fills"] += 1
                aud["auction_fills_by_kind"][kind] = aud["auction_fills_by_kind"].get(kind, 0) + 1
            if gi >= 0 and pth["t"][gi] == e["entry_t"]:
                aud["entry_bar_fills"] += 1
            if gi >= 0 and pth["src"][gi] == 1:
                aud["boats_exits"] += 1; has_boats = True
                seen_boats[(DATES[e["q"]], int(pth["t"][gi]), kind)] = (int(pth["v"][gi]), int(pth["n"][gi]),
                                                                         float(pth["o"][gi]), float(pth["h"][gi]),
                                                                         float(pth["l"][gi]), round(e["p0"], 4))
        aud["night_configs_with_boats_exit"] += int(has_boats)
    aud["trade_rows_total"] = int(sum(len(s["idx"]) for s in store2.values()))
    bx = pd.DataFrame([dict(date=k[0], bar_et=ts(k[1]), kind=k[2], vol=v[0], trades=v[1], o=v[2], h=v[3], l=v[4], p0=v[5])
                       for k, v in seen_boats.items()])
    if len(bx):
        aud["boats_exit_bars_unique"] = len(bx)
        aud["boats_exit_bars_trades_le3"] = int((bx.trades <= 3).sum())
        aud["boats_exit_bars"] = bx.sort_values("trades").head(15).to_dict("records")
    # Blue Ocean 봉 이상치: 앞뒤 30개 봉 중앙값 대비 고가·저가 이탈
    bdf = pd.DataFrame(dict(ns=BOATS["ns"], h=BOATS["h"], l=BOATS["l"], c=BOATS["c"], n=BOATS["n"]))
    bdf = bdf[bdf.ns >= pd.Timestamp("2026-06-30", tz=ET).value].reset_index(drop=True)
    med = bdf["c"].rolling(61, center=True, min_periods=10).median()
    bdf["hi_dev"], bdf["lo_dev"] = bdf.h / med - 1, bdf.l / med - 1
    odd = bdf[(bdf.hi_dev > 0.03) | (bdf.lo_dev < -0.03)]
    aud["boats_outlier_bars_since_0630"] = dict(count=int(len(odd)), of=int(len(bdf)),
                                                examples=[dict(bar_et=ts(r.ns), h=r.h, l=r.l, trades=int(r.n),
                                                               hi_dev=round(r.hi_dev, 4), lo_dev=round(r.lo_dev, 4))
                                                          for r in odd.head(8).itertuples()])
    out["audit"] = aud
    # 진입 봉은 신호 봉 뒤인가, 경로 첫 봉은 진입 봉인가
    viol = 0
    for (P, W, X), ev in evs.items():
        for e in ev:
            pth, _ = cache2[(e["q"], e["j"])]
            viol += int(not (e["j"] > e["sig"] and pth["t"][0] == e["entry_t"]))
    out["audit"]["entry_after_signal_violations"] = viol
    out["ties"] = tie_report(G2, store2, names)
    out["pick_trades_vs_file"] = pick_trades_check(store2, evs, cache2)
    out["boats_neighbor_check"] = boats_neighbor_check(store2, evs, cache2)
    (HERE / "vol_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("grid_literal_incl_1600bar", "grid_excl_1600bar_like_vol", "r3_alt_lag3_vs_file",
                                          "literal_vs_excl1600", "checked_configs", "forward", "rolling")},
                     ensure_ascii=False, indent=1, default=str)[:12000])
    print(json.dumps({k: v for k, v in out["best_trades"].items() if k != "trades"}, ensure_ascii=False, default=str))
    print(json.dumps(out["audit"], ensure_ascii=False, default=str)[:5000])
    print(json.dumps(out["data"], ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
