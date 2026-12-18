"""프리장 진입 시각 비교 — 대조·적대 검증(세 번째 구현).

1) main·indep daily CSV 전 열 대조 + 원 봉으로 직접 계산한 고른 종목-일 예시 + 기준점(3세대 returns parquet).
2) 이 파일의 자체 계산 시리즈로 BRIEF 판정 다섯 기준을 다시 잰다.
3) 설명용 적대 점검 a~g(판정에 쓰지 않음).
실행: py data/derived/analysis/semi_rs_20261218/premkt/code/verify/verify.py
결과: premkt/results/verify/verify.json. 비용 본값 0%.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FILE = Path(__file__).resolve()
PM = FILE.parents[2]                 # premkt/
SEMI = FILE.parents[3]               # semi_rs_20261218/
ROOT = SEMI.parents[3]               # 저장소 루트
OUT = PM / "results" / "verify"
sys.path.insert(0, str(SEMI / "code"))
sys.path.insert(0, str(ROOT))
from universe import universe  # noqa: E402
from gbrc import manifest  # noqa: E402

TZ = "America/New_York"
HALF = {"2026-11-27", "2025-07-03", "2025-11-28", "2025-12-24"}
PRE = ["P04", "P05", "P06", "P07", "P08", "P09"]
TIMINGS = ["A0", "A1"] + PRE + ["O", "M10"]
EXITS = ["X1", "X2"]
NAME = "S2|60m|W2|K3|TOP"
CFG = {
    2026: dict(cache=SEMI / "cache" / "sip5m", e0="2026-05-08", e1="2026-12-16",
               manifest=SEMI / "inputs_manifest.json", sha="ffb8e763b1cd"),
    2025: dict(cache=SEMI / "cache" / "sip5m_2025", e0="2025-03-10", e1="2025-12-30",
               manifest=SEMI / "accel2" / "inputs_manifest_2025.json", sha="28cc0b97d16f"),
}
W26 = {"05-08~06-30": ("2026-05-08", "2026-06-30"), "07-01~10-30": ("2026-07-01", "2026-10-30"),
       "11-02~12-16": ("2026-11-02", "2026-12-16"), "Q4 10-01~12-16": ("2026-10-01", "2026-12-16"),
       "Dec 12-01~12-16": ("2026-12-01", "2026-12-16"), "full 05-08~12-16": ("2026-05-08", "2026-12-16")}
W25 = {"full": ("2025-03-10", "2025-12-30"), "03-10~06-30": ("2025-03-10", "2025-06-30"),
       "07-01~12-30": ("2025-07-01", "2025-12-30")}
WINS = {2026: W26, 2025: W25}
BASE_VAR = (30, "vwap")
VARIANTS = [BASE_VAR, (15, "vwap"), (60, "vwap"), (30, "first_close")]
SEED = 20261218


def r(x, k=4):
    return None if x is None or not np.isfinite(x) else round(float(x), k)


def cum(s):
    s = pd.Series(s).dropna()
    return float(np.prod(1 + s.to_numpy()) - 1)


def a1_start(d: str) -> int:
    off = pd.Timestamp(f"{d} 18:00", tz=TZ).utcoffset()
    return 1080 if off == pd.Timedelta(hours=-5) else 1140


# ------------------------------------------------------------------ 자료
def sessions(cache):
    b = pd.read_parquet(cache / "SPY.parquet")
    m = b.index.hour * 60 + b.index.minute
    return sorted(set(b[(m >= 570) & (m < 960)].index.strftime("%Y-%m-%d")))


def wkey(L, mode, s):
    return f"{L}{mode}_{s}"


def tick_table(path, sset):
    b = pd.read_parquet(path).sort_index()
    f = pd.DataFrame({"d": b.index.strftime("%Y-%m-%d"), "m": b.index.hour * 60 + b.index.minute,
                      "o": b["Open"].to_numpy(), "c": b["Close"].to_numpy(),
                      "v": b["Volume"].to_numpy().astype(float)})
    vw = b["VWAP"].to_numpy()
    f["px"] = np.where(np.isfinite(vw), vw, f["c"].to_numpy())
    f["pv"] = f.px * f.v
    out = {}
    starts = [h * 60 for h in range(4, 10)] + [1080, 1140]
    for L, mode in VARIANTS:
        for s in starts:
            e = min(s + L, 570) if s < 570 else s + L     # 프리 창은 09:30을 넘지 않는다
            g = f[(f.m >= s) & (f.m < e) & (f.v > 0)].groupby("d")
            k = wkey(L, mode, s)
            out[k] = g.pv.sum() / g.v.sum() if mode == "vwap" else g.c.first()
            out["DV" + k] = g.pv.sum()
            out["T" + k] = g.m.first()
    endm = np.where(f.d.isin(HALF), 780, 960)
    reg = f[f.d.isin(sset) & (f.m >= 570) & (f.m < endm)]
    gr = reg.groupby("d")
    out["C"] = gr.c.last()
    out["TC"] = gr.m.last()
    f30 = reg[reg.m < 600].groupby("d")
    out["O"] = f30.o.first()
    out["TO"] = f30.m.first()
    out["M10"] = f30.c.last()
    tab = pd.DataFrame(out)
    return {c: tab[c].dropna().to_dict() for c in tab.columns}


def g(tab, d, c):
    return tab.get(c, {}).get(d, np.nan)


def chain(tab, var, d_a1, d_pre, start):
    """A1(d_a1 애프터) → P04..P09(d_pre) → O(d_pre). (가격, 쓴 칸, 첫 봉 분)."""
    L, mode = var
    seq = (["A1"] if start == "A1" else []) + PRE[0 if start == "A1" else PRE.index(start):] + ["O"]
    for s in seq:
        if s == "O":
            v, dd, tk = g(tab, d_pre, "O"), d_pre, "TO"
        else:
            st = a1_start(d_a1) if s == "A1" else int(s[1:]) * 60
            dd = d_a1 if s == "A1" else d_pre
            k = wkey(L, mode, st)
            v, tk = g(tab, dd, k), "T" + k
        if np.isfinite(v):
            return v, s, dd, g(tab, dd, tk)
    return np.nan, None, None, np.nan


def prices(tab, var, t, e, x, tm):
    """(진입가, 쓴 칸, 진입 날짜, 진입 첫 봉 분, X1가, X2가)."""
    ox = g(tab, x, "O")
    if tm == "A0":
        return g(tab, t, "C"), "A0", t, g(tab, t, "TC"), ox, g(tab, e, "C")
    if tm in ("O", "M10"):
        return g(tab, e, tm), tm, e, (g(tab, e, "TO") if tm == "O" else 595), ox, g(tab, x, tm)
    en, es, ed, et = chain(tab, var, t, e, tm)
    xp = chain(tab, var, e, x, tm)[0]
    return en, es, ed, et, ox, xp


def load_year(year):
    c = CFG[year]
    sess = sessions(c["cache"])
    sset = set(sess)
    nxt = {s: sess[i + 1] for i, s in enumerate(sess[:-1])}
    uni = sorted(universe())
    tabs = {tk: tick_table(c["cache"] / f"{tk}.parquet", sset) for tk in uni if (c["cache"] / f"{tk}.parquet").exists()}
    pk = pd.read_csv(SEMI / "accel2" / "results" / "indep" / f"picks_{year}.csv", dtype=str)
    pk = pk[pk.held == "True"]
    pk = pk[(pk.entry_date >= c["e0"]) & (pk.entry_date <= c["e1"])]
    days = []
    for e, gg in pk.groupby("entry_date", sort=True):
        t = gg.decision_date.iloc[0]
        assert nxt[t] == e and nxt[e] == gg.exit_date.iloc[0], (t, e)
        days.append((t, e, nxt[e], list(gg.ticker)))
    return dict(sess=sess, tabs=tabs, days=days, uni=uni, absent=[t for t in uni if t not in tabs])


def compute(Y, var):
    """일별 표(convention 열)와 고른 종목 기록."""
    tabs, cols, recs = Y["tabs"], {}, []
    for t, e, x, picks in Y["days"]:
        for tm in TIMINGS:
            p1, p2 = [], []
            for tk in picks:
                en, es, ed, et, x1, x2 = prices(tabs[tk], var, t, e, x, tm)
                recs.append(dict(t=t, e=e, x=x, tk=tk, tm=tm, en=en, slot=es, ed=ed, emin=et, x1=x1, x2=x2,
                                 prev_c=g(tabs[tk], t, "C"), next_o=g(tabs[tk], e, "O")))
                if np.isfinite(en) and np.isfinite(x1):
                    p1.append(x1 / en - 1)
                if np.isfinite(en) and np.isfinite(x2):
                    p2.append(x2 / en - 1)
            q1, q2 = [], []
            for tk, tab in tabs.items():
                en, es, ed, et, x1, x2 = prices(tab, var, t, e, x, tm)
                if np.isfinite(en) and np.isfinite(x1):
                    q1.append(x1 / en - 1)
                if np.isfinite(en) and np.isfinite(x2):
                    q2.append(x2 / en - 1)
            for ex, a, b in (("X1", p1, q1), ("X2", p2, q2)):
                cols.setdefault(f"{tm}|{ex}", {})[e] = np.mean(a) if a else np.nan
                cols.setdefault(f"EW|{tm}|{ex}", {})[e] = np.mean(b) if b else np.nan
    D = pd.DataFrame(cols).sort_index()
    for ex in EXITS:
        D[f"PM6|{ex}"] = D[[f"{p}|{ex}" for p in PRE]].mean(axis=1)
        D[f"EW|PM6|{ex}"] = D[[f"EW|{p}|{ex}" for p in PRE]].mean(axis=1)
    D.index.name = "entry_date"
    R = pd.DataFrame(recs)
    R["r1"] = R.x1 / R.en - 1
    return D, R


def pm6_minus_o(D, a, b, col="PM6|X1"):
    s = D.loc[a:b]
    return 100 * (cum(s[col]) - cum(s["O|X1"]))


# ------------------------------------------------------------------ 1) 대조
def reconcile(year, D):
    a = pd.read_csv(PM / "results" / "main" / f"daily_{year}.csv", index_col=0)
    b = pd.read_csv(PM / "results" / "indep" / f"daily_{year}.csv", index_col=0)
    a.index, b.index, D = a.index.astype(str), b.index.astype(str), D.copy()
    out = {"cols_main": a.shape[1], "cols_indep": b.shape[1], "col_set_equal": set(a.columns) == set(b.columns),
           "dates_main": len(a), "dates_indep": len(b), "dates_verify": len(D)}
    com = a.index.intersection(b.index).intersection(D.index)
    out["common_dates"] = len(com)
    res = {}
    for name, x, y in (("main_vs_indep", a, b), ("main_vs_verify", a, D), ("indep_vs_verify", b, D)):
        diff = (x.loc[com, list(a.columns)] - y.loc[com, list(a.columns)]).abs()
        nanmis = int(((x.loc[com, list(a.columns)].isna()) != (y.loc[com, list(a.columns)].isna())).sum().sum())
        mx = diff.max()
        res[name] = {"max_abs_diff_any_col": float(mx.max()), "worst_col": str(mx.idxmax()),
                     "cols_with_diff_gt_1e-10": [c for c in mx.index if mx[c] > 1e-10],
                     "days_with_diff_gt_1e-10": int((diff > 1e-10).any(axis=1).sum()), "nan_mismatch": nanmis}
    out["pairs"] = res
    out["note"] = "CSV는 %.12g로 저장돼 1e-12 안팎 차이는 반올림이다"
    # 기준점
    ref = pd.read_parquet(SEMI / "accel2" / "results" / "indep" / f"returns_{year}.parquet")
    ref.index = ref.index.strftime("%Y-%m-%d")
    anc = {}
    for name, x in (("main", a), ("indep", b), ("verify", D)):
        c2 = x.index.intersection(ref.index)
        anc[name] = {"common": len(c2), "O|X1": float((x.loc[c2, "O|X1"] - ref.loc[c2, NAME]).abs().max()),
                     "EW|O|X1": float((x.loc[c2, "EW|O|X1"] - ref.loc[c2, "EW"]).abs().max())}
        anc[name]["pass"] = anc[name]["O|X1"] < 1e-12 and anc[name]["EW|O|X1"] < 1e-12
    out["anchor"] = anc
    return out


def hand_example(year, Y, R, D, tm):
    """원 봉만으로 그날 고른 종목 전부를 손계산(파이썬 합)해 CSV 두 개와 비교. 대체가 일어난 첫날을 고른다."""
    sub = R[(R.tm == tm) & (R.slot != tm)]
    e = sub.e.iloc[0] if len(sub) else R.e.iloc[0]
    t, x = R[R.e == e].t.iloc[0], R[R.e == e].x.iloc[0]
    picks = list(R[(R.e == e) & (R.tm == tm)].tk)
    cache = CFG[year]["cache"]
    rows, rets = [], []
    for tk in picks:
        b = pd.read_parquet(cache / f"{tk}.parquet")
        used = None
        for h in range(int(tm[1:]), 10):
            w = b.loc[f"{e} {h:02d}:00":f"{e} {h:02d}:25"]
            w = w[w.Volume > 0]
            if len(w):
                used = (f"P{h:02d}", w)
                break
        if used is None:
            ob = b.loc[f"{e} 09:30":f"{e} 09:55"]
            px, slot, wr = float(ob.Open.iloc[0]), "O", ob.iloc[:1]
        else:
            slot, w = used
            vwp = [vv if np.isfinite(vv) else cc for vv, cc in zip(w.VWAP, w.Close)]
            px = sum(p * v for p, v in zip(vwp, w.Volume)) / sum(w.Volume)
            wr = w
        xb = b.loc[f"{x} 09:30":f"{x} 09:55"].iloc[:1]
        xo = float(xb.Open.iloc[0])
        rets.append(xo / px - 1)
        rows.append({"ticker": tk, "slot_used": slot, "entry_px": px, "exit_bar_t+2_0930_open": xo, "ret": xo / px - 1,
                     "entry_bars": [{"t": str(i), "Close": float(rr.Close), "Volume": int(rr.Volume),
                                     "VWAP": float(rr.VWAP)} for i, rr in wr.iterrows()]})
    hand = float(np.mean(rets))
    m = pd.read_csv(PM / "results" / "main" / f"daily_{year}.csv", index_col=0).loc[e, f"{tm}|X1"]
    i = pd.read_csv(PM / "results" / "indep" / f"daily_{year}.csv", index_col=0).loc[e, f"{tm}|X1"]
    return {"decision_t": t, "entry_date": e, "exit_date": x, "timing": tm, "rows": rows, "hand_mean": hand,
            "main_csv": float(m), "indep_csv": float(i), "abs_diff_main": abs(hand - m), "abs_diff_indep": abs(hand - i)}


# ------------------------------------------------------------------ 2) 판정
def criteria(D26, D25, R26):
    v = {k: pm6_minus_o(D26, a, b) for k, (a, b) in W26.items()}
    v25 = pm6_minus_o(D25, *W25["full"])
    mon = {}
    for mth, s in D26.groupby(D26.index.str[:7]):
        mon[mth] = r(100 * (cum(s["PM6|X1"]) - cum(s["O|X1"])), 3)
    pos = sum(1 for x in mon.values() if x > 0)
    e = R26[R26.tm.isin(PRE)]
    fb = float(np.mean([(e[e.tm == p].slot != p).mean() for p in PRE]))
    c = {"1": {"11-02~12-16": r(v["11-02~12-16"], 3), "Q4": r(v["Q4 10-01~12-16"], 3),
               "pass": v["11-02~12-16"] > 0 and v["Q4 10-01~12-16"] > 0},
         "2": {"05-08~06-30": r(v["05-08~06-30"], 3), "07-01~10-30": r(v["07-01~10-30"], 3),
               "pass": v["05-08~06-30"] > 0 and v["07-01~10-30"] > 0},
         "3": {"2025_full": r(v25, 3), "pass": v25 > 0},
         "4": {"monthly_pp": mon, "positive": pos, "n": len(mon), "pass": pos >= 5},
         "5": {"picks_P04_P09_fallback_share": r(fb), "per_timing": {p: r((e[e.tm == p].slot != p).mean()) for p in PRE},
               "pass": fb <= 0.25}}
    allp = all(c[k]["pass"] for k in "12345")
    all_lower = all(v[k] < 0 for k in ["05-08~06-30", "07-01~10-30", "11-02~12-16", "Q4 10-01~12-16"])
    c["PM6_lower_in_every_2026_window"] = all_lower
    c["Dec_12-01~12-16_pp"] = r(v["Dec 12-01~12-16"], 3)
    c["verdict"] = "프리장 진입이 낫다 — 관찰" if allp else ("프리장 매수가 불리 — 시가 유지" if all_lower else "시가 유지")
    c["cum_table_X1_pct"] = {
        str(y): {wn: {tm: r(100 * cum(D.loc[a:b, f"{tm}|X1"]), 3) for tm in TIMINGS + ["PM6"]}
                 for wn, (a, b) in WINS[y].items()} for y, D in ((2026, D26), (2025, D25))}
    return c


# ------------------------------------------------------------------ 3) 적대 점검
def daily_from_R(R, col="r1"):
    """기록(고른 종목)에서 시각별 일평균(X1) → PM6·O."""
    p = R.groupby(["e", "tm"])[col].mean().unstack("tm")
    p["PM6"] = p[PRE].mean(axis=1)
    return p


def probe_badprint(Y, R, D, year):
    E = R[R.tm.isin(["A1"] + PRE) & (R.slot == R.tm)].copy()
    E["dev_prev_c"] = E.en / E.prev_c - 1
    E["dev_next_o"] = E.en / E.next_o - 1
    either = (E.dev_prev_c.abs() > 0.15) | (E.dev_next_o.abs() > 0.15)
    both = (E.dev_prev_c.abs() > 0.15) & (E.dev_next_o.abs() > 0.15)
    fl = E[either]
    # 유니버스 전체(진입 창, 원 창만)
    tabs, n_uni_e, n_uni_b, n_uni = Y["tabs"], 0, 0, 0
    for t, e, x, _ in Y["days"]:
        for tk, tab in tabs.items():
            for tm in ["A1"] + PRE:
                en, es, *_ = chain(tab, BASE_VAR, t, e, tm)
                if es != tm:
                    continue
                pc, no = g(tab, t, "C"), g(tab, e, "O")
                n_uni += 1
                a1, a2 = abs(en / pc - 1) > 0.15, abs(en / no - 1) > 0.15
                n_uni_e += int(a1 or a2)
                n_uni_b += int(a1 and a2)
    R2 = R.copy()
    key = set(zip(fl.e, fl.tk, fl.tm))
    R2.loc[[k in key for k in zip(R2.e, R2.tk, R2.tm)], "r1"] = np.nan
    p = daily_from_R(R2)
    res = {}
    for wn, (a, b) in WINS[year].items():
        s = p.loc[a:b]
        res[wn] = {"PM6_minus_O_pp_flagged_removed": r(100 * (cum(s.PM6) - cum(s.O)), 3),
                   "PM6_minus_O_pp_base": r(pm6_minus_o(D, a, b), 3)}
    return {"rule": "원 창 체결(대체 아님) 진입 VWAP의 t 종가·t+1 시가 대비 |편차|>15%; either=둘 중 하나, both=둘 다",
            "picks_checked": int(len(E)), "picks_flagged_either": int(either.sum()), "picks_flagged_both": int(both.sum()),
            "picks_max_abs_dev_prev_close": r(E.dev_prev_c.abs().max()), "picks_max_abs_dev_next_open": r(E.dev_next_o.abs().max()),
            "picks_flagged_list": [{"entry": a.e, "ticker": a.tk, "timing": a.tm, "px": r(a.en), "prev_close": r(a.prev_c),
                                    "next_open": r(a.next_o), "dev_prev": r(a.dev_prev_c), "dev_next": r(a.dev_next_o)}
                                   for a in fl.itertuples()],
            "universe_checked": n_uni, "universe_flagged_either": n_uni_e, "universe_flagged_both": n_uni_b,
            "PM6_minus_O_with_flagged_removed": res}


def probe_windows(Y, year, D):
    out = {}
    for var in VARIANTS[1:]:
        Dv, Rv = compute(Y, var)
        nm = f"{var[0]}min_{var[1]}"
        fbp = float(np.mean([(Rv[Rv.tm == p].slot != p).mean() for p in PRE]))
        out[nm] = {"picks_P04_P09_fallback_share": r(fbp),
                   "PM6_minus_O_pp": {wn: r(pm6_minus_o(Dv, a, b), 3) for wn, (a, b) in WINS[year].items()},
                   "PM6_cum_pct": {wn: r(100 * cum(Dv.loc[a:b, "PM6|X1"]), 3) for wn, (a, b) in WINS[year].items()},
                   "O|X1_identical_to_base": bool((Dv["O|X1"] - D["O|X1"]).abs().max() < 1e-15)}
    out["base_30min_vwap"] = {"PM6_minus_O_pp": {wn: r(pm6_minus_o(D, a, b), 3) for wn, (a, b) in WINS[year].items()}}
    out["note"] = "프리 창은 09:30에서 자른다(60분 P09 = 09:00~09:30). first_close = 창 안 첫 거래 봉(거래량>0)의 종가. 대체 사슬도 같은 정의."
    return out


def probe_loo(R, year):
    a, b = WINS[year]["full 05-08~12-16" if year == 2026 else "full"]
    base_p = daily_from_R(R).loc[a:b]
    base = 100 * (cum(base_p.PM6) - cum(base_p.O))
    res = []
    for tk in sorted(R.tk.unique()):
        p = daily_from_R(R[R.tk != tk]).loc[a:b]
        d = 100 * (cum(p.PM6) - cum(p.O))
        res.append({"ticker": tk, "pick_days": int(R[(R.tk == tk) & (R.tm == "O")].e.between(a, b).sum()),
                    "PM6_minus_O_pp": r(d, 3), "change_pp": r(d - base, 3)})
    res.sort(key=lambda z: z["PM6_minus_O_pp"])
    return {"window": f"{a}~{b}", "base_PM6_minus_O_pp": r(base, 3), "n_tickers": len(res),
            "worst3_lowest": res[:3], "best3_highest": res[-3:][::-1],
            "n_removals_flipping_sign_positive": sum(1 for z in res if z["PM6_minus_O_pp"] > 0),
            "note": "한 종목을 고른 종목에서 빼고 그날 남은 종목 평균(남는 종목이 없는 날은 PM6·O 모두 빠짐)"}


def probe_gap(R, year):
    o = R[R.tm == "O"].copy()
    o["gap"] = o.next_o / o.prev_c - 1
    gap = o.groupby("e").gap.mean()
    p = daily_from_R(R)
    out = {}
    for wn, (a, b) in WINS[year].items():
        pw, gw = p.loc[a:b], gap.loc[a:b]
        blk = {}
        for lab, msk in (("gap_up", gw > 0), ("gap_down_or_flat", gw <= 0)):
            s = pw[msk.reindex(pw.index).fillna(False).to_numpy()]
            dd = (s.PM6 - s.O)
            blk[lab] = {"n_days": int(len(s)), "PM6_cum_pct": r(100 * cum(s.PM6), 3), "O_cum_pct": r(100 * cum(s.O), 3),
                        "PM6_minus_O_pp": r(100 * (cum(s.PM6) - cum(s.O)), 3),
                        "mean_daily_PM6_minus_O_pp": r(100 * dd.mean(), 4),
                        "mean_picks_gap_pct": r(100 * gw[msk].mean(), 3)}
            for ph in ["P04", "P09"]:
                blk[lab][f"{ph}_minus_O_pp"] = r(100 * (cum(s[ph]) - cum(s.O)), 3)
        out[wn] = blk
    out["note"] = "gap = 고른 종목 평균 (t+1 09:30 시가 / t 정규장 종가 − 1). 갭상승 날에 프리장 매수가 유리하다면 프리장 우위는 갭을 미리 잡는 것뿐"
    return out


def probe_dst(Y26, Y25, R26, R25):
    def load(p, name):
        spec = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    mm = load(PM / "code" / "main" / "run.py", "pm_main")
    mi = load(PM / "code" / "indep" / "run.py", "pm_indep")
    from datetime import date
    rows, mism = [], 0
    for Y in (Y26, Y25):
        for t, e, x, _ in Y["days"]:
            for d in (t, e):    # e = X2(A1) 매도 쪽 애프터 날짜
                mine = a1_start(d)
                im = mi.a1_start_min(d)
                mmh = 1140 if mm.is_edt(date.fromisoformat(d)) else 1080
                kst = pd.Timestamp(f"{d} {mine // 60:02d}:00", tz=TZ).tz_convert("Asia/Seoul")
                ok = mine == im == mmh and kst.hour == 8
                mism += int(not ok)
    focus = ["2026-10-29", "2026-10-30", "2026-11-02", "2026-11-03", "2025-03-06", "2025-03-07", "2025-03-10",
             "2025-03-11", "2025-10-30", "2025-10-31", "2025-11-03", "2025-11-04"]
    for d in focus:
        mine = a1_start(d)
        kst = pd.Timestamp(f"{d} {mine // 60:02d}:00", tz=TZ).tz_convert("Asia/Seoul")
        rows.append({"t": d, "A1_start_ET": f"{mine // 60:02d}:00", "utc_offset_h": pd.Timestamp(f"{d} 18:00", tz=TZ).utcoffset().total_seconds() / 3600,
                     "KST": kst.strftime("%Y-%m-%d %H:%M"), "main": 1140 if mm.is_edt(date.fromisoformat(d)) else 1080,
                     "indep": mi.a1_start_min(d)})
    # 반일장
    half = []
    for R in (R26, R25):
        for h in HALF:
            for role, col in (("decision_t", "t"), ("entry_t+1", "e"), ("exit_t+2", "x")):
                s = R[R[col] == h]
                if not len(s):
                    continue
                a0 = s[s.tm == "A0"]
                a1 = s[s.tm == "A1"]
                half.append({"date": h, "role": role, "picks": sorted(s.tk.unique()),
                             "A0_close_bar_min": sorted(set(int(v) for v in a0.emin.dropna())) if role == "decision_t" else None,
                             "A1_slots_used": a1.slot.value_counts().to_dict() if role == "decision_t" else None})
    # 미래 정보: 진입 시각이 t 정규장 마감 뒤인가
    la = []
    for R in (R26, R25):
        z = R[R.tm != "A0"].copy()
        close_min = np.where(z.t.isin(HALF), 780, 960)
        later = (z.ed > z.t) | ((z.ed == z.t) & (z.emin >= close_min))
        la.append({"rows": int(len(z)), "entries_not_after_t_close": int((~later).sum()),
                   "A0_close_bar_min_set": sorted(set(int(v) for v in R[R.tm == "A0"].emin.dropna())),
                   "entry_after_t2_open": int((z.ed > z.x).sum())})
    # 반일장 애프터 봉 끝
    ah = {}
    for Y in (Y26, Y25):
        for h in HALF:
            p = (CFG[2026 if h.startswith("2026") else 2025]["cache"] / "NVDA.parquet")
            if (h.startswith("2026") and Y is Y26) or (h.startswith("2025") and Y is Y25):
                b = pd.read_parquet(p).loc[h:h]
                ah[h] = {"NVDA_last_bar_ET": str(b.index[-1].time()), "bars_ge_18h": int((b.index.hour >= 18).sum())}
    return {"A1_mapping_all_dates_mismatch_count": mism, "A1_focus": rows, "half_days": half,
            "half_day_afterhours_end": ah, "lookahead": {"2026": la[0], "2025": la[1]}}


def probe_recent(D):
    out = {}
    for wn, (a, b) in (("10-01~12-16", ("2026-10-01", "2026-12-16")), ("11-02~12-16", ("2026-11-02", "2026-12-16"))):
        s = D.loc[a:b]
        o = cum(s["O|X1"])
        dd = (s["PM6|X1"] - s["O|X1"]).dropna()
        tst = dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))
        row = {"n_days": int(len(s)), "O_cum_pct": r(100 * o, 3), "PM6_minus_O_pp": r(100 * (cum(s["PM6|X1"]) - o), 3),
               "paired_t_PM6_minus_O": r(tst, 3), "mean_daily_diff_pp": r(100 * dd.mean(), 4)}
        for p in PRE + ["A0", "A1", "M10"]:
            dp = (s[f"{p}|X1"] - s["O|X1"]).dropna()
            row[f"{p}_minus_O_pp"] = r(100 * (cum(s[f"{p}|X1"]) - o), 3)
            row[f"{p}_paired_t"] = r(dp.mean() / (dp.std(ddof=1) / np.sqrt(len(dp))), 3)
        out[wn] = row
    return out


def probe_boot(D):
    s = D.loc["2026-05-08":"2026-12-16", ["PM6|X1", "O|X1"]].dropna().to_numpy()
    n = len(s)
    obs = np.prod(1 + s[:, 0]) - np.prod(1 + s[:, 1])
    out = {"n_days": n, "observed_cum_diff_pp": r(100 * obs, 3), "reps": 1000, "seed": SEED}
    for L in (5, 1, 10):
        rng = np.random.default_rng(SEED)
        res = np.empty(1000)
        nb = int(np.ceil(n / L))
        for i in range(1000):
            st = rng.integers(0, n - L + 1, nb)
            idx = (st[:, None] + np.arange(L)[None, :]).ravel()[:n]
            x = s[idx]
            res[i] = np.prod(1 + x[:, 0]) - np.prod(1 + x[:, 1])
        out[f"block{L}"] = {"share_positive": r((res > 0).mean()), "p05_pp": r(100 * np.percentile(res, 5), 2),
                            "median_pp": r(100 * np.median(res), 2), "p95_pp": r(100 * np.percentile(res, 95), 2)}
    out["note"] = "이동 블록 부트스트랩(주 = 블록 5거래일, 1·10은 민감도). 통계량 = Π(1+PM6) − Π(1+O)"
    return out


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fz = json.loads((PM / "freeze.json").read_text(encoding="utf-8"))
    brief_ok = hashlib.sha256((PM / "BRIEF.md").read_bytes()).hexdigest() == fz["brief_sha256"]
    picks_ok = {k: hashlib.sha256((SEMI / k).read_bytes()).hexdigest()[:12] == v for k, v in fz["picks_sha12"].items()}
    mani = {}
    for y, c in CFG.items():
        m = manifest.verify(c["manifest"])
        mani[str(y)] = manifest.sha12(m)
        assert mani[str(y)] == c["sha"], (y, mani[str(y)])
    assert brief_ok and all(picks_ok.values())
    Y = {y: load_year(y) for y in CFG}
    DR = {y: compute(Y[y], BASE_VAR) for y in CFG}
    out = {"inputs": {"brief_sha_ok": brief_ok, "picks_sha_ok": picks_ok, "manifests": mani},
           "cost": "0% 본값", "universe_n": {str(y): len(Y[y]["tabs"]) for y in CFG},
           "absent": {str(y): Y[y]["absent"] for y in CFG}, "entry_days": {str(y): len(Y[y]["days"]) for y in CFG}}
    out["1_reconcile"] = {str(y): reconcile(y, DR[y][0]) for y in CFG}
    out["1_hand_examples"] = [hand_example(2026, Y[2026], DR[2026][1], DR[2026][0], "P05"),
                              hand_example(2025, Y[2025], DR[2025][1], DR[2025][0], "P06")]
    out["2_criteria"] = criteria(DR[2026][0], DR[2025][0], DR[2026][1])
    out["3a_badprint"] = {str(y): probe_badprint(Y[y], DR[y][1], DR[y][0], y) for y in CFG}
    out["3b_window_def"] = {str(y): probe_windows(Y[y], y, DR[y][0]) for y in CFG}
    out["3c_leave_one_ticker_out"] = {str(y): probe_loo(DR[y][1], y) for y in CFG}
    out["3d_gap_split"] = {str(y): probe_gap(DR[y][1], y) for y in CFG}
    out["3e_dst_halfday_lookahead"] = probe_dst(Y[2026], Y[2025], DR[2026][1], DR[2025][1])
    out["3f_recent"] = probe_recent(DR[2026][0])
    out["3g_bootstrap_2026"] = probe_boot(DR[2026][0])
    (OUT / "verify.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    c = out["2_criteria"]
    print("verdict", c["verdict"], {k: c[k]["pass"] for k in "12345"})
    for y in CFG:
        print(y, json.dumps(out["1_reconcile"][str(y)]["pairs"], default=str))
        print(y, json.dumps(out["1_reconcile"][str(y)]["anchor"]))


if __name__ == "__main__":
    main()
