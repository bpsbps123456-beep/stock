"""가속 상위 3 프리장 진입 시각 비교 — 주 엔진(premkt/BRIEF.md 사전 등록 설계 그대로).

종목은 3세대 대표 `S2|60m|W2|K3|TOP`의 picks(held==True)를 그대로 쓰고, 매수 시각만 바꾼다.
  진입: A0 A1 P04 P05 P06 P07 P08 P09 O M10 / 매도: X1(t+2 정규장 시가), X2(같은 시각).
  창 VWAP W(d,h) = 시작 시각 [h, h+30분), 거래량>0 봉의 Σ(VWAP×Vol)/ΣVol(봉 VWAP 결측이면 종가).
  대체 사슬: A1 → P04 → … → P09 → O(창에 거래가 없으면 다음 창).
  EW = 같은 진입·매도 정의로 가격이 다 있는 유니버스 전 종목 평균. 비용 본값 0%.
실행: py run.py (작업 폴더 무관). 결과: premkt/results/main/
"""
import hashlib
import json
import os
import sys
from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PM = os.path.abspath(os.path.join(HERE, "..", ".."))           # premkt/
F = os.path.dirname(PM)                                        # semi_rs_20261218/
ROOT = os.path.abspath(os.path.join(F, "../../../.."))         # 저장소 루트
OUT = os.path.join(PM, "results", "main")
sys.path.insert(0, os.path.join(F, "code"))
sys.path.insert(0, ROOT)
from universe import universe  # noqa: E402
from gbrc import manifest  # noqa: E402

NY = ZoneInfo("America/New_York")
NAME = "S2|60m|W2|K3|TOP"
HALF = {date(2026, 11, 27), date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)}
CACHE = {2026: os.path.join(F, "cache", "sip5m"), 2025: os.path.join(F, "cache", "sip5m_2025")}
MANI = {2026: (os.path.join(F, "inputs_manifest.json"), "ffb8e763b1cd"),
        2025: (os.path.join(F, "accel2", "inputs_manifest_2025.json"), "28cc0b97d16f")}
PICKS = {y: os.path.join(F, "accel2", "results", "indep", f"picks_{y}.csv") for y in (2026, 2025)}
RETS = {y: os.path.join(F, "accel2", "results", "indep", f"returns_{y}.parquet") for y in (2026, 2025)}
EVAL = {2026: ("2026-05-08", "2026-12-16"), 2025: ("2025-03-10", "2025-12-30")}
WINDOWS = {2026: [("05-08~06-30", "2026-05-08", "2026-06-30"), ("07-01~10-30", "2026-07-01", "2026-10-30"),
                  ("11-02~12-16", "2026-11-02", "2026-12-16"), ("Q4 10-01~12-16", "2026-10-01", "2026-12-16"),
                  ("Dec 12-01~12-16", "2026-12-01", "2026-12-16"), ("full 05-08~12-16", "2026-05-08", "2026-12-16")],
           2025: [("full 03-10~12-30", "2025-03-10", "2025-12-30"), ("03-10~06-30", "2025-03-10", "2025-06-30"),
                  ("07-01~12-30", "2025-07-01", "2025-12-30")]}
SEG_WINDOWS = {2026: WINDOWS[2026][:3] + [WINDOWS[2026][5]], 2025: WINDOWS[2025][:1]}
PH = ["P04", "P05", "P06", "P07", "P08", "P09"]
TIMINGS = ["A0", "A1"] + PH + ["O", "M10"]
EXITS = ["X1", "X2"]
OPEN_MIN = 570
WIN_START = {f"W{h:02d}": h * 60 for h in (4, 5, 6, 7, 8, 9, 18, 19)}
SPREADS = [0.001, 0.0025, 0.005]
ANOM = 0.15


# ---------------------------------------------------------------- 자료
def mins(idx):
    return idx.hour * 60 + idx.minute


def sessions(cache):
    spy = pd.read_parquet(os.path.join(cache, "SPY.parquet"))
    m = mins(spy.index)
    return sorted(set(spy[(m >= OPEN_MIN) & (m < 960)].index.date))


def ticker_table(path, sess_set):
    """날짜별 O, M10, C(정규장 마지막 봉 종가), 창 VWAP·거래대금, 정규장 첫·마지막 봉 거래대금."""
    df = pd.read_parquet(path)
    m = np.asarray(mins(df.index))
    d = np.asarray(df.index.date)
    vol = df["Volume"].to_numpy().astype(float)
    px = np.where(np.isfinite(df["VWAP"].to_numpy()), df["VWAP"].to_numpy(), df["Close"].to_numpy())
    pv = px * vol
    out = {}
    # 창 VWAP(거래량>0 봉)
    for k, s in WIN_START.items():
        sel = (m >= s) & (m < s + 30) & (vol > 0)
        g = pd.DataFrame({"d": d[sel], "pv": pv[sel], "v": vol[sel]}).groupby("d").sum()
        out[k] = g["pv"] / g["v"]
        out["DV" + k[1:]] = g["pv"]
    # 정규장 봉(세션일, 5분 정렬, 마감 전)
    close_min = np.array([780 if x in HALF else 960 for x in d])
    insess = np.array([x in sess_set for x in d])
    reg = insess & (m >= OPEN_MIN) & (m < close_min) & ((m - OPEN_MIN) % 5 == 0)
    r = pd.DataFrame({"d": d[reg], "m": m[reg], "o": df["Open"].to_numpy()[reg], "c": df["Close"].to_numpy()[reg],
                      "pv": pv[reg]}).sort_values(["d", "m"])
    f30 = r[r.m < 600]
    g1 = f30.groupby("d")
    out["O"] = g1["o"].first()
    out["DVO"] = g1["pv"].first()
    out["M10"] = g1["c"].last()     # 09:55 봉 종가, 없으면 09:30~09:55 마지막 봉 종가
    gr = r.groupby("d")
    out["C"] = gr["c"].last()
    out["DVC"] = gr["pv"].last()
    return pd.DataFrame(out)


def is_edt(d):
    return datetime.combine(d, time(12), NY).utcoffset().total_seconds() == -4 * 3600


# ---------------------------------------------------------------- 가격 사슬
def chain(tab, keys):
    """keys = [(date, col), ...] 순서대로 첫 유효값. 반환 (가격, 사용 위치 index, 마지막(O) 여부)."""
    for i, (d, c) in enumerate(keys):
        v = tab.at[d, c] if d in tab.index else np.nan
        if np.isfinite(v):
            return v, i
    return np.nan, -1


def a1col(d):
    return "W19" if is_edt(d) else "W18"


def entry_keys(tm, t, t1):
    if tm == "A0":
        return [(t, "C")]
    if tm == "O":
        return [(t1, "O")]
    if tm == "M10":
        return [(t1, "M10")]
    pre = [(t1, "W" + p[1:]) for p in PH]
    if tm == "A1":
        return [(t, a1col(t))] + pre + [(t1, "O")]
    i = PH.index(tm)
    return pre[i:] + [(t1, "O")]


def exit_keys(tm, ex, t1, t2):
    if ex == "X1":
        return [(t2, "O")]
    if tm == "A0":
        return [(t1, "C")]
    if tm == "O":
        return [(t2, "O")]
    if tm == "M10":
        return [(t2, "M10")]
    pre = [(t2, "W" + p[1:]) for p in PH]
    if tm == "A1":
        return [(t1, a1col(t1))] + pre + [(t2, "O")]
    i = PH.index(tm)
    return pre[i:] + [(t2, "O")]


# ---------------------------------------------------------------- 보조
def cum(s):
    s = pd.Series(s).dropna()
    return float((1 + s).prod() - 1)


def sha12(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


def r4(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def check_inputs():
    fz = json.load(open(os.path.join(PM, "freeze.json"), encoding="utf-8"))
    with open(os.path.join(PM, "BRIEF.md"), "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == fz["brief_sha256"], "BRIEF.md가 고정본과 다르다"
    for rel, h in fz["picks_sha12"].items():
        assert sha12(os.path.join(F, rel)) == h, f"picks 바뀜: {rel}"
    got = {}
    for y, (p, h) in MANI.items():
        m = manifest.verify(p)          # 다르면 ManifestMismatch로 멈춘다
        assert manifest.sha12(m) == h, (y, manifest.sha12(m), h)
        got[str(y)] = manifest.sha12(m)
    return got


# ---------------------------------------------------------------- 한 해
def run_year(year):
    cache = CACHE[year]
    days = sessions(cache)
    sset = set(days)
    nxt = {days[i]: days[i + 1] for i in range(len(days) - 1)}
    tick = sorted(universe())
    tabs, absent = {}, []
    for T in tick:
        p = os.path.join(cache, f"{T}.parquet")
        if not os.path.exists(p):
            absent.append(T)
            continue
        tabs[T] = ticker_table(p, sset)

    pk = pd.read_csv(PICKS[year])
    pk = pk[pk.held.astype(str) == "True"].copy()
    a, b = EVAL[year]
    pk = pk[(pk.entry_date >= a) & (pk.entry_date <= b)]
    ent_dates = sorted(pk.entry_date.unique())
    # 날짜 정합
    for _, r in pk.drop_duplicates("entry_date").iterrows():
        t = date.fromisoformat(r.decision_date)
        assert nxt[t] == date.fromisoformat(r.entry_date) and nxt[nxt[t]] == date.fromisoformat(r.exit_date), r

    rec = []          # (entry_date, ticker, is_pick, timing, exit, ret, ent_px, ex_px, ent_pos, ex_pos, ent_len, ex_len, dv_nom, dv_used)
    seg_rows = []
    for ed in ent_dates:
        t1 = date.fromisoformat(ed)
        rows = pk[pk.entry_date == ed]
        t = date.fromisoformat(rows.decision_date.iloc[0])
        t2 = nxt[t1]
        picks = set(rows.ticker)
        for T, tab in tabs.items():
            is_pick = T in picks
            for tm in TIMINGS:
                ek = entry_keys(tm, t, t1)
                ep, epos = chain(tab, ek)
                # 창 거래대금(명목 창, 실제 쓴 창)
                if tm in ("A1",) + tuple(PH):
                    nd, nc = ek[0]
                    dvn = tab.at[nd, "DV" + nc[1:]] if nd in tab.index else np.nan
                    dvn = 0.0 if not np.isfinite(dvn) else dvn
                    if epos >= 0:
                        ud, uc = ek[epos]
                        dvu = tab.at[ud, "DVO" if uc == "O" else "DV" + uc[1:]]
                    else:
                        dvu = np.nan
                elif tm == "O":
                    dvn = dvu = tab.at[t1, "DVO"] if t1 in tab.index else np.nan
                elif tm == "M10":
                    dvn = dvu = np.nan   # M10은 체결 창이 아니라 봉 종가라 따로 둔다(아래)
                else:
                    dvn = dvu = tab.at[t, "DVC"] if t in tab.index else np.nan
                for ex in EXITS:
                    xk = exit_keys(tm, ex, t1, t2)
                    xp, xpos = chain(tab, xk)
                    ret = xp / ep - 1 if np.isfinite(ep) and np.isfinite(xp) else np.nan
                    rec.append((ed, T, is_pick, tm, ex, ret, ep, xp, epos, xpos, len(ek), len(xk), dvn, dvu))
            # 구간 점
            pts = {"A0": chain(tab, entry_keys("A0", t, t1))[0], "A1": chain(tab, entry_keys("A1", t, t1))[0],
                   "P04": chain(tab, entry_keys("P04", t, t1))[0], "P08": chain(tab, entry_keys("P08", t, t1))[0],
                   "O": chain(tab, [(t1, "O")])[0], "M10": chain(tab, [(t1, "M10")])[0],
                   "C1": chain(tab, [(t1, "C")])[0], "O2": chain(tab, [(t2, "O")])[0],
                   "A0ref": tab.at[t, "C"] if t in tab.index else np.nan}
            seg_rows.append(dict(entry_date=ed, ticker=T, is_pick=is_pick, **pts))
    R = pd.DataFrame(rec, columns=["entry_date", "ticker", "is_pick", "timing", "exit", "ret", "ent_px", "ex_px",
                                   "ent_pos", "ex_pos", "ent_len", "ex_len", "dv_nom", "dv_used"])
    SEG = pd.DataFrame(seg_rows)
    # 고른 종목은 모든 시각·매도에서 가격이 있어야 한다(O가 있으면 사슬 끝 O로 반드시 채워짐)
    miss = R[R.is_pick & R.ret.isna()]
    assert miss.empty, miss.head()
    return dict(days=days, absent=absent, R=R, SEG=SEG, tickers=sorted(tabs), dates=ent_dates, picks=pk)


# ---------------------------------------------------------------- 일별 표
def daily(R, mask=None):
    """일별 picks 평균·EW 평균 표(convention 열)."""
    Rm = R if mask is None else R[mask]
    P = Rm[Rm.is_pick].groupby(["entry_date", "timing", "exit"])["ret"].mean().unstack(["timing", "exit"])
    E = Rm.dropna(subset=["ret"]).groupby(["entry_date", "timing", "exit"])["ret"].mean().unstack(["timing", "exit"])
    out = {}
    for tm in TIMINGS:
        for ex in EXITS:
            out[f"{tm}|{ex}"] = P[(tm, ex)]
    for tm in TIMINGS:
        for ex in EXITS:
            out[f"EW|{tm}|{ex}"] = E[(tm, ex)]
    D = pd.DataFrame(out)
    for ex in EXITS:
        D[f"PM6|{ex}"] = D[[f"{p}|{ex}" for p in PH]].mean(axis=1)
        D[f"EW|PM6|{ex}"] = D[[f"EW|{p}|{ex}" for p in PH]].mean(axis=1)
    D.index.name = "entry_date"
    return D.sort_index()


def window_stats(D, a, b, timings=TIMINGS + ["PM6"]):
    s = D.loc[a:b]
    res = {"n_days": int(len(s)), "first": s.index[0] if len(s) else None, "last": s.index[-1] if len(s) else None}
    for ex in EXITS:
        co = cum(s[f"O|{ex}"])
        for tm in timings:
            c, ce = cum(s[f"{tm}|{ex}"]), cum(s[f"EW|{tm}|{ex}"])
            res[f"{tm}|{ex}"] = {"cum%": r4(c * 100), "cum_EW%": r4(ce * 100), "excess_pp": r4((c - ce) * 100),
                                 "vs_O_pp": r4((c - co) * 100)}
    return res


def monthly(D, year):
    out = {}
    for mth, s in D.groupby(D.index.str[:7]):
        co = cum(s["O|X1"])
        row = {"n_days": int(len(s)), "O_cum%": r4(co * 100)}
        for tm in TIMINGS + ["PM6"]:
            if tm == "O":
                continue
            row[f"{tm}-O_pp"] = r4((cum(s[f"{tm}|X1"]) - co) * 100)
        out[mth] = row
    return out


# ---------------------------------------------------------------- 대체 비율
def fallback(Y):
    R = Y["R"]
    out = {}
    for tm in ["A1"] + PH:
        rt = R[(R.timing == tm)]
        d = {}
        for grp, sub in (("picks", rt[rt.is_pick]), ("EW_universe", rt[rt.ret.notna() | True])):
            # 진입(X1 행에서 한 번만), X2 매도
            e = sub[sub.exit == "X1"]
            e = e[e.ent_pos >= 0]
            x2 = sub[(sub.exit == "X2") & (sub.ex_pos >= 0)]
            if grp == "EW_universe":
                e = e[e.ret.notna()]
                x2 = x2[x2.ret.notna()]
            d[grp] = {"entry": {"n": int(len(e)), "fallback_share": r4((e.ent_pos > 0).mean()),
                                "to_O_share": r4((e.ent_pos == e.ent_len - 1).mean())},
                      "X2_exit": {"n": int(len(x2)), "fallback_share": r4((x2.ex_pos > 0).mean()),
                                  "to_O_share": r4((x2.ex_pos == x2.ex_len - 1).mean())}}
        out[tm] = d
    pe = R[R.is_pick & (R.exit == "X1") & R.timing.isin(PH)]
    out["PH_mean_picks_entry_fallback_share"] = r4(np.mean([out[p]["picks"]["entry"]["fallback_share"] for p in PH]))
    out["PH_mean_picks_entry_to_O_share"] = r4(np.mean([out[p]["picks"]["entry"]["to_O_share"] for p in PH]))
    out["PH_mean_EW_entry_fallback_share"] = r4(np.mean([out[p]["EW_universe"]["entry"]["fallback_share"] for p in PH]))
    pt = pe.assign(fb=pe.ent_pos > 0).groupby("ticker")["fb"].agg(["size", "mean"])
    out["picks_entry_fallback_by_ticker_PH"] = {k: {"n": int(v["size"]), "share": r4(v["mean"])}
                                                for k, v in pt.sort_values("mean", ascending=False).iterrows()}
    return out


# ---------------------------------------------------------------- 구간 분해
SEGS = [("A0->A1", "A0", "A1"), ("A1->P04", "A1", "P04"), ("P04->P08", "P04", "P08"), ("P08->O", "P08", "O"),
        ("O->M10", "O", "M10"), ("M10->C1", "M10", "C1"), ("C1->O2", "C1", "O2")]


def segments(Y):
    S = Y["SEG"].copy()
    pts = ["A0", "A1", "P04", "P08", "O", "M10", "C1", "O2"]
    S = S[S[pts].notna().all(axis=1)]
    for nm, a, b in SEGS:
        S[nm] = np.log(S[b] / S[a])
    S["total A0->O2"] = np.log(S["O2"] / S["A0"])
    S["X1 O->O2"] = np.log(S["O2"] / S["O"])
    cols = [s[0] for s in SEGS] + ["total A0->O2", "X1 O->O2"]
    pk = S[S.is_pick].groupby("entry_date")[cols].mean()
    ew = S.groupby("entry_date")[cols].mean()
    diff = (pk - ew.loc[pk.index])
    return pk, ew, diff, cols


def seg_summary(pk, ew, diff, cols, windows):
    out = {}
    for nm, a, b in windows:
        out[nm] = {"n_days": int(len(diff.loc[a:b])),
                   "picks_minus_EW_pp_per_day": {c: r4(diff.loc[a:b, c].mean() * 100) for c in cols},
                   "picks_pp_per_day": {c: r4(pk.loc[a:b, c].mean() * 100) for c in cols},
                   "EW_pp_per_day": {c: r4(ew.loc[a:b, c].mean() * 100) for c in cols}}
    return out


# ---------------------------------------------------------------- 이상 체결
def anomaly(Y, D):
    """프리·애프터 창 가격(A1·P_h 진입, X2 매도)이 바로 앞 정규장 종가와 바로 뒤 정규장 시가 둘 다와 ±15% 넘게 다르면 이상."""
    R = Y["R"].copy()
    S = Y["SEG"].set_index(["entry_date", "ticker"])
    ext = R.timing.isin(["A1"] + PH)
    # 진입: 앞 = t 종가(A0ref), 뒤 = t+1 시가(O). 사슬이 O까지 간 경우는 검사하지 않음.
    key = list(zip(R.entry_date, R.ticker))
    prev_c = S["A0ref"].reindex(key).to_numpy()
    next_o = S["O"].reindex(key).to_numpy()
    c1 = S["C1"].reindex(key).to_numpy()
    o2 = S["O2"].reindex(key).to_numpy()
    ent_ext = ext.to_numpy() & (R.ent_pos.to_numpy() != R.ent_len.to_numpy() - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        bad_e = ent_ext & (np.abs(R.ent_px / prev_c - 1) > ANOM) & (np.abs(R.ent_px / next_o - 1) > ANOM)
        x2 = (R.exit == "X2").to_numpy() & ext.to_numpy() & (R.ex_pos.to_numpy() != R.ex_len.to_numpy() - 1)
        # X2 매도: A1은 t+1 애프터(앞 C1, 뒤 O2), P_h는 t+2 프리(앞 C1, 뒤 O2)
        bad_x = x2 & (np.abs(R.ex_px / c1 - 1) > ANOM) & (np.abs(R.ex_px / o2 - 1) > ANOM)
    R["bad"] = np.asarray(bad_e | bad_x)
    flagged = R[R.bad & R.is_pick]
    out = {"rule": "창 VWAP가 앞 정규장 종가·뒤 정규장 시가 둘 다와 ±15% 넘게 다름(사슬이 O로 간 경우 제외)",
           "picks_flagged_rows": int(len(flagged)),
           "universe_flagged_rows": int(R.bad.sum()),
           "picks_flagged_list": flagged[["entry_date", "ticker", "timing", "exit", "ent_px", "ex_px"]]
           .assign(ent_px=lambda x: x.ent_px.round(4), ex_px=lambda x: x.ex_px.round(4)).to_dict("records")}
    if R.bad.any():
        D2 = daily(R, ~R.bad)
        D2 = D2.fillna(D)   # 그날 고른 종목이 모두 빠진 경우는 원값(없음에 가까움)
        out["excluded_result"] = {nm: {f"{tm}|X1": window_stats(D2, a, b)[f"{tm}|X1"] for tm in ["PM6"] + PH + ["A1"]}
                                  for nm, a, b in WINDOWS[Y["year"]]}
    else:
        out["excluded_result"] = "해당 없음(0건)"
    return out


# ---------------------------------------------------------------- 유동성
def liquidity(Y):
    R = Y["R"]
    e = R[R.is_pick & (R.exit == "X1")]
    out = {"note": "A1·P_h = 명목 30분 창 Σ(VWAP×Vol)(거래 없으면 0) / used = 대체 사슬로 실제 쓴 창(O면 09:30 봉). "
                   "O = 09:30 첫 봉, A0 = t일 마지막 정규장 봉 거래대금(5분 하나). M10은 체결 창이 아니라 생략."}
    for tm in TIMINGS:
        s = e[e.timing == tm]
        if tm == "M10":
            continue
        n, u = s.dv_nom.dropna(), s.dv_used.dropna()
        out[tm] = {"n": int(len(n)), "median_usd": r4(n.median()), "p10_usd": r4(n.quantile(0.1)),
                   "used_median_usd": r4(u.median()), "used_p10_usd": r4(u.quantile(0.1)),
                   "zero_share": r4((n == 0).mean())}
    return out


# ---------------------------------------------------------------- 스프레드
def spread_sens(Y, D):
    R = Y["R"]
    ext_ent = R.timing.isin(["A1"] + PH) & (R.ent_pos != R.ent_len - 1)
    ext_ex = R.timing.isin(["A1"] + PH) & (R.exit == "X2") & (R.ex_pos != R.ex_len - 1)
    out = {"note": "매일 전량 교체 가정(그날 산 3종목을 매도 시각에 모두 판다). uniform = 모든 시각 진입·매도에 편도 s. "
                   "ext_only = 정규장 밖 체결(A1·P_h 창, 대체로 O에서 체결된 것은 제외)만 편도 s, 정규장 체결은 0. "
                   "순수익 = 매도가×(1−s)/(매수가×(1+s)) − 1. 본값 아님(비용 본값 0%)."}
    for s in SPREADS:
        blk = {}
        for mode in ("uniform", "ext_only"):
            if mode == "uniform":
                fe = np.full(len(R), s)
                fx = np.full(len(R), s)
            else:
                fe = np.where(ext_ent, s, 0.0)
                fx = np.where(ext_ex, s, 0.0)
            R2 = R.copy()
            R2["ret"] = (R.ex_px * (1 - fx)) / (R.ent_px * (1 + fe)) - 1
            D2 = daily(R2)
            blk[mode] = {}
            for nm, a, b in WINDOWS[Y["year"]]:
                ws = window_stats(D2, a, b)
                blk[mode][nm] = {tm: {"cum%": ws[f"{tm}|X1"]["cum%"], "vs_O_pp": ws[f"{tm}|X1"]["vs_O_pp"]}
                                 for tm in ["PM6"] + TIMINGS}
        out[f"{s * 100:g}%"] = blk
    return out


# ---------------------------------------------------------------- 메인
def main():
    os.makedirs(OUT, exist_ok=True)
    mani = check_inputs()
    summary = {"setting": NAME, "cost_baseline": "0%", "manifests_verified": mani,
               "brief_sha12": sha12(os.path.join(PM, "BRIEF.md")),
               "assumptions": [
                   "세션 = SPY 5분봉 09:30~16:00 봉이 있는 날; 조기 폐장 2026-11-27, 2025-07-03·11-28·12-24는 정규장 09:30~12:55",
                   "A0 = t일 마지막 정규장 봉 종가; A1 = t일 18:00(EST)/19:00(EDT) ET 30분 창, DST는 t일(X2는 t+1일) 정오 ET 오프셋",
                   "O = t+1 09:30~09:55 첫 정규장 봉 시가, M10 = 그 구간 마지막 봉 종가(보통 09:55)",
                   "창에 거래량>0 봉이 없으면 대체 사슬(A1→P04→…→P09→O), X2 매도도 같은 사슬(t+2 날짜, A1은 t+1 애프터부터)",
                   "PM6 = P04~P09 일별 수익 같은 비중 평균(일별 평균 뒤 누적)",
                   "EW = 같은 시각·매도로 가격이 다 있는 유니버스 종목 평균(2025는 CBRS 캐시 없음 → 50종목)",
                   "picks는 held==True만, 그날 수익은 고른 종목 평균",
               ]}
    fb_all, seg_all, liq_all, sp_all, an_all = {}, {}, {}, {}, {}
    D_by = {}
    for year in (2026, 2025):
        Y = run_year(year)
        Y["year"] = year
        D = daily(Y["R"])
        D_by[year] = D
        D.to_csv(os.path.join(OUT, f"daily_{year}.csv"), float_format="%.12g")
        # 기준점 확인
        ref = pd.read_parquet(RETS[year])
        ref.index = ref.index.strftime("%Y-%m-%d")
        com = D.index.intersection(ref.index)
        d1 = float((D.loc[com, "O|X1"] - ref.loc[com, NAME]).abs().max())
        d2 = float((D.loc[com, "EW|O|X1"] - ref.loc[com, "EW"]).abs().max())
        assert d1 < 1e-12 and d2 < 1e-12, (year, d1, d2)
        summary[str(year)] = {
            "sessions": len(Y["days"]), "tickers": len(Y["tickers"]), "absent": Y["absent"],
            "n_entry_days": int(len(D)), "first_entry": D.index[0], "last_entry": D.index[-1],
            "anchor_check": {"common_dates": int(len(com)), "max_abs_diff_O|X1": d1, "max_abs_diff_EW|O|X1": d2},
            "windows": {nm: window_stats(D, a, b) for nm, a, b in WINDOWS[year]},
            "monthly_X1": monthly(D, year)}
        fb_all[str(year)] = fallback(Y)
        pk, ew, diff, cols = segments(Y)
        seg_all[str(year)] = seg_summary(pk, ew, diff, cols, SEG_WINDOWS[year])
        liq_all[str(year)] = liquidity(Y)
        sp_all[str(year)] = spread_sens(Y, D)
        an_all[str(year)] = anomaly(Y, D)
        print(year, "anchor ok", d1, d2, "days", len(D))

    # 판정
    w26, w25 = summary["2026"]["windows"], summary["2025"]["windows"]
    v = lambda w, nm: w[nm]["PM6|X1"]["vs_O_pp"]
    mon = summary["2026"]["monthly_X1"]
    mpos = sum(1 for r in mon.values() if r["PM6-O_pp"] > 0)
    fb26 = fb_all["2026"]["PH_mean_picks_entry_fallback_share"]
    crit = {
        "1_recent_11-02~12-16_and_Q4": {"11-02~12-16": v(w26, "11-02~12-16"), "Q4": v(w26, "Q4 10-01~12-16"),
                                        "pass": v(w26, "11-02~12-16") > 0 and v(w26, "Q4 10-01~12-16") > 0},
        "2_earlier_05-08~06-30_and_07-01~10-30": {"05-08~06-30": v(w26, "05-08~06-30"),
                                                   "07-01~10-30": v(w26, "07-01~10-30"),
                                                   "pass": v(w26, "05-08~06-30") > 0 and v(w26, "07-01~10-30") > 0},
        "3_2025_full": {"full": v(w25, "full 03-10~12-30"), "pass": v(w25, "full 03-10~12-30") > 0},
        "4_monthly_2026_ge5_of_8": {"positive_months": mpos, "n_months": len(mon), "pass": mpos >= 5},
        "5_picks_PH_fallback_le_25pct": {"share": fb26, "pass": fb26 <= 0.25},
    }
    all_pass = all(c["pass"] for c in crit.values())
    w_brief = ["05-08~06-30", "07-01~10-30", "11-02~12-16", "Q4 10-01~12-16", "Dec 12-01~12-16"]
    all_neg = all(v(w26, nm) < 0 for nm in w_brief)
    verdict = "프리장 진입이 낫다 — 관찰" if all_pass else ("프리장 매수가 불리 — 시가 유지" if all_neg else "시가 유지")
    summary["criteria"] = crit
    summary["all_pass"] = all_pass
    summary["PM6_below_O_in_every_2026_window"] = all_neg
    summary["verdict"] = verdict
    summary["anomaly"] = {y: {k: v_ for k, v_ in a.items() if k != "excluded_result"} for y, a in an_all.items()}

    def dump(name, obj):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1, default=str)

    dump("summary.json", summary)
    dump("fallback.json", fb_all)
    dump("segments.json", {"note": "로그 수익 구간 평균(%p/일). 점: A0=t 종가, A1·P04·P08=대체 사슬 가격(빈 창은 다음 창→…→O, "
                                   "그래서 빈 창 구간은 0이 되고 움직임이 다음 구간으로 넘어감), O=t+1 시가, M10, C1=t+1 종가, "
                                   "O2=t+2 시가. 여덟 점이 모두 있는 종목-일만 씀(O가 있으면 모두 채워짐). "
                                   "EW = 그날 유니버스 전 종목 평균, picks = 고른 종목 평균(로그 평균).",
                           **seg_all})
    dump("liquidity.json", liq_all)
    dump("spread_sens.json", sp_all)
    dump("anomaly.json", an_all)
    print(json.dumps({"verdict": verdict, "criteria": crit}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
