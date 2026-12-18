"""입력 자료 품질 점검(QA) — 전략 수익은 계산하지 않는다(BRIEF §2·3·6의 자료만 본다).

점검 6가지:
 1. 범위: Yahoo가 못 준 나스닥 종목 수, 그중 NLIQ(종가≥$5·DV20≥$10M)에 한 번이라도 들었을 종목, DV20 상위 30.
 2. 세션 격자: SPY와 유동 종목 표본 200개의 60분봉이 09:30+60k에 하루 7개(조기 폐장 4개)인지, 격자 밖 봉·빠진 봉.
 3. 시가: Yahoo 09:30 봉 시가 vs Alpaca 일봉 시가(둘 다 거래량>0), 거래대금 구간별 분포·최악 30.
 4. 종가: Yahoo 마지막 정규장 봉 종가 vs Alpaca 일봉 종가, 같은 통계.
 5. 불연속: 종목별 60분봉 종가→종가 로그 수익 최대 절댓값, |값|>log 3 목록과 Alpaca 일봉 대조.
 6. 참고 자료 일치: 반도체 51종목 Yahoo 60분봉 종가 vs Alpaca SIP 5분봉으로 만든 60분봉 종가, 09:30 시가.
사용: py qa_inputs.py → ../../results/qa/qa.json (+ 같은 폴더 CSV 목록)
"""
import glob
import json
import math
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.dirname(os.path.dirname(HERE))
F = os.path.dirname(W)
YF = os.path.join(F, "cache", "yf60m_wide")
ALP = os.path.join(F, "cache", "alp1d_wide.parquet")
SIP = [os.path.join(F, "cache", "sip5m"), os.path.join(F, "cache", "sip5m_2025")]
OUT = os.path.join(W, "results", "qa")
SCR = os.path.join(os.environ.get("TEMP", "/tmp"), "semi_rs_wide_qa")

START, END = "2025-03-03", "2026-12-17"
EARLY = ["2025-07-03", "2025-11-28", "2025-12-24", "2026-11-27"]
EARLY_D = np.array(EARLY, dtype="datetime64[D]")
LOG3 = math.log(3.0)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def q(s, ps=(0.5, 0.9, 0.99, 0.999)):
    s = pd.Series(s).dropna()
    if s.empty:
        return {}
    o = {f"p{round(p * 100, 1):g}": float(s.quantile(p)) for p in ps}
    o["max"] = float(s.max())
    o["n"] = int(len(s))
    return o


def rnd(x, n=6):
    if isinstance(x, float):
        return None if not np.isfinite(x) else round(x, n)
    return x


def recs(df, n=None):
    d = df if n is None else df.head(n)
    out = []
    for r in d.to_dict("records"):
        out.append({k: (rnd(v) if isinstance(v, float) else (v.item() if hasattr(v, "item") else v)) for k, v in r.items()})
    return out


# ---------------------------------------------------------------- Alpaca 일봉 · DV20
def load_alpaca():
    a = pd.read_parquet(ALP)
    a["DV"] = a["Volume"] * a["VWAP"].where(a["VWAP"].notna() & (a["VWAP"] > 0), a["Close"])
    cal = sorted(a.loc[a.symbol == "SPY", "date"].unique())            # 세션 달력(SPY 일봉 날짜)
    a = a[a.date.isin(cal)]
    dv = a.pivot(index="date", columns="symbol", values="DV").reindex(cal)
    first = a.groupby("symbol")["date"].min()
    # 상장(첫 일봉) 뒤 거래 없는 세션은 0, 그 전은 결측 → 상장 20세션 미만이면 상장 뒤 세션만
    dates = pd.Index(cal)
    mask = np.zeros(dv.shape, dtype=bool)
    pos = dates.searchsorted(first.reindex(dv.columns).values)
    for j, p in enumerate(pos):
        mask[p:, j] = True
    dvf = dv.where(~(mask & dv.isna()), 0.0)
    dv20 = dvf.rolling(20, min_periods=1).median()
    long = dv20.stack().rename("DV20").reset_index()
    a = a.merge(long, on=["date", "symbol"], how="left")
    a["nliq"] = (a.Close >= 5) & (a.DV20 >= 10e6) & (a.Volume > 0)
    a["nall"] = (a.Close >= 1) & (a.DV20 >= 1e6) & (a.Volume > 0)
    return a, cal


# ---------------------------------------------------------------- Yahoo 60분봉 요약
def yahoo_one(sym, path):
    df = pd.read_parquet(path)
    df.columns = [str(c) for c in df.columns]
    meta = {"symbol": sym, "rows": len(df)}
    ndup = int(df.index.duplicated().sum())
    meta["dup"] = ndup
    df = df[~df.index.duplicated()].sort_index()
    naive = df.index.tz_localize(None).values
    tmin = naive.astype("datetime64[m]")
    day = naive.astype("datetime64[D]")
    mod = (tmin - day.astype("datetime64[m]")).astype(np.int64)
    subsec = (naive - tmin.astype(naive.dtype)).astype(np.int64) != 0
    early = np.isin(day, EARLY_D)
    in_reg = (mod >= 570) & (mod < 960)
    grid = in_reg & ((mod - 570) % 60 == 0) & ~subsec
    after_early = grid & early & (mod >= 780)
    ok = grid & ~after_early
    O, H, L, C, V = (df[c].values.astype(float) for c in ["Open", "High", "Low", "Close", "Volume"])
    nan_any = np.isnan(O) | np.isnan(H) | np.isnan(L) | np.isnan(C)
    meta["offgrid"] = int((~grid).sum())
    meta["after_early_close"] = int(after_early.sum())
    meta["nan_rows"] = int(nan_any.sum())
    with np.errstate(invalid="ignore"):
        meta["nonpos"] = int(((O <= 0) | (H <= 0) | (L <= 0) | (C <= 0)).sum())
        tol = 1e-6 * np.maximum(np.abs(C), 1)
        meta["bad_ohlc"] = int(((H + tol < np.maximum(O, C)) | (L - tol > np.minimum(O, C))).sum())
    meta["vol0"] = int((ok & (V == 0)).sum())
    if (~grid).any():
        meta["offgrid_example"] = str(df.index[~grid][0])
    d = pd.DataFrame({"day": pd.DatetimeIndex(day[ok]).astype("datetime64[ns]"), "mod": mod[ok], "O": O[ok], "C": C[ok],
                      "V": V[ok]})
    d["v0"] = (d.V.values == 0).astype(int)
    d["bit"] = np.left_shift(1, (d["mod"].values - 570) // 60)
    d = d[~np.isnan(d.C.values)]
    if d.empty:
        return meta, None, None, []
    g = d.groupby("day", sort=True)
    agg = pd.DataFrame({
        "nbars": g.size(),
        "mask": g["bit"].sum(),
        "nvol0": g["v0"].sum(),
        "first_mod": g["mod"].min(),
        "last_mod": g["mod"].max(),
        "last_close": g["C"].last(),
        "last_vol": g["V"].last(),
        "yvol": g["V"].sum(),
    })
    o930 = d[d["mod"] == 570].set_index("day")
    agg["open930"] = o930["O"].reindex(agg.index)
    agg["vol930"] = o930["V"].reindex(agg.index)
    agg["symbol"] = sym
    agg = agg.reset_index()
    # 60분봉 종가→종가 로그 수익(세션을 넘어 이어짐)
    c = d.C.values
    lr = np.full(len(c), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        lr[1:] = np.log(c[1:] / c[:-1])
    ts = pd.DatetimeIndex(df.index[ok][~np.isnan(C[ok])])
    jumps = []
    if np.isfinite(lr).any():
        i = max(1, int(np.nanargmax(np.abs(np.where(np.isfinite(lr), lr, 0)))))
        meta.update(max_abs_lr=float(abs(lr[i])), max_lr=float(lr[i]), max_ts=str(ts[i]), max_prev_ts=str(ts[i - 1]),
                    max_prev_close=float(c[i - 1]), max_close=float(c[i]), max_vol=float(d.V.values[i]),
                    max_next_lr=float(lr[i + 1]) if i + 1 < len(lr) else None)
        big = np.where(np.isfinite(lr) & (np.abs(lr) > LOG3))[0]
        meta["n_gt_log3"] = int(len(big))
        meta["n_gt_log1_5"] = int((np.isfinite(lr) & (np.abs(lr) > math.log(1.5))).sum())
        for k in big:
            jumps.append(dict(symbol=sym, ts=str(ts[k]), prev_ts=str(ts[k - 1]), prev_close=float(c[k - 1]),
                              close=float(c[k]), lr=float(lr[k]), vol=float(d.V.values[k]),
                              next_lr=float(lr[k + 1]) if k + 1 < len(lr) else np.nan))
    return meta, agg, d.assign(symbol=sym) if sym in KEEP_BARS else None, jumps


KEEP_BARS = set()


def load_yahoo(keep):
    KEEP_BARS.update(keep)
    files = sorted(glob.glob(os.path.join(YF, "*.parquet")))
    metas, aggs, bars, jumps = [], [], {}, []
    for n, p in enumerate(files):
        sym = os.path.basename(p)[:-8]
        m, agg, b, j = yahoo_one(sym, p)
        metas.append(m)
        if agg is not None:
            aggs.append(agg)
        if b is not None:
            bars[sym] = b
        jumps += j
        if n % 500 == 0:
            log("yahoo", n, "/", len(files))
    meta = pd.DataFrame(metas)
    yd = pd.concat(aggs, ignore_index=True)
    yd["date"] = pd.to_datetime(yd["day"]).dt.strftime("%Y-%m-%d")
    return meta, yd, bars, pd.DataFrame(jumps)


# ---------------------------------------------------------------- 5분봉 → 60분봉
def sip60(path, sessions):
    """sessions: pd.Timestamp 목록. 반환: (day,k) → 칸 마지막 5분봉 종가(직전 값으로 채움), day → 09:30 5분봉 시가."""
    df = pd.read_parquet(path)
    naive = df.index.tz_localize(None).values
    tmin = naive.astype("datetime64[m]")
    day = naive.astype("datetime64[D]")
    mod = (tmin - day.astype("datetime64[m]")).astype(np.int64)
    early = np.isin(day, EARLY_D)
    reg = (mod >= 570) & (mod < 960) & ~(early & (mod >= 780))
    d = pd.DataFrame({"day": pd.DatetimeIndex(day[reg]).astype("datetime64[ns]"), "k": (mod[reg] - 570) // 60,
                      "mod": mod[reg], "O": df["Open"].values[reg].astype(float),
                      "C": df["Close"].values[reg].astype(float)})
    last = d.groupby(["day", "k"])["C"].last()
    o930 = d[d["mod"] == 570].groupby("day")["O"].first()
    traded = pd.DatetimeIndex(d["day"].unique())
    lo, hi = traded.min(), traded.max()
    early_set = set(pd.DatetimeIndex(EARLY).astype("datetime64[ns]"))
    idx = []
    for s in sessions:
        if lo <= s <= hi:
            idx += [(s, k) for k in range(4 if s in early_set else 7)]
    mi = pd.MultiIndex.from_tuples(idx, names=["day", "k"])
    g = last.reindex(mi).ffill()
    g = g[g.index.get_level_values(0).isin(traded)]        # 정규장 체결 없는 세션은 결측
    return g.rename("A"), o930.rename("A_open930")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(SCR, exist_ok=True)
    res = {"generated_et_note": "BRIEF §2·3 입력 QA, 전략 수익 미계산", "range": [START, END]}
    sy = pd.read_csv(os.path.join(W, "inputs", "symbols.csv"))
    semi = sorted(sy.loc[sy.semi51, "symbol"])
    missing = [x.strip() for x in open(os.path.join(YF, "_missing.txt"), encoding="utf-8").read().split("\n") if x.strip()]

    log("alpaca daily")
    a, cal = load_alpaca()
    aw = a[(a.date >= START) & (a.date <= END)]

    # ---------------- 1. 범위
    act = set(sy.loc[sy.src == "nasdaq_active", "symbol"])
    have = {os.path.basename(p)[:-8] for p in glob.glob(os.path.join(YF, "*.parquet"))}
    miss_act = sorted(act - have)
    want = set(sy.loc[sy.src != "nasdaq_inactive", "symbol"])
    st = aw.groupby("symbol").agg(maxDV20=("DV20", "max"), nliq_days=("nliq", "sum"), nall_days=("nall", "sum"),
                                  days=("Volume", lambda s: int((s > 0).sum())), first=("date", "min"),
                                  last=("date", "max"), lastClose=("Close", "last"))
    mm = st.reindex(miss_act)
    mm["name"] = sy.set_index("symbol")["name"].reindex(miss_act)
    mm["ai115"] = sy.set_index("symbol")["ai115"].reindex(miss_act)
    mm["in_alpaca"] = mm["days"].notna()
    ever_nliq = mm[mm.nliq_days > 0]
    ever_nall = mm[mm.nall_days > 0]
    tot_nliq_sd = int(aw[aw.symbol.isin(act)]["nliq"].sum())
    miss_nliq_sd = int(aw[aw.symbol.isin(miss_act)]["nliq"].sum())
    top = mm.sort_values("maxDV20", ascending=False).head(30).reset_index().rename(columns={"index": "symbol"})
    res["c1_coverage"] = {
        "nasdaq_active": len(act), "yahoo_files": len(have), "missing_txt": len(missing),
        "requested_nonactive_missing": sorted((want - act) - have),
        "nasdaq_active_missed": len(miss_act),
        "missed_with_any_alpaca_daily_in_range": int(mm.in_alpaca.sum()),
        "missed_ever_NLIQ": len(ever_nliq), "missed_ever_NALL": len(ever_nall),
        "missed_ai115_or_semi51": sorted(set(miss_act) & set(sy.loc[sy.ai115 | sy.semi51, "symbol"])),
        "NLIQ_symbol_days_nasdaq_active": tot_nliq_sd, "NLIQ_symbol_days_lost_to_missed": miss_nliq_sd,
        "NLIQ_symbol_days_lost_share": rnd(miss_nliq_sd / max(tot_nliq_sd, 1)),
        "missed_ever_NLIQ_list": sorted(ever_nliq.index),
        "top30_missed_by_maxDV20": recs(top[["symbol", "name", "maxDV20", "nliq_days", "nall_days", "days", "first",
                                             "last", "lastClose"]]),
    }
    mm.to_csv(os.path.join(OUT, "c1_missed_nasdaq_active.csv"))
    log("c1 done", len(miss_act), "missed;", len(ever_nliq), "ever NLIQ")

    # ---------------- Yahoo 요약
    log("yahoo load")
    meta, yd, bars, jumps = load_yahoo(set(semi) | {"SPY", "QQQ", "SOXX"})
    meta.to_csv(os.path.join(SCR, "yahoo_meta.csv"), index=False)
    yd.to_parquet(os.path.join(SCR, "yahoo_day.parquet"))
    log("yahoo loaded", len(meta), len(yd))

    # ---------------- 1b. 파일은 있으나 Yahoo 이력이 Alpaca보다 늦게 시작(티커 변경으로 잘림) · 비활성 종목
    yfirst = yd.groupby("symbol")["date"].min()
    al_act = aw[aw.symbol.isin(act & have) & (aw.Volume > 0)].copy()
    al_act["yfirst"] = al_act.symbol.map(yfirst)
    pre = al_act[al_act.date < al_act.yfirst]
    tr = pre.groupby("symbol").agg(alp_days_before_yahoo=("date", "size"), nliq_days_lost=("nliq", "sum"),
                                   nall_days_lost=("nall", "sum"), maxDV20=("DV20", "max"),
                                   alp_first=("date", "min"))
    tr["yahoo_first"] = yfirst.reindex(tr.index)
    tr["name"] = sy.set_index("symbol")["name"].reindex(tr.index)
    tr = tr.sort_values(["nliq_days_lost", "maxDV20"], ascending=False)
    tr.to_csv(os.path.join(OUT, "c1_truncated_yahoo_history.csv"))
    ina = set(sy.loc[sy.src == "nasdaq_inactive", "symbol"])
    dl = {os.path.basename(p)[:-8] for p in glob.glob(os.path.join(F, "cache", "alp30m_delisted", "*.parquet"))}
    ij = json.load(open(os.path.join(W, "inputs", "alpaca_inactive_nasdaq.json"), encoding="utf-8"))
    iname = {x["symbol"]: x.get("name", "") for x in ij}
    ist = st.reindex(sorted(ina)).dropna(subset=["days"])
    ist["name"] = [iname.get(s, "") for s in ist.index]
    ist["etf_like"] = ist["name"].str.contains(r"\bETF\b|\bFunds?\b|\bETN\b|iShares|ProShares|Direxion|Invesco|Global X|\bIndex\b",
                                          case=False, regex=True)
    ist["in_delisted_cache"] = ist.index.isin(dl)
    inl = ist[(ist.nall_days >= 5)]
    res["c1_coverage"]["truncated_yahoo_history"] = {
        "symbols_alpaca_has_days_before_yahoo_start": int((tr.alp_days_before_yahoo > 0).sum()),
        "symbols_with_NLIQ_days_lost": int((tr.nliq_days_lost > 0).sum()),
        "NLIQ_symbol_days_lost": int(tr.nliq_days_lost.sum()),
        "NLIQ_symbol_days_lost_share": rnd(float(tr.nliq_days_lost.sum()) / max(tot_nliq_sd, 1)),
        "NALL_symbol_days_lost": int(tr.nall_days_lost.sum()),
        "ai115_or_semi51_truncated": recs(tr[tr.index.isin(set(sy.loc[sy.ai115 | sy.semi51, "symbol"]))]
                                          .reset_index()[["symbol", "alp_first", "yahoo_first", "nliq_days_lost"]]),
        "top20": recs(tr.reset_index()[["symbol", "name", "alp_first", "yahoo_first", "nliq_days_lost", "maxDV20"]], 20),
    }
    res["c1_coverage"]["inactive_nasdaq"] = {
        "inactive_with_alpaca_days_in_range": len(ist), "inactive_NALL_ge5_sessions": len(inl),
        "inactive_NALL_ge5_non_etf": int((~inl.etf_like).sum()),
        "inactive_NALL_ge5_non_etf_not_in_delisted_cache": sorted(inl[~inl.etf_like & ~inl.in_delisted_cache].index),
        "inactive_NLIQ_ever_non_etf": sorted(ist[(ist.nliq_days > 0) & ~ist.etf_like].index),
        "delisted_cache": sorted(dl),
    }
    log("c1b done")

    # ---------------- 2. 세션 격자
    spy = yd[yd.symbol == "SPY"].set_index("date")
    spy_in = spy[(spy.index >= START) & (spy.index <= END)]
    alp_spy = [d for d in cal if START <= d <= END]
    exp = pd.Series(np.where(spy_in.index.isin(EARLY), 4, 7), index=spy_in.index)
    sess = list(spy_in.index)
    c2 = {
        "spy_sessions": len(sess), "alpaca_spy_sessions": len(alp_spy),
        "spy_not_in_alpaca": sorted(set(sess) - set(alp_spy)), "alpaca_not_in_spy": sorted(set(alp_spy) - set(sess)),
        "spy_days_wrong_count": recs(spy_in[spy_in.nbars != exp][["nbars"]].reset_index()),
        "spy_early_close_nbars": {d: int(spy_in.nbars.get(d, -1)) for d in EARLY},
        "spy_offgrid_bars": int(meta.set_index("symbol").loc["SPY", "offgrid"]),
        "spy_vol0_bars": int(meta.set_index("symbol").loc["SPY", "vol0"]),
    }
    # 유동 종목: 기간 중 거래한 날의 Alpaca 일 거래대금 중앙값 ≥ $20M, 거래일 ≥ 90%(세션 대비), Yahoo 파일 있음
    med = aw[aw.Volume > 0].groupby("symbol").agg(medDV=("DV", "median"), days=("date", "nunique"))
    liq = med[(med.medDV >= 20e6) & (med.days >= 0.9 * len(sess))].index.intersection(sorted(have))
    liq = [x for x in liq if x not in ("SPY",)]
    rng = np.random.default_rng(20261219)
    sample = sorted(rng.choice(liq, size=min(200, len(liq)), replace=False).tolist())
    expd = exp.to_dict()

    def grid_stats(syms):
        y = yd[yd.symbol.isin(syms) & yd.date.isin(sess)].copy()
        y["exp"] = y.date.map(expd)
        al = aw[aw.symbol.isin(syms) & (aw.Volume > 0) & aw.date.isin(sess)][["symbol", "date", "Volume", "DV"]]
        j = al.merge(y, on=["symbol", "date"], how="left")
        partial = j[j.nbars.notna() & (j.nbars < j.exp)]
        miss_day = j[j.nbars.isna()]
        extra_days = yd[yd.symbol.isin(syms) & ~yd.date.isin(sess) & (yd.date <= END) & (yd.date >= START)]
        m = meta.set_index("symbol").reindex(syms)
        return {
            "symbols": len(syms), "alpaca_traded_symbol_days": len(j),
            "offgrid_bars": int(m.offgrid.sum()), "symbols_with_offgrid": int((m.offgrid > 0).sum()),
            "bars_after_early_close": int(m.after_early_close.sum()), "dup_ts": int(m.dup.sum()),
            "nan_rows": int(m.nan_rows.sum()), "nonpos": int(m.nonpos.sum()), "bad_ohlc_bars": int(m.bad_ohlc.sum()),
            "yahoo_days_not_in_spy_sessions": len(extra_days),
            "days_missing_entirely": len(miss_day), "days_partial": len(partial),
            "days_partial_missing_0930": int((partial.first_mod > 570).sum()),
            "missing_bar_slots": int((partial.exp - partial.nbars).sum()),
            "vol0_bars_ongrid": int(m.vol0.sum()),
            "days_missing_entirely_examples": recs(miss_day[["symbol", "date", "Volume", "DV"]].sort_values("DV", ascending=False), 15),
            "days_partial_examples": recs(partial[["symbol", "date", "nbars", "exp", "first_mod", "last_mod", "DV"]].sort_values("DV", ascending=False), 15),
        }

    c2["liquid_pool"] = len(liq)
    c2["sample200"] = grid_stats(sample)
    c2["sample200_symbols"] = sample
    allsym = sorted(have)
    c2["all_symbols"] = {k: v for k, v in grid_stats(allsym).items() if not k.endswith("examples")}
    nl = aw[aw.nliq][["symbol", "date"]]
    nly = nl.merge(yd[["symbol", "date", "nbars", "first_mod"]], on=["symbol", "date"], how="left")
    nly = nly[nly.symbol.isin(have) & nly.date.isin(sess)]
    nly["exp"] = nly.date.map(expd)
    c2["NLIQ_eligible_days_with_yahoo_file"] = {
        "symbol_days": len(nly), "missing_entirely": int(nly.nbars.isna().sum()),
        "partial": int((nly.nbars < nly.exp).sum()), "missing_0930": int((nly.first_mod > 570).sum() + nly.nbars.isna().sum()),
    }
    # 빠진 칸(date,k)을 NLIQ 자격 종목-날짜 전체에서 센다 → 시장 전체 결측(Yahoo 쪽 장애)과 종목 개별 결측을 나눈다
    nlm = nl.merge(yd[["symbol", "date", "mask"]], on=["symbol", "date"], how="inner")
    nlm = nlm[nlm.date.isin(sess)]
    nlm["exp"] = nlm.date.map(expd)
    slot_rows = []
    for k in range(7):
        miss_k = nlm[(nlm.exp > k) & ((nlm["mask"].astype(int) & (1 << k)) == 0)]
        tot_k = nlm[nlm.exp > k].groupby("date").size()
        cnt = miss_k.groupby("date").size()
        for dte, c in cnt.items():
            slot_rows.append(dict(date=dte, k=k, missing=int(c), of=int(tot_k.get(dte, 0))))
    sl = pd.DataFrame(slot_rows)
    sl["share"] = sl.missing / sl["of"]
    sysm = sl[sl.share > 0.5].sort_values(["date", "k"])
    sysset = set(zip(sysm.date, sysm.k))
    nonsys = sl[~sl.set_index(["date", "k"]).index.isin(list(sysset))]
    c2["market_wide_missing_slots(>50%_of_NLIQ_names)"] = recs(sysm)
    c2["other_missing_slots_NLIQ"] = {"slot_count": int(nonsys.missing.sum()),
                                      "share_of_NLIQ_slots": rnd(float(nonsys.missing.sum()) / float(nlm.exp.sum())),
                                      "worst_dates": recs(nonsys.groupby("date").missing.sum().sort_values(ascending=False)
                                                          .head(10).reset_index())}
    sl.to_csv(os.path.join(OUT, "c2_missing_slots_NLIQ.csv"), index=False)
    offg = meta[meta.offgrid > 0].reindex(columns=["symbol", "offgrid", "offgrid_example"]).sort_values("offgrid", ascending=False)
    c2["offgrid_symbols_top"] = recs(offg, 20)
    res["c2_session_grid"] = c2
    log("c2 done")

    # ---------------- 3·4. 시가·종가 대조
    j = aw.merge(yd, on=["symbol", "date"], how="inner")
    j = j[j.Volume > 0]
    bins = [-1, 1e6, 10e6, 100e6, np.inf]
    labs = ["<1M", "1-10M", "10-100M", ">100M"]
    j["bucket"] = pd.cut(j.DV, bins=bins, labels=labs)

    def cmp(df, ycol, acol, name):
        x = df[df[ycol].notna() & (df[acol] > 0)].copy()
        x["rel"] = (x[ycol] - x[acol]).abs() / x[acol]
        o = {"all": {**q(x.rel), "gt2pct": int((x.rel > 0.02).sum()), "gt10pct": int((x.rel > 0.10).sum()),
                     "exact_share": rnd(float((x.rel < 1e-9).mean()))}}
        for b in labs:
            s = x[x.bucket == b]
            o[b] = {**q(s.rel), "gt2pct": int((s.rel > 0.02).sum()), "gt10pct": int((s.rel > 0.10).sum())}
        s = x[x.nliq]
        o["NLIQ_eligible"] = {**q(s.rel), "gt2pct": int((s.rel > 0.02).sum()), "gt10pct": int((s.rel > 0.10).sum())}
        s = x[x.nall]
        o["NALL_eligible"] = {**q(s.rel), "gt2pct": int((s.rel > 0.02).sum()), "gt10pct": int((s.rel > 0.10).sum())}
        w = x.sort_values("rel", ascending=False)
        o["worst30"] = recs(w[["symbol", "date", ycol, acol, "rel", "DV", "DV20", "nliq"]], 30)
        o["worst30_NLIQ"] = recs(w[w.nliq][["symbol", "date", ycol, acol, "rel", "DV", "DV20"]], 30)
        ps = x.groupby("symbol").agg(n=("rel", "size"), share_gt2=("rel", lambda r: float((r > 0.02).mean())),
                                     med=("rel", "median"))
        o["symbols_systematic_gt2pct"] = recs(ps[(ps.share_gt2 > 0.2) & (ps.n >= 20)].sort_values("share_gt2", ascending=False)
                                              .reset_index(), 30)
        x[["symbol", "date", ycol, acol, "rel", "DV", "DV20", "nliq", "bucket"]].to_parquet(os.path.join(SCR, f"{name}.parquet"))
        return o, x

    o3, x3 = cmp(j[j.vol930 > 0], "open930", "Open", "c3_open")
    o3["alpaca_traded_days_without_yahoo_0930_bar"] = int(j[(j.Volume > 0)].open930.isna().sum())
    res["c3_open"] = o3
    jc = j[j.date <= END].copy()      # 12-18은 장중 일부라 종가 대조에서 뺀다
    jc["exp"] = jc.date.map(expd)
    jc["last_slot"] = np.where(jc.date.isin(EARLY), 570 + 180, 570 + 360)
    o4, x4 = cmp(jc, "last_close", "Close", "c4_close")
    jj = jc[jc.last_mod == jc.last_slot]
    x = jj[jj.last_close.notna()]
    rel = (x.last_close - x.Close).abs() / x.Close
    o4["only_days_last_bar_at_final_slot"] = {**q(rel), "gt2pct": int((rel > 0.02).sum())}
    res["c4_close"] = o4

    # ---------------- 3b·4b. 수준 차이(기업 행위 조정 방식 차이)를 걷어 낸 일치 · 거래 수익 일치 · 수준 계단
    sidx = {d_: i for i, d_ in enumerate(sess)}
    jb = j[j.date.isin(list(sidx))].copy()
    jb["si"] = jb.date.map(sidx)
    jb = jb.sort_values(["symbol", "si"])
    # (가) 같은 날 Yahoo/Alpaca 비율을 시가·종가에서 비교 → 종목 전체 배율 차이는 지워진다
    with np.errstate(divide="ignore", invalid="ignore"):
        lvl_c = np.log(jb.last_close / jb.Close)
        lvl_o = np.log(jb.open930 / jb.Open)
    jb["lvl_c"], jb["lvl_o"] = lvl_c, lvl_o
    okn = jb.open930.notna() & (jb.vol930 > 0) & (jb.Open > 0) & (jb.Close > 0) & jb.last_close.notna() & (jb.date <= END)
    xn = jb[okn].copy()
    xn["rel_n"] = (xn.lvl_o - xn.lvl_c).abs()
    sym_lvl = jb[jb.date <= END].groupby("symbol").lvl_c.median()
    off_syms = sym_lvl[sym_lvl.abs() > 0.02]
    nlsyms = set(aw.loc[aw.nliq, "symbol"])
    res["c3_open"]["level_normalized(|log(Yo/Ao)-log(Yc/Ac)|)"] = {
        "all": {**q(xn.rel_n), "gt2pct": int((xn.rel_n > 0.02).sum()), "gt10pct": int((xn.rel_n > 0.10).sum())},
        "NLIQ_eligible": {**q(xn[xn.nliq].rel_n), "gt2pct": int((xn[xn.nliq].rel_n > 0.02).sum()),
                          "gt10pct": int((xn[xn.nliq].rel_n > 0.10).sum())},
        "NALL_eligible": {**q(xn[xn.nall].rel_n), "gt2pct": int((xn[xn.nall].rel_n > 0.02).sum()),
                          "gt10pct": int((xn[xn.nall].rel_n > 0.10).sum())},
        "worst15_NLIQ": recs(xn[xn.nliq].sort_values("rel_n", ascending=False)
                             [["symbol", "date", "open930", "Open", "last_close", "Close", "rel_n", "DV"]], 15),
    }
    res["c4_close"]["symbols_with_median_level_offset_gt2pct"] = {
        "count": len(off_syms), "ever_NLIQ": int(off_syms.index.isin(nlsyms).sum()),
        "ever_NLIQ_list": recs(off_syms[off_syms.index.isin(nlsyms)].rename("median_log_Y_over_A")
                               .sort_values(key=np.abs, ascending=False).reset_index(), 40),
    }
    # (가2) 갭 날 Yahoo 09:30 시가가 직전 종가로 찍힌 경우(시가 '멈춤'): Yo≈전일 Yahoo 종가인데 실제 시가(Alpaca)는 다름
    g0 = jb.groupby("symbol")
    st_ = jb[["symbol", "date", "si", "open930", "vol930", "Open", "nliq", "nall"]].copy()
    st_["p_close"], st_["p_si"] = g0.last_close.shift(1), g0.si.shift(1)
    st_ = st_[(st_.p_si == st_.si - 1) & st_.open930.notna() & (st_.vol930 > 0) & (st_.Open > 0)]
    st_["stale"] = ((st_.open930 / st_.p_close - 1).abs() < 1e-4) & ((st_.Open / st_.p_close - 1).abs() > 0.005)
    st_["gap_a"] = (st_.Open / st_.p_close - 1).abs()
    sn = st_[st_.nliq]
    byd = sn.groupby("date").agg(n=("stale", "size"), stale=("stale", "sum"))
    byd["share"] = byd.stale / byd.n
    res["c3_open"]["stale_open_eq_prev_close"] = {
        "note": "Yahoo 09:30 시가 = 전일 Yahoo 마지막 종가(±0.01%)인데 Alpaca 시가는 그와 0.5% 넘게 다름",
        "all_days": int(st_.stale.sum()), "NLIQ_days": int(sn.stale.sum()), "NLIQ_share": rnd(float(sn.stale.mean())),
        "NLIQ_stale_and_gap_gt2pct": int((sn.stale & (sn.gap_a > 0.02)).sum()),
        "NALL_days": int(st_[st_.nall].stale.sum()),
        "NLIQ_top_dates": recs(byd.sort_values("stale", ascending=False).head(12).reset_index()),
        "NLIQ_median_per_day": rnd(float(byd.stale.median())),
    }
    # (나) 거래 수익: 진입 t 09:30 시가 → 청산 t+1 09:30 시가, 결정일 t−1 자격(Alpaca)
    g_ = jb.groupby("symbol")
    tb = jb[["symbol", "date", "si", "open930", "vol930", "Open", "nliq", "nall", "DV", "Close", "last_close"]].copy()
    tb["n_open930"], tb["n_vol930"], tb["n_Open"], tb["n_si"] = (g_.open930.shift(-1), g_.vol930.shift(-1),
                                                                  g_.Open.shift(-1), g_.si.shift(-1))
    tb["p_nliq"], tb["p_nall"], tb["p_si"] = g_.nliq.shift(1), g_.nall.shift(1), g_.si.shift(1)
    tb = tb[(tb.n_si == tb.si + 1) & (tb.p_si == tb.si - 1) & (tb.vol930 > 0) & (tb.n_vol930 > 0) & (tb.Open > 0)
            & (tb.n_Open > 0) & tb.open930.notna() & tb.n_open930.notna()].copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        tb["y_ret"] = np.log(tb.n_open930 / tb.open930)
        tb["a_ret"] = np.log(tb.n_Open / tb.Open)
    tb["dret"] = (tb.y_ret - tb.a_ret).abs()
    tb["p_nliq"] = tb.p_nliq.astype(bool)
    tb["p_nall"] = tb.p_nall.astype(bool)

    def trs(z):
        return {**q(z.dret, (0.5, 0.9, 0.99, 0.999)), "gt2pct": int((z.dret > 0.02).sum()),
                "gt10pct": int((z.dret > 0.10).sum()), "gt50pct": int((z.dret > math.log(1.5)).sum())}

    tw = tb.sort_values("dret", ascending=False)
    res["c3b_trade_return_open_to_next_open"] = {
        "note": "|log(Yahoo 시가 t+1/시가 t) − log(Alpaca 시가 t+1/시가 t)|, 결정일 t−1 자격",
        "all": trs(tb), "NALL_decision_day": trs(tb[tb.p_nall]), "NLIQ_decision_day": trs(tb[tb.p_nliq]),
        "worst20_NALL": recs(tw[tw.p_nall][["symbol", "date", "open930", "n_open930", "Open", "n_Open", "y_ret", "a_ret",
                                            "dret"]], 20),
        "worst20_NLIQ": recs(tw[tw.p_nliq][["symbol", "date", "open930", "n_open930", "Open", "n_Open", "y_ret", "a_ret",
                                            "dret"]], 20),
    }
    tw[tw.p_nall & (tw.dret > 0.05)].to_csv(os.path.join(OUT, "c3b_trade_return_mismatch_NALL_gt5pct.csv"), index=False)
    # (다) 일별 종가 수익 차이와 수준 계단(한쪽 자료만 크게 움직이고 그 뒤 배율이 바뀐 날)
    cb = jb[jb.last_close.notna() & (jb.Close > 0) & (jb.date <= END)][["symbol", "date", "si", "last_close", "Close",
                                                                        "nliq", "nall", "lvl_c"]].copy()
    gc = cb.groupby("symbol")
    cb["p_si"] = gc.si.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cb["y_r"] = np.log(cb.last_close / gc.last_close.shift(1))
        cb["a_r"] = np.log(cb.Close / gc.Close.shift(1))
    cb["dd"] = cb.y_r - cb.a_r
    cb["lvl_before"] = gc.lvl_c.transform(lambda s: s.shift(1).rolling(5, min_periods=1).median())
    cb["lvl_after"] = gc.lvl_c.transform(lambda s: s[::-1].rolling(5, min_periods=1).median()[::-1])
    cb["nall_5before"] = gc.nall.transform(lambda s: s.astype(float).shift(1).rolling(5, min_periods=1).max()).fillna(0) > 0
    cb["nliq_5before"] = gc.nliq.transform(lambda s: s.astype(float).shift(1).rolling(5, min_periods=1).max()).fillna(0) > 0
    cc = cb[cb.p_si.notna()]
    stp = cc[(cc.dd.abs() > 0.10) & ((cc.lvl_after - cc.lvl_before).abs() > 0.05)].copy()
    stp["side"] = np.where(stp.y_r.abs() > stp.a_r.abs(), "yahoo_moves(Yahoo 미조정 의심)",
                           "alpaca_moves(Yahoo가 조정, 수익엔 무해)")
    spk = cc[(cc.dd.abs() > 0.10) & ((cc.lvl_after - cc.lvl_before).abs() <= 0.05)]
    res["c4b_daily_return_consistency"] = {
        "all_close_to_close": {**q(cc.dd.abs()), "gt2pct": int((cc.dd.abs() > 0.02).sum()),
                               "gt10pct": int((cc.dd.abs() > 0.10).sum())},
        "NLIQ_days": {**q(cc[cc.nliq].dd.abs()), "gt2pct": int((cc[cc.nliq].dd.abs() > 0.02).sum()),
                      "gt10pct": int((cc[cc.nliq].dd.abs() > 0.10).sum())},
        "level_steps(|dd|>10% & 배율 5%+ 변화)": {
            "events": len(stp), "symbols": int(stp.symbol.nunique()),
            "by_side": stp.side.value_counts().to_dict(),
            "yahoo_side_with_NALL_in_prior5": int((stp.side.str.startswith("yahoo") & stp.nall_5before).sum()),
            "yahoo_side_with_NLIQ_in_prior5": int((stp.side.str.startswith("yahoo") & stp.nliq_5before).sum()),
            "yahoo_side_NALL_list": recs(stp[stp.side.str.startswith("yahoo") & stp.nall_5before]
                                         .sort_values("dd", key=np.abs, ascending=False)
                                         [["symbol", "date", "y_r", "a_r", "lvl_before", "lvl_after", "nliq_5before"]], 40),
        },
        "one_day_spikes(|dd|>10%, 배율 불변)": {"events": len(spk), "NLIQ_days": int(spk.nliq.sum()),
                                              "NALL_days": int(spk.nall.sum())},
    }
    stp.to_csv(os.path.join(OUT, "c4b_level_steps.csv"), index=False)
    log("c3/c4 done")

    # ---------------- 5. 불연속
    am = a.set_index(["symbol", "date"]).sort_index()
    adates = {s: g.date.values for s, g in a.groupby("symbol")}
    mx = meta[meta.max_abs_lr > LOG3].copy()

    def alp_row(sym, d):
        try:
            r = am.loc[(sym, d)]
            return float(r.Open), float(r.High), float(r.Low), float(r.Close), float(r.Volume)
        except KeyError:
            return None

    def prev_date(sym, d):
        ds = adates.get(sym)
        if ds is None:
            return None
        i = np.searchsorted(ds, d)
        return ds[i - 1] if i > 0 else None

    def inrange(p, r, tol=0.03):
        return r is not None and r[2] * (1 - tol) <= p <= r[1] * (1 + tol)

    rows = []
    for r in mx.itertuples():
        d1 = r.max_ts[:10]
        d0 = r.max_prev_ts[:10]
        a0, a1 = alp_row(r.symbol, d0), alp_row(r.symbol, d1)
        pd1 = prev_date(r.symbol, d1)
        ap = alp_row(r.symbol, pd1) if pd1 is not None else None
        alr = math.log(a1[3] / ap[3]) if (a1 and ap and ap[3] > 0) else np.nan
        alr_open = math.log(a1[0] / ap[3]) if (a1 and ap and ap[3] > 0) else np.nan
        ok0, ok1 = inrange(r.max_prev_close, a0), inrange(r.max_close, a1)
        if a0 is None or a1 is None:
            cls = "no_alpaca_day"
        elif ok0 and ok1:
            cls = "alpaca_agrees(genuine)"
        elif ok0 and not ok1:
            cls = "yahoo_after_level_off" + ("(spike_reverts)" if (r.max_next_lr is not None and np.isfinite(r.max_next_lr)
                                                                    and abs(r.max_next_lr + r.max_lr) < 0.3 * abs(r.max_lr)) else "")
        elif ok1 and not ok0:
            cls = "yahoo_before_level_off"
        else:
            cls = "both_sides_off"
        rows.append(dict(symbol=r.symbol, prev_ts=r.max_prev_ts, ts=r.max_ts, y_prev=r.max_prev_close, y_close=r.max_close,
                         y_lr=r.max_lr, y_next_lr=r.max_next_lr, y_vol=r.max_vol, n_gt_log3=r.n_gt_log3,
                         alp_prev_close=ap[3] if ap else np.nan, alp_open=a1[0] if a1 else np.nan,
                         alp_high=a1[1] if a1 else np.nan, alp_low=a1[2] if a1 else np.nan,
                         alp_close=a1[3] if a1 else np.nan, alp_lr_close=alr, alp_lr_gap=alr_open,
                         prev_in_alp_range=ok0, close_in_alp_range=ok1, cls=cls))
    c5 = pd.DataFrame(rows)
    if not c5.empty:
        nl_syms = set(aw.loc[aw.nliq, "symbol"])
        na_syms = set(aw.loc[aw.nall, "symbol"])
        c5["ever_NLIQ"] = c5.symbol.isin(nl_syms)
        c5["ever_NALL"] = c5.symbol.isin(na_syms)
        c5["in_window"] = c5.ts.str[:10].between(START, "2026-12-18")
        # 그 날 NLIQ·NALL 자격이었는지(t일 자격, 점프 날)
        el = aw.set_index(["symbol", "date"])[["nliq", "nall"]]
        c5["NLIQ_that_day"] = [bool(el.nliq.get((s, t[:10]), False)) for s, t in zip(c5.symbol, c5.ts)]
        c5["NALL_that_day"] = [bool(el.nall.get((s, t[:10]), False)) for s, t in zip(c5.symbol, c5.ts)]
        c5 = c5.sort_values("y_lr", key=np.abs, ascending=False)
        c5.to_csv(os.path.join(OUT, "c5_max_jump_gt_log3.csv"), index=False)
    jumps.to_csv(os.path.join(OUT, "c5_all_bars_gt_log3.csv"), index=False)
    res["c5_discontinuity"] = {
        "symbols_checked": int(meta.max_abs_lr.notna().sum()),
        "symbols_max_gt_log3": len(c5), "bars_gt_log3_total": len(jumps),
        "symbols_with_any_bar_gt_log1_5": int((meta.n_gt_log1_5 > 0).sum()),
        "by_class": c5.cls.value_counts().to_dict() if not c5.empty else {},
        "by_class_ever_NALL": c5[c5.ever_NALL].cls.value_counts().to_dict() if not c5.empty else {},
        "jump_day_NALL_eligible": int(c5.NALL_that_day.sum()) if not c5.empty else 0,
        "jump_day_NLIQ_eligible": int(c5.NLIQ_that_day.sum()) if not c5.empty else 0,
        "max_abs_lr_quantiles_all_symbols": q(meta.max_abs_lr, (0.5, 0.9, 0.99)),
        "list": recs(c5, 80) if not c5.empty else [],
    }
    log("c5 done", len(c5))

    # ---------------- 6. 반도체 51 참고 자료 일치
    sess_d = list(pd.DatetimeIndex(sorted(set(yd.loc[yd.symbol == "SPY", "date"]))).astype("datetime64[ns]"))
    out6, per, special = {}, [], []
    for root, tag in zip(SIP, ["2026_05_12", "2025_03_12"]):
        allr, allo = [], []
        for sym in semi + ["SPY", "QQQ"]:
            p = os.path.join(root, f"{sym}.parquet")
            if not os.path.exists(p) or sym not in bars:
                continue
            g, o930 = sip60(p, sess_d)
            yb = bars[sym].copy()
            yb["k"] = (yb["mod"] - 570) // 60
            ys = yb.set_index(["day", "k"])
            m = pd.concat([ys[["C", "V"]], g], axis=1, join="inner").dropna(subset=["C", "A"])
            m = m[(m.index.get_level_values(0) <= pd.Timestamp(END))]
            m["rel"] = (m.C / m.A - 1).abs()
            m["symbol"] = sym
            yo = yb[yb["mod"] == 570].set_index("day")[["O", "V"]]
            mo = yo.join(o930, how="inner")
            mo = mo[(mo.V > 0) & (mo.index <= pd.Timestamp(END))]
            mo["rel"] = (mo.O / mo.A_open930 - 1).abs()
            mo["symbol"] = sym
            for dd_ in EARLY + ["2026-11-05"]:
                t_ = pd.Timestamp(dd_)
                if (t_, 2) in ys.index and (t_, 2) in g.index:
                    special.append(dict(symbol=sym, day=dd_, y_k2=float(ys.loc[(t_, 2), "C"]), a_k2=float(g.loc[(t_, 2)]),
                                        a_k3=float(g.loc[(t_, 3)]) if (t_, 3) in g.index else np.nan,
                                        y_has_k3=bool((t_, 3) in ys.index)))
            allr.append(m.reset_index())
            allo.append(mo.reset_index())
            per.append(dict(period=tag, symbol=sym, n=len(m), med=float(m.rel.median()) if len(m) else np.nan,
                            p99=float(m.rel.quantile(0.99)) if len(m) else np.nan, max=float(m.rel.max()) if len(m) else np.nan,
                            open_med=float(mo.rel.median()) if len(mo) else np.nan,
                            open_gt2=int((mo.rel > 0.02).sum())))
        R = pd.concat(allr, ignore_index=True)
        O_ = pd.concat(allo, ignore_index=True)
        Rs = R[~R.symbol.isin(["SPY", "QQQ"])]
        Os = O_[~O_.symbol.isin(["SPY", "QQQ"])]
        out6[tag] = {
            "semis": int(Rs.symbol.nunique()),
            "close60": {**q(Rs.rel, (0.5, 0.9, 0.99, 0.999)), "gt1pct": int((Rs.rel > 0.01).sum()),
                        "gt2pct": int((Rs.rel > 0.02).sum())},
            "close60_by_k_median_p99": {int(k): [rnd(float(s.median()), 7), rnd(float(s.quantile(0.99)), 7)]
                                        for k, s in Rs.groupby("k").rel},
            "close60_yahoo_vol0_bars": int((Rs.V == 0).sum()),
            "open930": {**q(Os.rel, (0.5, 0.9, 0.99, 0.999)), "gt0_5pct": int((Os.rel > 0.005).sum()),
                        "gt2pct": int((Os.rel > 0.02).sum())},
            "worst_close60": recs(Rs.sort_values("rel", ascending=False)[["symbol", "day", "k", "C", "A", "rel"]]
                                  .assign(day=lambda z: z.day.astype(str)), 10),
            "worst_open930": recs(Os.sort_values("rel", ascending=False)[["symbol", "day", "O", "A_open930", "rel"]]
                                  .assign(day=lambda z: z.day.astype(str)), 10),
            "SPY_QQQ_close60_median": {s: rnd(float(g.rel.median()), 7) for s, g in R[R.symbol.isin(["SPY", "QQQ"])].groupby("symbol")},
        }
        log("c6", tag, len(Rs))
    spd = pd.DataFrame(special).drop_duplicates(["symbol", "day"])
    spd["rel_vs_k2"] = (spd.y_k2 / spd.a_k2 - 1).abs()
    spd["rel_vs_k3"] = (spd.y_k2 / spd.a_k3 - 1).abs()
    out6["early_close_and_2026_11_05_last_yahoo_bar"] = {
        d_: {"n": int(len(z)), "yahoo_has_k3": int(z.y_has_k3.sum()),
             "median_rel_vs_alpaca_k2(11:30~12:30)": rnd(float(z.rel_vs_k2.median()), 7),
             "median_rel_vs_alpaca_k3(12:30~13:00 마감)": rnd(float(z.rel_vs_k3.median()), 7)}
        for d_, z in spd.groupby("day")}
    perdf = pd.DataFrame(per)
    perdf.to_csv(os.path.join(OUT, "c6_per_symbol.csv"), index=False)
    out6["semis_missing_in_sip_or_yahoo"] = sorted(set(semi) - set(perdf.symbol))
    out6["worst_symbols_by_p99"] = recs(perdf.sort_values("p99", ascending=False), 10)
    res["c6_reference"] = out6

    json.dump(res, open(os.path.join(OUT, "qa.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    log("done →", os.path.join(OUT, "qa.json"))


if __name__ == "__main__":
    main()
