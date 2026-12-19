"""12/18(금) 종가 결정 S2|60m|W2 순위 — 데스크 코드(desk/semi_accel.py)와 독립된 길로 새 자료를 받아 계산한다.

정의는 연구 엔진(../engine.py)의 from_yahoo·filter_inputs·member_fns·score를 따르되 코드는 이 파일에 새로 쓴다.
  - 종목: inputs/symbols.csv src == nasdaq_active (12/18 결정에 비활성 종목은 해당 없음)
  - DV20·가격 문턱: Alpaca SIP 일봉(adjustment=raw, VWAP) 2026-11-18..12-18을 새로 받음
  - 60분봉: yfinance 60m(prepost=False, auto_adjust=False) 2026-12-10..12-18을 새로 받음
  - N100: 결정일 t 포함 최근 5세션 모두 정규장 체결, t 종가(분할 미반영) >= $5, DV20 내림차순(동점 티커) 100
  - S2 = slope(t-1,t) - slope(t-3,t-2), x = log(1+r) - log(1+B), B = 유니버스 봉별 r 평균, 엄격 결측
  - 반도체 51(semi51) 순위도 같은 코드로 내서 데스크 12/18 잠금(picks/2026-12-18.json)과 비교(읽기만)
실행: py today_1218_indep.py → ../../results/recent/today_1218_indep.json
"""
import json
import os
import sys
import time
from datetime import date

import numpy as np
import pandas as pd
import requests
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
WIDE = os.path.abspath(os.path.join(HERE, "..", ".."))
ROOT = os.path.abspath(os.path.join(WIDE, "../../../../.."))
sys.path.insert(0, os.path.join(ROOT, "data/derived/analysis/alpaca_sip"))
import fetch_alpaca as fa  # noqa: E402  (keys·Pace·URL만 쓴다)

OUT = os.path.join(WIDE, "results", "recent", "today_1218_indep.json")
TMP = os.path.join(os.environ.get("TEMP", "."), "today_1218_indep")
DEC = date(2026, 12, 18)
OPEN_MIN, BPD = 570, 7
HALF = {date(2026, 11, 27)}
N_FETCH = 150            # DV20 상위 150(가격 문턱 통과)을 60분봉으로 받는다(100 + 경계·결측 여유)
DESK_PICKS = os.path.join(ROOT, "data/derived/desk/semi_accel/picks/2026-12-18.json")


# ───────────── Alpaca 일봉(분할 미반영) ─────────────
def get(params, head, pace):
    for attempt in range(10):
        pace.wait()
        try:
            r = requests.get(fa.URL, headers=head, params=params, timeout=90)
        except requests.exceptions.RequestException:
            time.sleep(5 + 5 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("재시도 초과")


def fetch_daily(syms):
    cache = os.path.join(TMP, "alp1d_raw.parquet")
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    head, pace = fa.keys(), fa.Pace()
    rows = []
    for i in range(0, len(syms), 100):
        params = {"symbols": ",".join(syms[i:i + 100]), "timeframe": "1Day", "start": "2026-11-18T05:00:00Z",
                  "end": "2026-12-18T23:59:59Z", "limit": 10000, "adjustment": "raw", "feed": "sip"}
        token = None
        while True:
            if token:
                params["page_token"] = token
            j = get(params, head, pace)
            for s, b in (j.get("bars") or {}).items():
                for x in b:
                    rows.append((s, x["t"][:10], x["o"], x["c"], x["v"], x.get("vw")))
            token = j.get("next_page_token")
            if not token:
                break
        print("일봉", i + 100, len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["symbol", "date", "Open", "Close", "Volume", "VWAP"])
    d = d.drop_duplicates(["symbol", "date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    d.to_parquet(cache, index=False)
    return d


def dv20_close(d, dec):
    d = d.copy()
    d["dv"] = (d["Volume"] * d["VWAP"].fillna(d["Close"])).where(d["Volume"] > 0, 0.0)
    sess = sorted(d.loc[d.symbol == "SPY", "date"])
    piv = d.pivot(index="date", columns="symbol", values="dv").reindex(sess)
    first = (piv > 0).idxmax()
    filled = piv.fillna(0.0)
    for s in piv.columns:
        filled.loc[filled.index < first[s], s] = np.nan
    i = sess.index(str(dec))
    win = filled.iloc[i - 19:i + 1]
    med = win.median(axis=0, skipna=True)          # min_periods=1 (상장 전 NaN 제외)
    px = d[d.date == str(dec)].set_index("symbol")["Close"]
    return med, px, sess[i - 19:i + 1]


# ───────────── Yahoo 60분봉 ─────────────
def ysym(s):
    return s.replace(".", "-").replace("/", "-")


def fetch_60m(syms):
    os.makedirs(os.path.join(TMP, "yf60"), exist_ok=True)
    out = {}
    todo = [s for s in syms if not os.path.exists(os.path.join(TMP, "yf60", f"{s}.parquet"))]
    for rnd in range(3):
        if not todo:
            break
        for i in range(0, len(todo), 40):
            chunk = todo[i:i + 40]
            d = yf.download([ysym(s) for s in chunk], start="2026-12-10", end="2026-12-19", interval="60m",
                            prepost=False, auto_adjust=False, group_by="ticker", threads=True, progress=False)
            for s in chunk:
                try:
                    x = d[ysym(s)].dropna(how="all")
                except KeyError:
                    continue
                if x.empty:
                    continue
                x = x[["Open", "High", "Low", "Close", "Volume"]].copy()
                x.index = x.index.tz_convert("America/New_York")
                x.to_parquet(os.path.join(TMP, "yf60", f"{s}.parquet"))
            time.sleep(1.0)
        todo = [s for s in todo if not os.path.exists(os.path.join(TMP, "yf60", f"{s}.parquet"))]
        if todo:
            time.sleep(15)
    for s in syms:
        p = os.path.join(TMP, "yf60", f"{s}.parquet")
        if os.path.exists(p):
            out[s] = pd.read_parquet(p)
    return out


def build_panel(bars, days):
    """종목별 → (C: 세션×7 칸 종가, 체결 없는 칸은 직전 종가, 체결 없는 세션은 NaN), P: 세션 체결 여부."""
    nb = np.array([4 if d in HALF else 7 for d in days])
    off = np.concatenate([[0], np.cumsum(nb)])
    didx = {d: i for i, d in enumerate(days)}
    T, Cs, Ps = [], [], []
    for s, df in bars.items():
        idx = df.index
        m = idx.hour * 60 + idx.minute
        v = df["Volume"].to_numpy(dtype=float)
        flat = (df["High"] <= df["Low"]).to_numpy()
        ok = np.isfinite(v) & ((v > 0) | ~flat) & df["Close"].notna().to_numpy() & df["Open"].notna().to_numpy()
        ok &= (m >= OPEN_MIN) & (m < 960) & ((m - OPEN_MIN) % 60 == 0)
        dd = np.array([didx.get(x, -1) for x in idx.date])
        k = (m - OPEN_MIN) // 60
        ok &= dd >= 0
        ok &= k < np.where(dd >= 0, nb[np.maximum(dd, 0)], 0)
        c = np.full(off[-1], np.nan)
        c[off[dd[ok]] + k[ok]] = df["Close"].to_numpy()[ok]
        pres = np.zeros(len(days), bool)
        pres[np.unique(dd[ok])] = True
        c = pd.Series(c).ffill().to_numpy().copy()
        for i in np.where(~pres)[0]:
            c[off[i]:off[i + 1]] = np.nan
        T.append(s)
        Cs.append(c)
        Ps.append(pres)
    return T, np.vstack(Cs), np.vstack(Ps), off


def slope(X):
    n = X.shape[1]
    L = np.cumsum(X, axis=1)
    k = np.arange(1, n + 1, dtype=float)
    kc = k - k.mean()
    return (L - L.mean(axis=1, keepdims=True)) @ kc / (kc @ kc) * BPD


def rank_universe(T, C, P, off, i, M):
    R = np.full_like(C, np.nan)
    R[:, 1:] = C[:, 1:] / C[:, :-1] - 1
    old = np.arange(off[i - 3], off[i - 1])
    rec = np.arange(off[i - 1], off[i + 1])
    cols = np.concatenate([old, rec])
    Rw = R[np.ix_(M, cols)]
    with np.errstate(invalid="ignore"):
        B = np.nanmean(Rw, axis=0)
    X = np.log1p(Rw) - np.log1p(B)[None, :]
    valid = np.isfinite(X).all(axis=1) & P[M, i - 3:i + 1].all(axis=1)
    no = len(old)
    s_rec, s_old = slope(X[:, no:]), slope(X[:, :no])
    s2 = np.where(valid, s_rec - s_old, np.nan)
    s0 = X[:, no:].sum(axis=1)
    lc = C[:, off[1:] - 1]
    ret2 = lc[M, i] / lc[M, i - 2] - 1
    tk = np.array([T[a] for a in M])
    cand = np.where(np.isfinite(s2))[0]
    order = cand[np.lexsort((tk[cand], -s0[cand], -s2[cand]))]
    ranking = [dict(rank=r, ticker=str(tk[a]), s2=round(float(s2[a]), 6), s_recent=round(float(s_rec[a]), 6),
                    s_prior=round(float(s_old[a]), 6), s0=round(float(s0[a]), 6), ret2d=round(float(ret2[a]), 6),
                    close=round(float(lc[M[a], i]), 4))
               for r, a in enumerate(order, 1)]
    missing = [str(tk[a]) for a in range(len(M)) if not np.isfinite(s2[a])]
    return ranking, missing


def main():
    os.makedirs(TMP, exist_ok=True)
    st = pd.read_csv(os.path.join(WIDE, "inputs", "symbols.csv"))
    nas = st.loc[st.src == "nasdaq_active", "symbol"].tolist()
    semi = st.loc[st.semi51, "symbol"].tolist()
    d = fetch_daily(sorted(set(nas) | set(semi) | {"SPY"}))
    med, px, dv_sess = dv20_close(d, DEC)
    assert dv_sess[-1] == str(DEC) and len(dv_sess) == 20, dv_sess
    base = pd.DataFrame({"dv20": med.reindex(nas), "close": px.reindex(nas)})
    base = base[base.dv20.notna()]
    elig_px = base[base.close >= 5.0].copy()
    elig_px["sym"] = elig_px.index
    elig_px = elig_px.sort_values(["dv20", "sym"], ascending=[False, True])
    fetch = list(elig_px.index[:N_FETCH])
    bars = fetch_60m(sorted(set(fetch) | set(semi) | {"SPY"}))
    spy = bars["SPY"]
    m = spy.index.hour * 60 + spy.index.minute
    days = sorted(set(spy.index[(m >= OPEN_MIN) & (m < 960)].date))
    assert days[-1] == DEC, days
    T, C, P, off = build_panel(bars, days)
    tix = {t: i for i, t in enumerate(T)}
    i = days.index(DEC)
    # N100: 5세션 존재 + $5 + DV20 순
    members, excluded = [], []
    for s in fetch:
        if s in tix and P[tix[s], i - 4:i + 1].all():
            members.append(s)
        else:
            excluded.append(dict(ticker=s, dv20=float(elig_px.dv20[s]),
                                 reason="Yahoo 60분봉 없음" if s not in tix else
                                 "5세션 중 체결 없는 세션: " + ",".join(str(days[j]) for j in range(i - 4, i + 1)
                                                                  if not P[tix[s], j])))
        if len(members) == 100:
            last_fetched = fetch.index(s)
            break
    assert len(members) == 100, len(members)
    # 경계 98~105위(문턱 통과 순위)
    elig_rank = [s for s in fetch if s in tix and P[tix[s], i - 4:i + 1].all()]
    boundary = [dict(rank=r + 1, ticker=s, dv20_musd=round(float(elig_px.dv20[s]) / 1e6, 3),
                     close=float(elig_px.close[s])) for r, s in enumerate(elig_rank) if 97 <= r <= 104]
    M = np.array([tix[s] for s in members])
    rk100, miss100 = rank_universe(T, C, P, off, i, M)
    semi_in = [s for s in semi if s in tix]
    rk51, miss51 = rank_universe(T, C, P, off, i, np.array([tix[s] for s in semi_in]))
    desk = json.load(open(DESK_PICKS, encoding="utf-8"))
    desk_picks = [p["ticker"] for p in desk["picks"]]
    mine = [r["ticker"] for r in rk51[:3]]
    by = {r["ticker"]: r for r in rk51}
    cmp = []
    for p in desk["ranking"]:
        if p["ticker"] in by:
            cmp.append(dict(ticker=p["ticker"], desk_rank=p["rank"], indep_rank=by[p["ticker"]]["rank"],
                            desk_s2=p["s2"], indep_s2=by[p["ticker"]]["s2"],
                            diff=round(by[p["ticker"]]["s2"] - p["s2"], 6)))
    dvinfo = {s: dict(ticker=s, dv20_musd=round(float(elig_px.dv20[s]) / 1e6, 3), close=float(elig_px.close[s]))
              for s in members}
    for r in rk100:
        r["dv20_musd"] = dvinfo[r["ticker"]]["dv20_musd"]
    res = {
        "decision_date": str(DEC), "entry_date": "2026-12-21", "exit_date": "2026-12-22",
        "rule": "S2|60m|W2 (K3), 비용 0%",
        "sources": {"daily": "Alpaca SIP 1Day adjustment=raw 2026-11-18..12-18 (새로 받음)",
                    "intraday": "yfinance 60m prepost=False auto_adjust=False 2026-12-10..12-18 (새로 받음, 12/19 토 받음)"},
        "sessions_panel": [str(x) for x in days],
        "sessions_presence_t4_t": [str(x) for x in days[i - 4:i + 1]],
        "sessions_score_t3_t": [str(x) for x in days[i - 3:i + 1]],
        "r_anchor_session": str(days[i - 4]),
        "dv20_sessions": dv_sess,
        "n_nasdaq_active": len(nas), "n_with_daily": int(len(base)), "n_price_ge5": int(len(elig_px)),
        "n_fetched_60m": len(fetch), "rank_of_100th_member_in_price_list": last_fetched + 1,
        "excluded_before_100": excluded,
        "N100": {"n_members": 100, "n_valid": len(rk100), "missing_s2": miss100,
                 "members": [dvinfo[s] for s in members], "ranking": rk100, "boundary_dv20_98_105": boundary},
        "U51": {"n_members": len(semi_in), "not_in_yahoo": [s for s in semi if s not in tix], "n_valid": len(rk51),
                "missing_s2": miss51, "ranking": rk51, "top3": mine, "desk_lock_top3": desk_picks,
                "matches_desk_lock": mine == desk_picks, "desk_vs_indep_s2": cmp},
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("N100 상위 10")
    for r in rk100[:10]:
        print(r)
    print("결측", miss100)
    print("경계", boundary)
    print("U51 상위 3", mine, "데스크", desk_picks, mine == desk_picks)
    for c in cmp[:10]:
        print(c)


if __name__ == "__main__":
    main()
