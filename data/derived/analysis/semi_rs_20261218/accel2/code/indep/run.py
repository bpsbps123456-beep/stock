"""S2 W2 60분봉 상위 3 — 독립 재구현(엔진 코드·결과를 보지 않고 BRIEF와 1세대 부록만으로 작성).

대표 설정 `S2|60m|W2|K3|TOP`과 같은 시점의 EW를 원자료(Alpaca SIP 5분봉)에서 다시 계산한다.
  - 세션: SPY 5분봉에 09:30~16:00 봉이 있는 날. 조기 폐장(HALF)은 09:30~12:55 칸만 정규장.
  - 5분 칸 결측은 직전 종가로 채우고, 정규장 봉이 하나도 없는 종목·세션은 결측.
  - 60분봉: 09:30 기준 [09:30+60k, 09:30+60(k+1)) 칸의 마지막 종가. 전일 7개, 조기 폐장 4개.
  - r = 종가/직전 봉 종가 − 1(세션을 넘어 이어짐). B = 그 봉 r이 있는 유니버스 종목 평균.
  - x = log(1+r) − log(1+B). S1 = (L_k=x_1..x_k를 k에 회귀한 기울기) × 7. S2 = S1(t−1,t) − S1(t−3,t−2).
  - 순위: S2 내림차순, 동점은 S0 W2(최근 2세션 60분봉 x 합) 내림차순, 그다음 티커.
  - t+1 09:30 시가 매수(없으면 09:30~10:00 첫 봉 시가), t+2 같은 규칙 시가 매도. 마지막 진입일은 그날 15:55 봉 종가.
  - 비용 0%.
엄격 규칙: 창 안 x에 하나라도 결측(자료 시작 첫 봉 포함)이 있으면 그 종목 신호는 결측.
보조(lenient): 자료 시작 첫 봉의 정의되지 않은 x만 예외로 다룬 두 가지 변형을 notes에 적는다.

실행: py run.py  (작업 폴더 무관)
"""
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = os.path.abspath(os.path.join(HERE, "..", ".."))
F = os.path.dirname(A)
OUT = os.path.join(A, "results", "indep")
sys.path.insert(0, os.path.join(F, "code"))
from universe import universe  # noqa: E402

NAME = "S2|60m|W2|K3|TOP"
BAR_MIN, BPD, W, K = 60, 7, 2, 3
OPEN_MIN = 9 * 60 + 30
HALF = {date(2026, 11, 27), date(2026, 12, 24), date(2025, 7, 3), date(2025, 11, 28), date(2025, 12, 24)}
YEARS = {
    2026: os.path.join(F, "cache", "sip5m"),
    2025: os.path.join(F, "cache", "sip5m_2025"),
}


def minutes(idx):
    return idx.hour * 60 + idx.minute


def sessions_from_spy(cache):
    spy = pd.read_parquet(os.path.join(cache, "SPY.parquet"))
    m = minutes(spy.index)
    reg = spy[(m >= OPEN_MIN) & (m < 16 * 60)]
    days = sorted(set(reg.index.date))
    # 조기 폐장 확인: 13:00 뒤 거래량 비율이 작은 날이 HALF 목록과 같아야 한다
    m2 = minutes(reg.index)
    v1 = reg[m2 < 780].groupby(reg[m2 < 780].index.date)["Volume"].sum()
    v2 = reg[m2 >= 780].groupby(reg[m2 >= 780].index.date)["Volume"].sum().reindex(v1.index).fillna(0)
    low = sorted(d for d, v in (v2 / v1).items() if v < 0.35)
    expect = sorted(d for d in HALF if days[0] <= d <= days[-1])
    assert low == expect, (low, expect)
    return days


def build(year):
    cache = YEARS[year]
    days = sessions_from_spy(cache)
    nslot = [42 if d in HALF else 78 for d in days]
    off = np.concatenate([[0], np.cumsum(nslot)])
    S = int(off[-1])
    didx = {d: i for i, d in enumerate(days)}
    # 60분 봉 칸: 세션별 봉 수, 각 봉의 마지막 5분 칸(전역 번호)
    bar_last, bar_sess = [], []
    for i, n in enumerate(nslot):
        nb = (n * 5 + BAR_MIN - 1) // BAR_MIN
        for b in range(nb):
            last = min((b + 1) * BAR_MIN // 5, n) - 1
            bar_last.append(off[i] + last)
            bar_sess.append(i)
    bar_last = np.array(bar_last)
    bar_sess = np.array(bar_sess)
    sess_bars = [np.where(bar_sess == i)[0] for i in range(len(days))]

    tickers = sorted(universe())
    present_t, closes, opens_entry, close_last = [], {}, {}, {}
    absent = []
    present = {}
    for T in tickers:
        p = os.path.join(cache, f"{T}.parquet")
        if not os.path.exists(p):
            absent.append(T)
            continue
        df = pd.read_parquet(p)
        m = minutes(df.index)
        dts = df.index.date
        si = np.array([didx.get(d, -1) for d in dts])
        ok = (si >= 0) & (m >= OPEN_MIN)
        lim = np.array([nslot[s] if s >= 0 else 0 for s in si])
        slot = (m - OPEN_MIN) // 5
        ok &= (slot < lim) & ((m - OPEN_MIN) % 5 == 0)
        reg = df[ok]
        gs = off[si[ok]] + slot[ok]
        c = np.full(S, np.nan)
        c[gs] = reg["Close"].to_numpy()
        pres = np.zeros(len(days), bool)
        pres[np.unique(si[ok])] = True
        c = pd.Series(c).ffill().to_numpy().copy()
        for i in np.where(~pres)[0]:
            c[off[i]:off[i + 1]] = np.nan
        closes[T] = c
        present[T] = pres
        # 진입·청산 가격: 09:30 봉 시가, 없으면 09:30~10:00 첫 봉 시가
        o = np.full(len(days), np.nan)
        rs, rm, ro = si[ok], m[ok], reg["Open"].to_numpy()
        first30 = rm < 600
        tmp = pd.DataFrame({"s": rs[first30], "m": rm[first30], "o": ro[first30]}).sort_values(["s", "m"])
        g = tmp.groupby("s").first()
        o[g.index.to_numpy()] = g["o"].to_numpy()
        opens_entry[T] = o
        close_last[T] = np.array([c[off[i + 1] - 1] for i in range(len(days))])
        present_t.append(T)
    T_ = present_t
    nb = len(bar_last)
    BC = np.vstack([closes[T][bar_last] for T in T_])  # 종목 × 봉
    R = np.full_like(BC, np.nan)
    R[:, 1:] = BC[:, 1:] / BC[:, :-1] - 1
    with np.errstate(invalid="ignore"):
        Bm = np.nanmean(np.where(np.isfinite(R), R, np.nan), axis=0)
    X = np.log1p(R) - np.log1p(Bm)[None, :]
    P = np.vstack([present[T] for T in T_])
    return dict(days=days, T=T_, absent=absent, X=X, P=P, sess_bars=sess_bars,
                opens=np.vstack([opens_entry[T] for T in T_]),
                closes_last=np.vstack([close_last[T] for T in T_]), nbars=nb)


def slope(xs, mode="strict"):
    """L_k = x_1..x_k 누적합을 k=1..n에 회귀한 기울기 × BPD."""
    xs = np.asarray(xs, float)
    if mode == "drop":
        xs = xs[np.isfinite(xs)]
    elif mode == "zero":
        xs = np.where(np.isfinite(xs), xs, 0.0)
    if len(xs) < 2 or not np.all(np.isfinite(xs)):
        return np.nan
    L = np.cumsum(xs)
    k = np.arange(1, len(L) + 1, dtype=float)
    kc = k - k.mean()
    return float((kc * (L - L.mean())).sum() / (kc * kc).sum()) * BPD


def signals(D, mode="strict"):
    """결정 세션 i마다 종목별 (S2, S0W2). 엄격: 창 안 x 결측이면 NaN. lenient는 자료 시작 첫 봉만 예외."""
    X, P, sb = D["X"], D["P"], D["sess_bars"]
    n_s = len(D["days"])
    S2 = np.full((len(D["T"]), n_s), np.nan)
    S0 = np.full_like(S2, np.nan)
    for i in range(2 * W - 1, n_s):
        rec = np.concatenate([sb[j] for j in range(i - W + 1, i + 1)])
        old = np.concatenate([sb[j] for j in range(i - 2 * W + 1, i - W + 1)])
        for a in range(len(D["T"])):
            if not P[a, i - 2 * W + 1:i + 1].all():
                continue
            xr, xo = X[a, rec], X[a, old]
            if mode != "strict":
                # 자료 시작 첫 봉(전역 0번) 외의 결측은 그대로 결측
                bad_o = ~np.isfinite(xo) & (old != 0)
                if bad_o.any() or not np.all(np.isfinite(xr)):
                    continue
                s_old = slope(xo, mode)
            else:
                if not (np.all(np.isfinite(xr)) and np.all(np.isfinite(xo))):
                    continue
                s_old = slope(xo)
            S2[a, i] = slope(xr) - s_old
            S0[a, i] = xr.sum()
    return S2, S0


def backtest(D, S2, S0):
    days, T = D["days"], D["T"]
    O, CL = D["opens"], D["closes_last"]
    n_s = len(days)
    rows, picks = [], []
    for i in range(n_s - 1):  # 결정 i → 진입 i+1
        e = i + 1
        last = e == n_s - 1
        exit_px = CL[:, e] if last else O[:, e + 1]
        ent = O[:, e]
        ok_px = np.isfinite(ent) & np.isfinite(exit_px)
        ret_all = np.where(ok_px, exit_px / ent - 1, np.nan)
        ew = float(np.nanmean(ret_all)) if ok_px.any() else np.nan
        sig = S2[:, i]
        cand = [a for a in range(len(T)) if np.isfinite(sig[a])]
        if not cand:
            continue  # 신호 계산 전 — 표에서 뺀다(현금일 아님)
        order = sorted(cand, key=lambda a: (-sig[a], -S0[a, i], T[a]))[:K]
        held = [a for a in order if np.isfinite(ent[a])]
        for a in held:
            assert np.isfinite(exit_px[a]), (T[a], days[e])
        r = float(np.mean([ret_all[a] for a in held])) if held else 0.0
        rows.append((pd.Timestamp(days[e]), r, ew))
        for rank, a in enumerate(order, 1):
            picks.append(dict(decision_date=str(days[i]), entry_date=str(days[e]),
                              exit_date=str(days[e]) if last else str(days[e + 1]),
                              exit_type="same_day_close_15:55" if last else "next_open_09:30",
                              rank=rank, ticker=T[a], S2=sig[a], S0W2=S0[a, i],
                              entry_px=ent[a], exit_px=exit_px[a],
                              ret=ret_all[a] if a in held else np.nan, held=a in held))
    ret = pd.DataFrame(rows, columns=["entry_date", NAME, "EW"]).set_index("entry_date")
    return ret, pd.DataFrame(picks)


def cum(s):
    return float((1 + s).prod() - 1)


def period(ret, a, b):
    s = ret.loc[a:b]
    if s.empty:
        return None
    cs, ce = cum(s[NAME]), cum(s["EW"])
    return dict(first=str(s.index[0].date()), last=str(s.index[-1].date()), n=len(s),
                cum=round(cs * 100, 3), ew=round(ce * 100, 3), excess_pp=round((cs - ce) * 100, 3))


def best_day_removed(ret, a, b):
    s = ret.loc[a:b]
    ex = s[NAME] - s["EW"]
    d = ex.idxmax()
    t = s.drop(d)
    return dict(best_day=str(d.date()), best_day_excess_pp=round(float(ex.max()) * 100, 3),
                excess_pp_without=round((cum(t[NAME]) - cum(t["EW"])) * 100, 3))


def selfcheck(D, S2):
    """slope를 np.polyfit로 몇 개 다시 계산해 맞춰 본다."""
    X, sb = D["X"], D["sess_bars"]
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(40):
        i = int(rng.integers(2 * W - 1, len(D["days"])))
        a = int(rng.integers(0, len(D["T"])))
        if not np.isfinite(S2[a, i]):
            continue
        rec = np.concatenate([sb[j] for j in range(i - W + 1, i + 1)])
        old = np.concatenate([sb[j] for j in range(i - 2 * W + 1, i - W + 1)])
        f = lambda xs: np.polyfit(np.arange(1, len(xs) + 1), np.cumsum(xs), 1)[0] * BPD
        assert abs(f(X[a, rec]) - f(X[a, old]) - S2[a, i]) < 1e-10
        n += 1
    return n


def main():
    notes = {"setting": NAME, "cost": "0%", "role": "independent reimplementation (BRIEF·부록만, 엔진 코드·결과 미열람)",
             "manifests_verified": {"2026": "ffb8e763b1cd", "2025": "28cc0b97d16f"},
             "assumptions": [
                 "세션 = SPY 5분봉 09:30~16:00 봉이 있는 날; 조기 폐장 2026-11-27, 2025-07-03·11-28·12-24는 09:30~12:55 칸만(13시 뒤 거래량 비율로 확인)",
                 "60분봉: 전일 7개(마지막 15:30~16:00), 조기 폐장 4개(마지막 12:30~13:00); S1 단위는 항상 7",
                 "5분 칸 결측은 직전 종가(세션 넘어)로 채움; 정규장 봉이 없는 종목·세션은 결측; 상장 전 칸은 결측",
                 "엄격: 창 안 x가 하나라도 결측이면 신호 결측(자료 시작 첫 봉은 전 세션 종가가 없어 결측) → 첫 진입일이 하루 늦음",
                 "동점 가르기 S0 W2 = 최근 2세션 60분봉 x 합(부동소수 동점은 실제로 없음)",
                 "EW = 진입 시가·청산 가격이 모두 있는 유니버스 전 종목 단순 평균",
                 "초과 = 대표 누적 − EW 누적(%p); 최고의 하루 = 일별(대표−EW)이 가장 큰 진입일을 두 열에서 함께 뺌",
             ]}
    periods = {2026: [("2026-05-07", "2026-06-30"), ("2026-07-01", "2026-10-30"), ("2026-11-02", "2026-12-17"),
                      ("2026-10-01", "2026-12-17"), ("2026-12-01", "2026-12-17"), ("2026-07-01", "2026-12-17")],
               2025: [("2025-03-03", "2025-12-31"), ("2025-03-03", "2025-06-30"), ("2025-07-01", "2025-12-31")]}
    for year in (2026, 2025):
        D = build(year)
        S2, S0 = signals(D, "strict")
        nchk = selfcheck(D, S2)
        ret, pk = backtest(D, S2, S0)
        ret.to_parquet(os.path.join(OUT, f"returns_{year}.parquet"))
        pk.to_csv(os.path.join(OUT, f"picks_{year}.csv"), index=False)
        y = {"sessions": len(D["days"]), "first_session": str(D["days"][0]), "last_session": str(D["days"][-1]),
             "tickers": len(D["T"]), "absent": D["absent"], "polyfit_selfcheck_n": nchk,
             "first_entry": str(ret.index[0].date()), "last_entry": str(ret.index[-1].date()), "n_entries": len(ret),
             "days_with_fewer_than_K_held": int((pk.groupby("entry_date")["held"].sum() < K).sum()),
             "periods": {f"{a}..{b}": period(ret, a, b) for a, b in periods[year]}}
        if year == 2026:
            y["best_day_removed_11-02..12-17"] = best_day_removed(ret, "2026-11-02", "2026-12-17")
            mon = {}
            for mth in range(7, 13):
                a = f"2026-{mth:02d}-01"
                b = (pd.Timestamp(a) + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
                mon[a[:7]] = period(ret, a, b)
            y["monthly_7_12"] = mon
            y["months_positive_excess_7_12"] = sum(1 for v in mon.values() if v and v["excess_pp"] > 0)
        # lenient 변형: 자료 시작 첫 봉의 x만 예외(drop=그 봉 빼고 회귀, zero=0으로 둠)
        lv = {}
        for mode in ("drop", "zero"):
            S2l, S0l = signals(D, mode)
            rl, pl = backtest(D, S2l, S0l)
            extra = rl.index.difference(ret.index)
            same = rl.loc[ret.index].sub(ret).abs().max().max()
            first_p = pl[pl.entry_date == str(rl.index[0].date())][["ticker", "S2"]].to_dict("records")
            ps = {f"{a}..{b}": period(rl, a, b) for a, b in periods[year][:1]}
            lv[mode] = {"extra_entries": [str(d.date()) for d in extra],
                        "extra_rows": {str(d.date()): {NAME: round(float(rl.loc[d, NAME]) * 100, 3),
                                                       "EW": round(float(rl.loc[d, "EW"]) * 100, 3)} for d in extra},
                        "first_entry_picks": first_p, "max_abs_diff_on_common_dates": float(same),
                        "periods": ps}
        y["lenient_first_bar_variants"] = lv
        notes[str(year)] = y
        print(year, json.dumps(y["periods"], ensure_ascii=False))
    with open(os.path.join(OUT, "notes.json"), "w", encoding="utf-8") as f:
        json.dump(notes, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(notes, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
