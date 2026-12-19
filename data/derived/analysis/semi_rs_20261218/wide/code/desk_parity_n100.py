"""데스크 N100 경로 ↔ 연구 N100 대조(과거 결정일). desk 코드는 import만 하고 고치지 않는다.

데스크 경로: desk.semi_accel의 fetch_daily → n100_members(40세션) → fetch_bars(세션별 5분봉) → sessions_ending(7)
→ rank_signals(bars, sessions, {T: None}). 목록은 연구와 같은 inputs/symbols.csv(src ∈ nasdaq_active·nasdaq_inactive).
연구 쪽: engine.from_yahoo → member_fns 'N100'(결정일별 멤버) → engine.score, 순위는 results/main/picks_N100.csv.
분해(원인 가르기): A 연구(Yahoo·연구 멤버) / B Yahoo 계산·데스크 멤버 / C 데스크 계산(Alpaca 5분봉)·연구 멤버 / D 데스크.
  A↔B 차이 = 멤버 경계 효과, A↔C 차이 = 자료원(Yahoo 60분봉 vs Alpaca 5분봉) 효과.
K3: 데스크 상위 3을 연구 가격(engine run과 같은 진입 O9[e], 청산 O9[e+1]→FO[e+1]→LC[e])으로 다시 채점.
기록 폴더(data/derived/desk/semi_accel/)에는 쓰지 않는다(n100_universe·build·payload 호출 없음).
받은 자료는 %TEMP%/desk_parity_n100/ 에 parquet로 둔다(다시 돌리면 재사용).

실행: py desk_parity_n100.py → ../results/recent/desk_parity_n100.json
"""
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from desk import config as dconfig  # noqa: E402
from desk import semi_accel as sa  # noqa: E402

W = E.W
OUT = os.path.join(W, "results", "recent", "desk_parity_n100.json")
TMP = os.path.join(tempfile.gettempdir(), "desk_parity_n100")
ENTRY_A, ENTRY_B = "2026-11-02", "2026-12-17"
os.makedirs(TMP, exist_ok=True)


def cached_daily(fn):
    p = os.path.join(TMP, "daily.parquet")
    if os.path.exists(p):
        return pd.read_parquet(p)
    d = fn()
    d.to_parquet(p)
    return d


def cached_bars(fn):
    p = os.path.join(TMP, "bars5m.parquet")
    if os.path.exists(p):
        z = pd.read_parquet(p)
        return {s: g.drop(columns="symbol") for s, g in z.groupby("symbol")}
    b = fn()
    pd.concat([df.assign(symbol=s) for s, df in b.items()]).to_parquet(p)
    return b


def full_desk_rank(daily, listed, sessions):
    """n100_members를 상위 컷 없이(모듈 상수 N_TOP만 실행 중에 잠시 키움) — 경계 밖 순위를 보려고."""
    old = sa.N_TOP
    try:
        sa.N_TOP = 10 ** 6
        return sa.n100_members(daily, listed, sessions)
    finally:
        sa.N_TOP = old


def top(rank_list, k):
    return [r["ticker"] for r in rank_list[:k]]


def main():
    t0 = time.time()
    st = E.symbols_table()
    listed = sorted(st.loc[st.src.isin(["nasdaq_active", "nasdaq_inactive"]), "symbol"].astype(str))
    picks = pd.read_csv(os.path.join(W, "results", "main", "picks_N100.csv"))
    pw = picks[(picks.entry_date >= ENTRY_A) & (picks.entry_date <= ENTRY_B)]
    decisions = sorted(pw.decision_date.unique())
    cal = dconfig.market_calendar()
    win40 = {d: [x.date().isoformat() for x in cal.sessions_window(d, -sa.DAILY_LOOKBACK)] for d in decisions}
    sess7 = {d: sa.sessions_ending(d) for d in decisions}
    print("결정일", len(decisions), decisions[0], decisions[-1], "목록", len(listed), flush=True)

    # ── 데스크 경로: 일봉 → 멤버 ──
    daily = cached_daily(lambda: sa.fetch_daily(listed, win40[decisions[0]][0], decisions[-1]))
    print("일봉", len(daily), "행", daily.symbol.nunique(), "종목", round(time.time() - t0), "s", flush=True)
    desk_full = {d: full_desk_rank(daily, listed, win40[d]) for d in decisions}
    desk_mem = {d: desk_full[d][:sa.N_TOP] for d in decisions}
    for d in decisions[:3]:   # 진짜 함수 결과(N_TOP 그대로)와 같은지
        assert sa.n100_members(daily, listed, win40[d]) == desk_mem[d], d

    # ── 연구 쪽: 판·멤버·S2 ──
    panel = E.from_yahoo(st["symbol"].tolist())
    print("판", len(panel.T), "종목", round(time.time() - t0), "s", flush=True)
    fns, DV = E.member_fns(panel)
    _, RAWPX = E.filter_inputs(panel)
    LC = np.where(np.isfinite(RAWPX), RAWPX, panel.LC)
    nas = set(listed)
    isnas = np.array([t in nas for t in panel.T])
    T = np.array(panel.T)
    R, LR = E.bar_returns(panel)
    didx = {str(d): i for i, d in enumerate(panel.days)}

    def research_full(i):
        elig = isnas & panel.P[:, i - 4:i + 1].all(axis=1) & np.nan_to_num(LC[:, i] >= 5.0, nan=False)
        idx = np.where(elig)[0]
        o = np.lexsort((T[idx], -DV[idx, i]))
        return idx[o]

    def eng_rank(i, M):
        M = np.sort(np.asarray(M, int))
        s2, s0 = E.score(panel, R, LR, M, i)
        cand = np.where(np.isfinite(s2))[0]
        tk = T[M[cand]]
        o = cand[np.lexsort((tk, -s0[cand], -s2[cand]))]
        return [{"ticker": str(T[M[a]]), "s2": float(s2[a]), "s0": float(s0[a])} for a in o]

    def price_ret(tk, e):
        if tk not in panel.tix or e + 1 >= len(panel.days):
            return None
        a = panel.tix[tk]
        ent = panel.O9[a, e]
        x1, x2 = panel.O9[a, e + 1], panel.FO[a, e + 1]
        ex = x1 if np.isfinite(x1) else (x2 if np.isfinite(x2) else panel.LC[a, e])
        r = ex / ent - 1
        return float(r) if np.isfinite(r) else None

    res_full, res_mem = {}, {}
    for d in decisions:
        i = didx[d]
        fr = research_full(i)
        res_full[d] = [str(x) for x in T[fr]]
        mem = np.sort(fns["N100"](i))
        assert sorted(T[mem]) == sorted(T[fr[:100]]), d
        res_mem[d] = sorted(str(x) for x in T[mem])

    # ── 5분봉: 데스크·연구 멤버 합집합을 세션별로 한 번 받기 ──
    union = sorted(set().union(*[{m["ticker"] for m in desk_mem[d]} for d in decisions],
                               *[set(res_mem[d]) for d in decisions]))
    all_sess = sorted({s for d in decisions for s, _ in sess7[d]})
    closes = {s: c for d in decisions for s, c in sess7[d]}
    windows = [(sa._session_open(s), closes[s]) for s in all_sess]
    print("5분봉 종목", len(union), "세션", len(all_sess), flush=True)
    bars = cached_bars(lambda: sa.fetch_bars(union, windows))
    print("5분봉 받음", len(bars), "종목", round(time.time() - t0), "s", flush=True)

    days_out, k3 = [], []
    n_mem_mis = n_top3_mis = 0
    max_s2 = (0.0, None, None)
    for d in decisions:
        i = didx[d]
        e = i + 1
        entry = str(panel.days[e])
        dset = {m["ticker"] for m in desk_mem[d]}
        rset = set(res_mem[d])
        drank = {m["ticker"]: k for k, m in enumerate(desk_full[d], 1)}
        rrank = {t: k for k, t in enumerate(res_full[d], 1)}
        ddv = {m["ticker"]: m["dv20"] for m in desk_full[d]}
        only_d = sorted(dset - rset, key=lambda t: drank[t])
        only_r = sorted(rset - dset, key=lambda t: rrank[t])

        def why(t):
            out = {"ticker": t, "desk_dv_rank": drank.get(t), "research_dv_rank": rrank.get(t),
                   "desk_dv20": ddv.get(t)}
            if t in panel.tix:
                a = panel.tix[t]
                out["research_dv20"] = round(float(DV[a, i]), 2)
                out["research_price"] = None if not np.isfinite(LC[a, i]) else round(float(LC[a, i]), 4)
                out["research_present5"] = bool(panel.P[a, i - 4:i + 1].all())
            else:
                out["research_in_panel"] = False
            dd = daily[(daily.symbol == t) & daily.date.isin(win40[d][-5:])]
            out["desk_vol_days5"] = int((dd.volume > 0).sum())
            cl = daily[(daily.symbol == t) & (daily.date == d)].close
            out["desk_close"] = float(cl.iloc[0]) if len(cl) else None
            return out

        # 네 순위
        A = pw[pw.decision_date == d].sort_values("rank")
        A_top = A.ticker.tolist()
        A_full = eng_rank(i, [panel.tix[t] for t in res_mem[d]])
        assert [r["ticker"] for r in A_full[:10]] == A_top, (d, A_top)
        B_full = eng_rank(i, [panel.tix[t] for t in dset if t in panel.tix])
        Dr = sa.rank_signals({t: bars[t] for t in dset if t in bars}, sess7[d], {t: None for t in dset})
        Cr = sa.rank_signals({t: bars[t] for t in rset if t in bars}, sess7[d], {t: None for t in rset})
        D_full, C_full = Dr["ranking"], Cr["ranking"]
        a3, b3, c3, d3 = A_top[:3], top(B_full, 3), top(C_full, 3), top(D_full, 3)

        s2a = {r["ticker"]: r["s2"] for r in A_full}
        s2d = {r["ticker"]: r["s2"] for r in D_full}
        s2c = {r["ticker"]: r["s2"] for r in C_full}
        common = sorted(set(s2a) & set(s2d))
        diffs = {t: s2d[t] - s2a[t] for t in common}
        mx = max(diffs, key=lambda t: abs(diffs[t])) if diffs else None
        if mx and abs(diffs[mx]) > abs(max_s2[0]):
            max_s2 = (diffs[mx], mx, d)
        cs = {t: s2c[t] - s2a[t] for t in set(s2a) & set(s2c)}
        mem_mis = dset != rset
        t3_mis = set(d3) != set(a3)
        n_mem_mis += mem_mis
        n_top3_mis += t3_mis
        cause = None
        if t3_mis:
            memb = set(b3) != set(a3)    # Yahoo 계산에서 멤버만 바꿔도 상위 3이 바뀌나
            src = set(c3) != set(a3)     # 연구 멤버 그대로 자료원만 바꿔도 바뀌나
            cause = ("멤버+자료원" if memb and src else "멤버 경계" if memb else "자료원(S2 근접 순위 뒤바뀜)" if src
                     else "결합(각각 단독으론 안 바뀜)")
        gap34 = A_full[2]["s2"] - A_full[3]["s2"] if len(A_full) > 3 else None
        drk = {r["ticker"]: k for k, r in enumerate(D_full, 1)}
        ark = {r["ticker"]: k for k, r in enumerate(A_full, 1)}
        crk = {r["ticker"]: k for k, r in enumerate(C_full, 1)}

        rets = {t: price_ret(t, e) for t in d3}
        held = [v for v in rets.values() if v is not None]
        rd = float(np.mean(held)) if held else 0.0
        a3rows = A[(A["rank"] <= 3) & A.held]
        ra = float(a3rows.ret.mean()) if len(a3rows) else 0.0
        for t in a3:   # 엔진 가격 = picks ret 확인
            pr = A.loc[A.ticker == t, "ret"].iloc[0]
            v = price_ret(t, e)
            assert (v is None and not np.isfinite(pr)) or abs(v - pr) < 1e-12, (d, t, v, pr)
        out_top10 = [t for t in d3 if t not in A_top]
        k3.append({"entry": entry, "desk": rd, "research": ra})
        days_out.append({
            "decision": d, "entry": entry,
            "members": {"desk_n": len(dset), "research_n": len(rset), "same": not mem_mis,
                        "desk_only": [why(t) for t in only_d], "research_only": [why(t) for t in only_r]},
            "top3": {"research_A": a3, "desk_D": d3, "same_set": not t3_mis, "same_order": d3 == a3,
                     "yahoo_desk_members_B": b3, "alpaca_research_members_C": c3, "cause": cause,
                     "desk_top3_outside_research_top10": out_top10,
                     "research_s2": [round(r["s2"], 6) for r in A_full[:5]],
                     "desk_s2": [round(r["s2"], 6) for r in D_full[:5]],
                     "research_s2_gap_3v4": None if gap34 is None else round(gap34, 6),
                     "desk_rank_of_research_top3": {t: drk.get(t) for t in a3},
                     "research_rank_of_desk_top3": {t: ark.get(t) for t in d3},
                     "C_rank_of_research_top3": {t: crk.get(t) for t in a3}},
            "s2": {"n_common": len(common), "max_abs_diff_D_vs_A": None if mx is None else round(abs(diffs[mx]), 6),
                   "max_ticker": mx,
                   "median_abs_diff_D_vs_A": round(float(np.median(np.abs(list(diffs.values())))), 6) if diffs else None,
                   "max_abs_diff_C_vs_A_same_members": round(float(max(np.abs(list(cs.values())))), 6) if cs else None,
                   "desk_n_signals": Dr["n_signals"], "desk_missing": Dr["missing"],
                   "research_n_valid": len(A_full)},
            "k3": {"desk_ret": round(rd, 6), "research_ret": round(ra, 6),
                   "desk_rets": {t: None if v is None else round(v, 6) for t, v in rets.items()}},
        })
        print(d, "멤버", "같음" if not mem_mis else f"+{len(only_d)}/-{len(only_r)}", "상위3", a3, d3, cause, flush=True)

    kd = pd.DataFrame(k3).set_index("entry")
    cum_d = float((1 + kd.desk).prod() - 1)
    cum_r = float((1 + kd.research).prod() - 1)
    n = len(decisions)
    causes = pd.Series([x["top3"]["cause"] for x in days_out if x["top3"]["cause"]], dtype=object)
    summary = {
        "n_dates": n, "window_entry": [ENTRY_A, ENTRY_B], "listed_n": len(listed),
        "member_set_mismatch_days": int(n_mem_mis), "top3_set_mismatch_days": int(n_top3_mis),
        "top3_order_mismatch_days": int(sum(not x["top3"]["same_order"] for x in days_out)),
        "member_mismatch_tickers_total": int(sum(len(x["members"]["desk_only"]) for x in days_out)),
        "top3_mismatch_causes": {str(k): int(v) for k, v in causes.value_counts().items()},
        "days_desk_top3_outside_research_top10": [x["decision"] for x in days_out
                                                   if x["top3"]["desk_top3_outside_research_top10"]],
        "max_abs_s2_diff_common": {"value": round(abs(max_s2[0]), 6), "ticker": max_s2[1], "decision": max_s2[2]},
        "median_of_daily_median_abs_s2_diff": round(float(np.median([x["s2"]["median_abs_diff_D_vs_A"]
                                                                     for x in days_out])), 6),
        "k3_cum_pct": {"desk_path_research_prices": round(cum_d * 100, 2), "research": round(cum_r * 100, 2),
                       "diff_pp": round((cum_d - cum_r) * 100, 2)},
        "elapsed_s": round(time.time() - t0),
        "sources": {"desk": "Alpaca SIP 일봉(raw)·5분봉(split) — desk.semi_accel fetch_daily·fetch_bars",
                    "research": "Yahoo 60분봉 + Alpaca 일봉 캐시(engine.from_yahoo·member_fns)"},
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "days": days_out}, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
