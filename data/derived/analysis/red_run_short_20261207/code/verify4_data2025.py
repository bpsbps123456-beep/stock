"""2025 하락장 확인 검증 4: 자료 무결성과 2025 호가(2026-12-07). engine·bear25 는 고치지 않는다.

(1) integrity  10종목 2025a 5분봉의 시간대별 월별 봉 수, 빠진 날, 중복, OHLC 이상, 04:00 ET 첫 SIP 봉 고저 폭(2026과 비교)
(2) yf         SOXS·SOXL·SOXX·SQQQ 정규장 마지막 5분봉 종가 vs yfinance 일봉 종가(auto_adjust=False, 분할 반영)
(3) quotes     Alpaca 과거 호가로 SOXS·SQQQ 2025-01~05 반 호가(costs_measure.py 와 같은 시각·방법)
(4) impact     2025 실측 반 호가로 고정 규칙(bear25.frozen_rules)을 다시 돌린 성과와 근사(거래당 반 호가 차이)
결과: ../bear25/verify4_data2025.json, verify4_data2025_*.csv, verify4_costs_2025.json(+_samples.csv)
사용: py verify4_data2025.py [integrity|yf|quotes|impact]   (키는 alpaca_sip/fetch_alpaca.keys() — 출력·저장 안 함)
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time

import numpy as np
import pandas as pd

import engine as E

OUT = E.ROOT / "bear25"
SYMS10 = ("SOXL", "SOXS", "SOXX", "SMH", "QQQ", "SQQQ", "SPY", "IBIT", "SBIT", "BITX")
JSON_OUT = OUT / "verify4_data2025.json"


def _save(key, val):
    cur = json.loads(JSON_OUT.read_text(encoding="utf-8")) if JSON_OUT.exists() else {}
    cur[key] = val
    JSON_OUT.write_text(json.dumps(cur, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def _phase(d):
    """원자료 행에 세션 번호·시간대·벽시계 분을 붙인다(engine.base5 와 같은 정의, 04:00 보정 전)."""
    days, opens, closes, _ = E.calendar()
    t = pd.DatetimeIndex(d["start"]).as_unit("ns")
    tn = t.asi8
    loc = t.tz_convert(E.ET)
    wall = (loc.hour * 60 + loc.minute).to_numpy(np.int64)
    key = (loc + pd.Timedelta(hours=4)).normalize().tz_localize(None).values.astype("datetime64[D]")
    sd = np.searchsorted(days, key).astype(np.int64)
    sdc = np.clip(sd, 0, len(days) - 1)
    own = days[sdc] == key
    ph = np.full(len(tn), "overnight", object)
    ph[(tn >= opens[sdc]) & (tn < closes[sdc])] = "regular"
    ph[(wall >= 240) & (wall < 1200) & (tn < opens[sdc])] = "pre"
    ph[(tn >= closes[sdc]) & (wall < 1200) & (wall >= 240)] = "after"
    ph[~own] = "no_session"
    return d.assign(tn=tn, wall=wall, sd=sd, ph=ph, day=days[sdc].astype(str), early=(closes[sdc] - opens[sdc]) < 6 * E.NS_HOUR)


def integrity():
    sip = pd.read_parquet(E.CACHE / "sip_5Min_2025a.parquet").assign(src="sip")
    boats = pd.read_parquet(E.CACHE / "boats_5Min_2025a.parquet").assign(src="boats")
    sip26 = pd.read_parquet(E.CACHE / "sip_5Min.parquet").assign(src="sip")
    boats26 = pd.read_parquet(E.CACHE / "boats_5Min.parquet").assign(src="boats")
    res = {}
    # 중복
    res["dup_within_sip"] = int(sip.duplicated(["symbol", "start"]).sum())
    res["dup_within_boats"] = int(boats.duplicated(["symbol", "start"]).sum())
    both = sip.merge(boats, on=["symbol", "start"], suffixes=("_s", "_b"))
    res["overlap_sip_boats_rows"] = int(len(both))
    d = _phase(pd.concat([sip, boats], ignore_index=True))
    res["src_phase_mismatch"] = {"sip_in_overnight": int(((d.src == "sip") & (d.ph == "overnight")).sum()),
                                 "boats_outside_overnight": int(((d.src == "boats") & d.ph.isin(["pre", "regular", "after"])).sum()),
                                 "no_session_rows": d[d.ph == "no_session"].groupby("symbol").size().to_dict()}
    # 시간대별 월별 봉 수
    d["month"] = d.day.str[:7]
    d.loc[d.ph == "no_session", "month"] = pd.DatetimeIndex(d.loc[d.ph == "no_session", "start"]).tz_convert(E.ET).strftime("%Y-%m")
    cnt = d.groupby(["symbol", "ph", "month"]).size().unstack("month").fillna(0).astype(int)
    cnt.to_csv(OUT / "verify4_data2025_counts.csv", encoding="utf-8-sig")
    # 빠진 날·짧은 날(정규장): 거래일 2024-11-01~2025-05-30
    days = E.calendar()[0].astype(str)
    sess = [x for x in days if "2024-11-01" <= x <= "2025-05-30"]
    miss_rows = []
    per = {}
    for s in SYMS10:
        g = d[d.symbol == s]
        per[s] = {}
        for ph in ("overnight", "pre", "regular", "after"):
            c = g[g.ph == ph].groupby("day").size().reindex(sess, fill_value=0)
            if ph == "regular":
                early = set(g[g.early].day)
                exp = pd.Series([42 if x in early else 78 for x in sess], index=sess)
            else:
                exp = pd.Series({"overnight": 96, "pre": 66, "after": 48}[ph], index=sess)
            zero = c[c == 0].index.tolist()
            low = c[(c > 0) & (c < 0.5 * exp)].index.tolist()
            per[s][ph] = {"sessions": len(sess), "zero_days": len(zero), "under_half_days": len(low),
                          "median_bars": float(c.median()), "fill_vs_full": float(c.sum() / exp.sum())}
            for x in zero:
                miss_rows.append(dict(symbol=s, phase=ph, day=x, bars=0))
            for x in low:
                miss_rows.append(dict(symbol=s, phase=ph, day=x, bars=int(c[x])))
    pd.DataFrame(miss_rows).to_csv(OUT / "verify4_data2025_missing.csv", index=False, encoding="utf-8-sig")
    res["coverage"] = per
    # 빈 정규 세션이 공통(휴장 오분류)인지
    reg0 = pd.DataFrame(miss_rows)
    reg0 = reg0[(reg0.phase == "regular") & (reg0.bars == 0)] if len(reg0) else reg0
    res["regular_zero_days"] = reg0.groupby("day").symbol.apply(list).to_dict() if len(reg0) else {}
    # OHLC 이상
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    bad = dict(nonpos=(np.minimum.reduce([o, h, l, c]) <= 0), h_lt_oc=(h < np.maximum(o, c) - 1e-9),
               l_gt_oc=(l > np.minimum(o, c) + 1e-9), h_lt_l=(h < l), vol0=(d.volume.to_numpy() <= 0),
               nan=np.isnan(np.c_[o, h, l, c]).any(1))
    res["ohlc_bad"] = {k: int(v.sum()) for k, v in bad.items()}
    # 봉 사이 점프(같은 종목, 시간순, 세션 안): |시가/직전 종가−1|
    d = d.sort_values(["symbol", "tn"]).reset_index(drop=True)
    prevc = d.groupby("symbol").close.shift()
    gap = (d.open / prevc - 1).abs()
    rng = (d.high - d.low) / d.close
    jumps = d.assign(gap=gap, rng=rng)
    big = jumps[(jumps.gap > 0.05) | (jumps.rng > 0.08)]
    big[["symbol", "start", "ph", "src", "open", "high", "low", "close", "volume", "trades", "gap", "rng"]].to_csv(
        OUT / "verify4_data2025_jumps.csv", index=False, encoding="utf-8-sig")
    res["jumps_gap5_or_range8"] = big.groupby(["symbol", "ph"]).size().unstack(fill_value=0).to_dict("index")
    # 04:00 첫 SIP 봉 고저 폭 비율(2025a vs 2026)
    def first_bar(dd, label):
        dd = _phase(dd)
        dd = dd[dd.ph == "pre"].assign(rng=lambda x: (x.high - x.low) / x.close)
        out = {}
        for s in SYMS10:
            g = dd[dd.symbol == s]
            a = g[g.wall == 240].rng
            b = g[(g.wall > 240) & (g.wall < 570)].rng
            if len(a) and len(b):
                out[s] = {"n04": int(len(a)), "rng04_med_bp": round(float(a.median()) * 1e4, 1),
                          "rng_other_pre_med_bp": round(float(b.median()) * 1e4, 1), "ratio": round(float(a.median() / b.median()), 2),
                          "vol04_share_of_pre": round(float(g[g.wall == 240].volume.sum() / g.volume.sum()), 3)}
        return out
    res["first_0400_bar"] = {"2025a": first_bar(sip, "2025a"),
                             "2026": first_bar(sip26[sip26.start >= "2026-01-01"], "2026")}
    # 04:00 봉이 03:55 BOATS 종가와 얼마나 떨어지나(2025a)
    d2 = jumps[jumps.symbol.isin(["SOXL", "SOXS", "SQQQ", "QQQ"])]
    k = d2.wall == 240
    res["open0400_vs_boats0355_close_absgap_med_bp"] = (d2[k].groupby("symbol").gap.median() * 1e4).round(1).to_dict()
    # 2025a ↔ 2025-06~ 이음매(분할 조정 일관성): 5/30 정규 마지막 종가 vs 6/2 정규 첫 시가
    seam = {}
    a = _phase(sip[sip.start >= "2025-05-30"])
    b = _phase(sip26[sip26.start < "2025-06-03"])
    for s in SYMS10:
        x = a[(a.symbol == s) & (a.ph == "regular")].sort_values("tn")
        y = b[(b.symbol == s) & (b.ph == "regular")].sort_values("tn")
        if len(x) and len(y):
            seam[s] = {"close_0530": float(x.close.iloc[-1]), "open_0602": float(y.open.iloc[0]),
                       "ratio": round(float(y.open.iloc[0] / x.close.iloc[-1]), 4)}
    res["seam_2025a_to_main"] = seam
    _save("integrity", res)
    print(json.dumps({k: v for k, v in res.items() if k not in ("coverage",)}, ensure_ascii=False, indent=1, default=float)[:6000])
    print(cnt.loc[["SOXS", "SOXL", "SQQQ", "SOXX"]].to_string())
    print(pd.DataFrame({s: {ph: (v["zero_days"], v["under_half_days"], round(v["fill_vs_full"], 3)) for ph, v in per[s].items()} for s in SYMS10}).T.to_string())


def yf_check():
    import yfinance as yf
    syms = ["SOXS", "SOXL", "SOXX", "SQQQ"]
    x = yf.download(syms, start="2024-12-20", end="2025-06-10", auto_adjust=False, progress=False, group_by="column")["Close"]
    x.index = pd.to_datetime(x.index).strftime("%Y-%m-%d")
    raw = pd.concat([pd.read_parquet(E.CACHE / "sip_5Min_2025a.parquet"),
                     (lambda q: q[q.start < pd.Timestamp('2025-06-10', tz='UTC')])(pd.read_parquet(E.CACHE / "sip_5Min.parquet"))], ignore_index=True)
    d = _phase(raw)
    d = d[d.ph == "regular"].sort_values("tn")
    last = d.groupby(["symbol", "day"]).agg(close=("close", "last"), wall=("wall", "last"))
    rows, res = [], {}
    for s in syms:
        lc = last.loc[s]
        j = lc.join(x[s].rename("yf"), how="inner")
        j = j[j.index >= "2025-01-02"]
        j["ratio"] = j.close / j.yf
        j["err_bp"] = (j.ratio - 1) * 1e4
        j["last_wall_ok"] = j.wall.isin([955, 775])
        rows.append(j.assign(symbol=s))
        res[s] = {"days": int(len(j)), "ratio_median": round(float(j.ratio.median()), 5),
                  "abs_err_median_bp": round(float(j.err_bp.abs().median()), 2),
                  "abs_err_max_bp": round(float(j.err_bp.abs().max()), 1), "max_day": str(j.err_bp.abs().idxmax()),
                  "days_over_50bp": int((j.err_bp.abs() > 50).sum()), "last_bar_not_1555": int((~j.last_wall_ok).sum()),
                  "ratio_min": round(float(j.ratio.min()), 4), "ratio_max": round(float(j.ratio.max()), 4)}
    pd.concat(rows).to_csv(OUT / "verify4_data2025_yf.csv", encoding="utf-8-sig")
    # bear25.hold 가 쓰는 daily_yf.parquet 도 같은 분할 기준인지
    c = pd.read_parquet(E.CACHE / "daily_yf.parquet")
    c.index = pd.to_datetime(pd.Index(c.index).astype(str)).strftime("%Y-%m-%d")
    for s in syms:
        if s in c:
            j = pd.concat([c[s].rename("cache"), x[s].rename("yf")], axis=1).dropna()
            j = j[(j.index >= "2025-01-02") & (j.index <= "2025-06-02")]
            res[s]["daily_yf_cache_vs_now_ratio_med"] = round(float((j.cache / j.yf).median()), 5) if len(j) else None
            res[s]["daily_yf_cache_days"] = int(len(j))
    _save("yf_close_check", res)
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- (3) 호가
URL = "https://data.alpaca.markets/v2/stocks/{sym}/quotes"
QSYMS = ("SOXS", "SQQQ")
TIMES = ([("overnight", h, True) for h in ("20:30", "22:00", "23:30")] +
         [("overnight", h, False) for h in ("01:00", "02:30", "03:30")] +
         [("pre", h, False) for h in ("04:30", "06:00", "07:30", "08:45", "09:15")] +
         [("regular", h, False) for h in ("09:45", "11:00", "12:30", "14:00", "15:30", "15:55")] +
         [("after", h, False) for h in ("16:10", "17:00", "18:00", "19:00", "19:40")])


def _sample_days():
    import exchange_calendars as xcals
    cal = xcals.get_calendar("XNYS", start="2024-12-01", end="2025-06-30")
    sess = cal.sessions.tz_localize(None) if cal.sessions.tz is not None else cal.sessions
    out = []
    for m in range(1, 6):
        for dd in (5, 15, 25):
            out.append(sess[sess.searchsorted(pd.Timestamp(2025, m, dd))])
    out = sorted(set(out))
    # 야간: 세션일 d 의 야간 = 직전 거래일 밤(월요일이면 일요일 밤). costs_measure 와 같게 달력 전날로 잡되 토요일이면 일요일로
    prev = {}
    for dday in out:
        p = dday - pd.Timedelta(days=1)
        if p.weekday() == 5:
            p = p + pd.Timedelta(days=1)
        prev[dday] = p
    return out, prev


def _fetch(head, pace, sym, feed, T):
    import requests
    p = {"start": T.tz_convert("UTC").isoformat(), "end": (T + pd.Timedelta(seconds=60)).tz_convert("UTC").isoformat(),
         "limit": 1000, "feed": feed}
    for attempt in range(8):
        pace.wait()
        try:
            r = requests.get(URL.format(sym=sym), headers=head, params=p, timeout=60)
        except requests.exceptions.RequestException:
            time.sleep(3 + 3 * attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        if r.status_code >= 400:
            return None, r.status_code
        return r.json().get("quotes") or [], 200
    return None, -1


def _job(args):
    head, pace, sym, day, prevday, phase, hm, night = args
    T = pd.Timestamp(f"{(prevday if night else day).date()} {hm}", tz=E.ET)
    feed = "boats" if phase == "overnight" else "sip"
    q, st = _fetch(head, pace, sym, feed, T)
    q = q or []
    bid = np.array([x.get("bp", 0) for x in q], float)
    ask = np.array([x.get("ap", 0) for x in q], float)
    ok = (bid > 0) & (ask > bid)
    hs = (ask[ok] - bid[ok]) / 2 / ((ask[ok] + bid[ok]) / 2)
    return {"sym": sym, "day": str(day.date()), "phase": phase, "time": hm, "feed": feed, "http": st,
            "n_quotes": len(q), "n_ok": int(ok.sum()), "hs_median": float(np.median(hs)) if len(hs) else np.nan,
            "hs_first": float(hs[0]) if len(hs) else np.nan, "mid": float(np.median((ask[ok] + bid[ok]) / 2)) if len(hs) else np.nan}


def quotes():
    sys.path.insert(0, str(E.ROOT.parent / "alpaca_sip"))
    from fetch_alpaca import Pace, keys
    head, pace = keys(), Pace(3.0)
    days, prev = _sample_days()
    jobs = [(head, pace, s, dd, prev[dd], ph, hm, night) for s in QSYMS for dd in days for ph, hm, night in TIMES]
    print(f"{len(days)}일 × {len(TIMES)}시각 × {len(QSYMS)}종목 = {len(jobs)} 요청", flush=True)
    with ThreadPoolExecutor(6) as ex:
        rows = list(ex.map(_job, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "verify4_costs_2025_samples.csv", index=False, encoding="utf-8-sig")
    c26 = json.loads((E.RESULTS / "costs.json").read_text(encoding="utf-8"))
    half, monthly, detail = {}, {}, {}
    for s in QSYMS:
        half[s], monthly[s], detail[s] = {}, {}, {}
        for ph in E.PHASES:
            g = df[(df.sym == s) & (df.phase == ph)]
            v = g.hs_median.dropna()
            half[s][ph] = round(float(v.median()), 6) if len(v) else None
            monthly[s][ph] = {k: round(float(x), 6) for k, x in g.assign(m=g.day.str[:7]).groupby("m").hs_median.median().dropna().items()}
            m26 = c26["monthly"].get(s, {}).get(ph, {})
            m26_15 = [m26[k] for k in ("2026-01", "2026-02", "2026-03", "2026-04", "2026-05") if k in m26]
            detail[s][ph] = {"points": int(len(g)), "with_quotes": int(len(v)), "http_errors": int((g.http != 200).sum()),
                             "p25": float(v.quantile(.25)) if len(v) else None, "p75": float(v.quantile(.75)) if len(v) else None,
                             "first_quote_median": float(g.hs_first.dropna().median()) if len(v) else None,
                             "y2026_overall_median": c26["half_spread"][s][ph],
                             "ratio_2025_to_2026": round(half[s][ph] / c26["half_spread"][s][ph], 2) if half[s][ph] else None,
                             "y2026_jan_may_monthly_median": round(float(np.median(m26_15)), 6) if m26_15 else None,
                             "by_time": {k: round(float(x), 6) for k, x in g.groupby("time").hs_median.median().dropna().items()}}
    out = {"half_spread": half, "monthly": monthly, "detail": detail,
           "method": "costs_measure.py 와 같다(야간 boats·나머지 sip, 각 시각 [T,T+60s) 호가 (ask-bid)/2/mid 중앙값 → 시간대 중앙값). "
                     "표본 2025-01~05 매달 5·15·25일 무렵 거래일 3일 = 15일 × 25시각 × 2종목.",
           "days": [str(x.date()) for x in days], "measured": pd.Timestamp.now(tz=E.ET).isoformat()}
    (OUT / "verify4_costs_2025.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"half_spread": half, "monthly": monthly}, indent=1))
    print(json.dumps({s: {ph: (v["with_quotes"], v["points"], v["ratio_2025_to_2026"]) for ph, v in detail[s].items()} for s in QSYMS}))


# ---------------------------------------------------------------- (4) 성과 영향
def impact():
    import bear25 as B
    c25 = json.loads((OUT / "verify4_costs_2025.json").read_text(encoding="utf-8"))
    c26 = json.loads((E.RESULTS / "costs.json").read_text(encoding="utf-8"))
    rules = B.frozen_rules()
    # (a) 기존 비용(2026 전체 중앙값; 2025 달은 월값 없음 → 전체 중앙값) 그대로
    B.era()
    base = {c["name"]: B.run_rule(c) for c in rules}
    # (b) 근사: 거래당 (진입 시간대 + 청산 시간대) 반 호가 차이(2025 월 실측 − 2026 중앙값). 청산 시간대는 청산 시각 직전 시간대.
    import scan as S
    import h2_gates as H
    approx = {}
    for c in rules:
        ev, R, XT = S.load(H.base_of(c))
        si = E.EXIT_NAMES.index(c["exit"])
        m = (ev.k.to_numpy() == int(c["k"])) & H.mask_of(c, ev)
        exe = E.PAIRS[c["pair"]][1]
        approx[c["name"]] = {}
        for w in B.WINS:
            tr = base[c["name"]][w]["_trades"]
            if not len(tr):
                approx[c["name"]][w] = None
                continue
            # 거래별 청산 시각: run_rule 이 고른 행과 같은 순서로 다시 찾는다
            sub = ev[m].reset_index(drop=True)
            key = dict(zip(zip(sub.t_entry.to_numpy(), sub.t_sig.to_numpy()), XT[m, si]))
            xt = np.array([key[(a, b)] for a, b in zip(tr.t_entry.to_numpy(), tr.t_sig.to_numpy())])
            ph_x = E.phase_of_time(xt)
            mon = E.month_of(tr.sd_entry.to_numpy())
            def hs25(ph, mm):
                return c25["monthly"][exe][E.PHASES[ph]].get(mm, c25["half_spread"][exe][E.PHASES[ph]])
            d_in = np.array([hs25(p, mm) - c26["half_spread"][exe][E.PHASES[p]] for p, mm in zip(tr.ph_entry.to_numpy(), mon)])
            d_out = np.array([hs25(p, mm) - c26["half_spread"][exe][E.PHASES[p]] for p, mm in zip(ph_x, mon)])
            dd = d_in + d_out
            r_adj = (1 + tr.ret.to_numpy()) * (1 - dd) - 1
            approx[c["name"]][w] = {"n": int(len(tr)), "extra_cost_mean_bp": round(float(dd.mean()) * 1e4, 1),
                                    "cum_before": float(np.prod(1 + tr.ret.to_numpy()) - 1),
                                    "cum_after_approx": float(np.prod(1 + r_adj) - 1),
                                    "entry_phase_mix": {E.PHASES[k]: int(v) for k, v in pd.Series(tr.ph_entry.to_numpy()).value_counts().items()},
                                    "exit_phase_mix": {E.PHASES[k]: int(v) for k, v in pd.Series(ph_x).value_counts().items()}}
    # (c) 정확 재실행: engine 비용 함수를 이 프로세스에서만 2025 실측으로 바꿔 다시 시뮬레이션(목표가=지정가 무비용 등 엔진 규칙 그대로)
    E.load_costs = lambda: {**json.loads((E.RESULTS / "costs.json").read_text(encoding="utf-8"))["half_spread"], **c25["half_spread"]}
    E.load_monthly_costs = lambda: {s: c25["monthly"][s] for s in c25["monthly"]}
    B.era()
    rerun = {c["name"]: B.run_rule(c) for c in rules}
    rows = []
    for c in rules:
        n = c["name"]
        for w in B.WINS:
            a, b = base[n][w], rerun[n][w]
            ap = approx[n][w] or {}
            rows.append(dict(rule=n, window=w, n=a["n"], cum_2026cost=a["compound"], cum_2025cost=b["compound"],
                             n_2025cost=b["n"], delta_pp=(b["compound"] - a["compound"]) * 100 if a["n"] else np.nan,
                             mean_ret_2026cost=a["mean"], mean_ret_2025cost=b["mean"],
                             approx_extra_cost_bp=ap.get("extra_cost_mean_bp"), cum_approx=ap.get("cum_after_approx")))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "verify4_data2025_impact.csv", index=False, encoding="utf-8-sig")
    _save("impact", {"rows": df.to_dict("records"), "approx": approx})
    print(df.round(4).to_string())


# ---------------------------------------------------------------- (5) 체결 현실성: 진입 봉 거래대금·지연(분할 무관한 달러 거래대금)
def liquidity():
    trades = pd.read_csv(OUT / "rules_trades.csv")
    res = {}
    for era_name, lo, hi in (("2025a", "2025-01-23", "2025-04-08"), (None, "2026-01-02", "2026-12-04")):
        E.set_era(era_name)
        res[era_name or "2026"] = {}
        for s in ("SOXS", "SQQQ"):
            b = E.base5(s)
            days = E.calendar()[0].astype(str)
            dd = days[np.clip(b["sd"], 0, len(days) - 1)]
            w = (dd >= lo) & (dd <= hi)
            dv = b["c"] * b["v"]
            res[era_name or "2026"][s] = {E.PHASES[p]: {"bars_per_session": round(float((w & (b["ph"] == p)).sum() / len(set(dd[w]))), 1),
                                                        "median_dollar_vol_per_bar": round(float(np.median(dv[w & (b["ph"] == p)])), 0)}
                                          for p in range(4)}
    # 고정 규칙 bear25 거래의 진입 지연(신호→체결)과 진입 봉 달러 거래대금
    E.set_era("2025a")
    rows = []
    for (rule, win), g in trades.groupby(["rule", "window"]):
        if win != "bear25":
            continue
        exe = "SQQQ" if rule == "P1" else "SOXS"
        b = E.base5(exe)
        j = np.searchsorted(b["t"], g.t_entry.to_numpy())
        dv = b["c"][j] * b["v"][j]
        rows.append(dict(rule=rule, n=len(g), overnight_entries=int((g.ph_entry == 0).sum()),
                         entry_bar_dollar_vol_median=float(np.median(dv)),
                         overnight_entry_dollar_vol_median=float(np.median(dv[g.ph_entry.to_numpy() == 0])) if (g.ph_entry == 0).any() else None))
    res["bear25_entries"] = rows
    _save("liquidity", res)
    print(json.dumps(res, indent=1, default=float))


# ---------------------------------------------------------------- (6) 종가 근사 편향: 정규장 종가 청산을 yfinance 공식 종가로 바꾸면
def closebias():
    import bear25 as B
    import scan as S
    import h2_gates as H
    y = pd.read_csv(OUT / "verify4_data2025_yf.csv")
    y = y[y.symbol.isin(["SOXS", "SQQQ"])]
    fac = {(r.symbol, r.day): r.yf / r.close for r in y.itertuples()}
    B.era()
    days, _, closes, _ = E.calendar()
    close_day = dict(zip(closes, days.astype(str)))
    rows = []
    for c in B.frozen_rules():
        q = B.run_rule(c)
        ev, R, XT = S.load(H.base_of(c))
        si = E.EXIT_NAMES.index(c["exit"])
        m = (ev.k.to_numpy() == int(c["k"])) & H.mask_of(c, ev)
        sub = ev[m].reset_index(drop=True)
        key = dict(zip(zip(sub.t_entry.to_numpy(), sub.t_sig.to_numpy()), XT[m, si]))
        exe = E.PAIRS[c["pair"]][1]
        for w in B.WINS:
            tr = q[w]["_trades"]
            if not len(tr):
                continue
            xt = np.array([key[(a, b)] for a, b in zip(tr.t_entry.to_numpy(), tr.t_sig.to_numpy())])
            f = np.array([fac.get((exe, close_day.get(x)), 1.0) if x in close_day else 1.0 for x in xt])
            r2 = (1 + tr.ret.to_numpy()) * f - 1
            at = np.array([x in close_day for x in xt])
            rows.append(dict(rule=c["name"], window=w, n=len(tr), at_close_exits=int(at.sum()),
                             mean_close_bias_bp=round(float((1 / f[at] - 1).mean() * 1e4), 1) if at.any() else None,
                             cum_engine=float(np.prod(1 + tr.ret.to_numpy()) - 1), cum_official_close=float(np.prod(1 + r2) - 1)))
    df = pd.DataFrame(rows)
    df["delta_pp"] = (df.cum_official_close - df.cum_engine) * 100
    df.to_csv(OUT / "verify4_data2025_closebias.csv", index=False, encoding="utf-8-sig")
    _save("closebias", df.to_dict("records"))
    print(df.round(4).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "integrity"
    {"integrity": integrity, "yf": yf_check, "quotes": quotes, "impact": impact, "liquidity": liquidity,
     "closebias": closebias}[what]()
