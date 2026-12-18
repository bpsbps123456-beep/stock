"""프리장 진입 시각 비교 — 독립 재구현(BRIEF.md·원자료·picks CSV만 사용).

실행: py data/derived/analysis/semi_rs_20261218/premkt/code/indep/run.py
결과: premkt/results/indep/daily_2026.csv, daily_2025.csv, notes.json
비용 본값 0%. 스프레드는 notes.json 민감도 칸에만.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]                      # semi_rs_20261218
ROOT = BASE.parents[3]                      # 저장소 루트
OUT = BASE / "premkt" / "results" / "indep"
sys.path.insert(0, str(BASE / "code"))
sys.path.insert(0, str(ROOT))
from universe import universe  # noqa: E402
from gbrc import manifest  # noqa: E402

TZ = "America/New_York"
EARLY = {"2026-11-27", "2025-07-03", "2025-11-28", "2025-12-24"}
PRE = ["P04", "P05", "P06", "P07", "P08", "P09"]
TIMINGS = ["A0", "A1"] + PRE + ["O", "M10"]
EXITS = ["X1", "X2"]
YEARS = {
    2026: dict(cache=BASE / "cache" / "sip5m", picks=BASE / "accel2/results/indep/picks_2026.csv",
               ref=BASE / "accel2/results/indep/returns_2026.parquet",
               manifest=BASE / "inputs_manifest.json", e0="2026-05-08", e1="2026-12-16"),
    2025: dict(cache=BASE / "cache" / "sip5m_2025", picks=BASE / "accel2/results/indep/picks_2025.csv",
               ref=BASE / "accel2/results/indep/returns_2025.parquet",
               manifest=BASE / "accel2" / "inputs_manifest_2025.json", e0="2025-03-10", e1="2025-12-30"),
}
ANOM = 0.15
SPREADS = [0.001, 0.0025, 0.005]


def a1_start_min(d: str) -> int:
    """d일(ET)의 한국 08:00 = EST 18:00, EDT 19:00."""
    off = pd.Timestamp(f"{d} 18:00", tz=TZ).utcoffset()
    return 18 * 60 if off == pd.Timedelta(hours=-5) else 19 * 60


def sessions(cache: Path) -> list[str]:
    b = pd.read_parquet(cache / "SPY.parquet")
    m = b.index.hour * 60 + b.index.minute
    reg = b[(m >= 570) & (m < 960)]
    return sorted(set(reg.index.strftime("%Y-%m-%d")))


def raw_prices(path: Path, sess: list[str]) -> pd.DataFrame:
    """종목 하나의 날짜별 원 가격(대체 전): C(정규장 종가), AH(그날 애프터 한국 08시 창), P04..P09, O, M10 + 창 거래대금."""
    b = pd.read_parquet(path)
    d = pd.DataFrame({"date": b.index.strftime("%Y-%m-%d"), "m": b.index.hour * 60 + b.index.minute,
                      "o": b["Open"].values, "c": b["Close"].values, "v": b["Volume"].values.astype(float),
                      "vw": b["VWAP"].values})
    d["vw"] = d["vw"].where(d["vw"].notna(), d["c"])
    rows = {}
    sset = set(sess)
    for date, g in d.groupby("date", sort=True):
        r = {}
        endm = 780 if date in EARLY else 960
        reg = g[(g.m >= 570) & (g.m < endm)]
        if date in sset and len(reg):
            r["C"] = reg["c"].iloc[-1]
            first = reg[reg.m < 600]
            if len(first):
                at = first[first.m == 570]
                r["O"] = at["o"].iloc[0] if len(at) else first["o"].iloc[0]
                at = first[first.m == 595]
                r["M10"] = at["c"].iloc[0] if len(at) else first["c"].iloc[-1]

        def win(h0):
            w = g[(g.m >= h0) & (g.m < h0 + 30) & (g.v > 0)]
            if not len(w):
                return np.nan, np.nan
            dv = float((w.vw * w.v).sum())
            return dv / float(w.v.sum()), dv
        for h in range(4, 10):
            r[f"P{h:02d}"], r[f"DV_P{h:02d}"] = win(h * 60)
        r["AH"], r["DV_AH"] = win(a1_start_min(date))
        rows[date] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def build_panels(cache: Path, tickers: list[str], sess: list[str]):
    raw = {}
    for t in tickers:
        p = cache / f"{t}.parquet"
        if p.exists():
            raw[t] = raw_prices(p, sess)
    return raw


def get(raw: pd.DataFrame, date: str, col: str):
    try:
        v = raw.at[date, col]
    except KeyError:
        return np.nan
    return v if pd.notna(v) else np.nan


def chain(raw, date_ah, date_pre, start):
    """대체 사슬 A1(date_ah 애프터) → P04..P09(date_pre) → O(date_pre). start in {'A1','P04',...,'P09'}.
    돌려주는 값: (가격, 실제 쓴 칸)."""
    seq = (["A1"] if start == "A1" else []) + PRE[PRE.index(start) if start != "A1" else 0:] + ["O"]
    for s in seq:
        v = get(raw, date_ah, "AH") if s == "A1" else get(raw, date_pre, s)
        if np.isfinite(v):
            return v, s
    return np.nan, None


def prices(raw, t, e, x, timing):
    """(진입가, 진입칸, X1 매도가, X2 매도가, X2칸)."""
    o_x = get(raw, x, "O")
    if timing == "A0":
        return get(raw, t, "C"), "A0", o_x, get(raw, e, "C"), "C"
    if timing in ("O", "M10"):
        return get(raw, e, timing), timing, o_x, get(raw, x, timing), timing
    en, es = chain(raw, t, e, timing)
    ex, xs = chain(raw, e, x, timing)
    return en, es, o_x, ex, xs


def run_year(year: int, cfg: dict, notes: dict):
    m = manifest.verify(cfg["manifest"])                       # 다르면 ManifestMismatch로 멈춘다
    sess = sessions(cfg["cache"])
    nxt = {s: sess[i + 1] for i, s in enumerate(sess[:-1])}
    uni = sorted(universe())
    raw = build_panels(cfg["cache"], uni, sess)
    absent = [t for t in uni if t not in raw]
    picks = pd.read_csv(cfg["picks"], dtype={"decision_date": str, "entry_date": str})
    picks = picks[picks["held"] == True]  # noqa: E712
    picks = picks[(picks.entry_date >= cfg["e0"]) & (picks.entry_date <= cfg["e1"])]

    cols, ewcols = {}, {}
    fb = {k: {"n": 0, "fallback": 0, "used": {}} for k in TIMINGS}
    fbx2 = {k: {"n": 0, "fallback": 0} for k in ["A1"] + PRE}
    fb_ew = {k: {"n": 0, "fallback": 0} for k in ["A1"] + PRE}
    dv = {k: [] for k in ["A1"] + PRE}
    anomalies = []
    seg_rows = []
    ew_n = {}
    entry_days = sorted(picks.entry_date.unique())
    for e in entry_days:
        g = picks[picks.entry_date == e]
        t = g.decision_date.iloc[0]
        assert nxt[t] == e, (t, e)
        x = nxt[e]
        for tm in TIMINGS:
            r1, r2 = [], []
            for tk in g.ticker:
                en, es, x1, x2, xs = prices(raw[tk], t, e, x, tm)
                fb[tm]["n"] += 1
                fb[tm]["used"][es] = fb[tm]["used"].get(es, 0) + 1
                if es != tm:
                    fb[tm]["fallback"] += 1
                if tm in fbx2:
                    fbx2[tm]["n"] += 1
                    fbx2[tm]["fallback"] += int(xs != tm)
                    if es == tm:
                        dv[tm].append(get(raw[tk], t if tm == "A1" else e, f"DV_{'AH' if tm == 'A1' else tm}"))
                    prev_c, next_o = get(raw[tk], t, "C"), get(raw[tk], e, "O")
                    if es == tm and abs(en / prev_c - 1) > ANOM and abs(en / next_o - 1) > ANOM:
                        anomalies.append(dict(entry_date=e, ticker=tk, timing=tm, px=en, prev_close=prev_c, next_open=next_o))
                if np.isfinite(en) and np.isfinite(x1):
                    r1.append(x1 / en - 1)
                if np.isfinite(en) and np.isfinite(x2):
                    r2.append(x2 / en - 1)
            cols.setdefault(f"{tm}|X1", {})[e] = np.mean(r1) if r1 else np.nan
            cols.setdefault(f"{tm}|X2", {})[e] = np.mean(r2) if r2 else np.nan
            # EW 같은 시각
            q1, q2 = [], []
            for tk in uni:
                if tk not in raw:
                    continue
                en, es, x1, x2, xs = prices(raw[tk], t, e, x, tm)
                if tm in fb_ew and np.isfinite(en):
                    fb_ew[tm]["n"] += 1
                    fb_ew[tm]["fallback"] += int(es != tm)
                if np.isfinite(en) and np.isfinite(x1):
                    q1.append(x1 / en - 1)
                if np.isfinite(en) and np.isfinite(x2):
                    q2.append(x2 / en - 1)
            ewcols.setdefault(f"EW|{tm}|X1", {})[e] = np.mean(q1) if q1 else np.nan
            ewcols.setdefault(f"EW|{tm}|X2", {})[e] = np.mean(q2) if q2 else np.nan
            ew_n.setdefault(tm, []).append(len(q1))
        # 구간 나누기(설명용): 로그 수익, 고른 종목 평균 − EW 평균
        def segs(tk):
            rw = raw[tk]
            a0 = get(rw, t, "C")
            a1, _ = chain(rw, t, e, "A1")
            p04, _ = chain(rw, t, e, "P04")
            p08, _ = chain(rw, t, e, "P08")
            o, m10, ce, ox = get(rw, e, "O"), get(rw, e, "M10"), get(rw, e, "C"), get(rw, x, "O")
            pts = [a0, a1, p04, p08, o, m10, ce, ox]
            if not all(np.isfinite(pts)):
                return None
            return np.diff(np.log(pts))
        pk = [s for s in (segs(tk) for tk in g.ticker) if s is not None]
        ew = [s for s in (segs(tk) for tk in uni if tk in raw) if s is not None]
        if pk and ew:
            seg_rows.append(np.mean(pk, axis=0) - np.mean(ew, axis=0))

    df = pd.DataFrame({**cols, **ewcols})
    df.index.name = "entry_date"
    for xx in EXITS:
        df[f"PM6|{xx}"] = df[[f"{p}|{xx}" for p in PRE]].mean(axis=1)
        df[f"EW|PM6|{xx}"] = df[[f"EW|{p}|{xx}" for p in PRE]].mean(axis=1)
    order = [f"{tm}|{xx}" for tm in TIMINGS + ["PM6"] for xx in EXITS]
    order += [f"EW|{tm}|{xx}" for tm in TIMINGS + ["PM6"] for xx in EXITS]
    df = df[order].sort_index()
    df.to_csv(OUT / f"daily_{year}.csv", float_format="%.12g")

    # 기준점 점검
    ref = pd.read_parquet(cfg["ref"])
    ref.index = ref.index.strftime("%Y-%m-%d")
    common = df.index.intersection(ref.index)
    d1 = float((df.loc[common, "O|X1"] - ref.loc[common, "S2|60m|W2|K3|TOP"]).abs().max())
    d2 = float((df.loc[common, "EW|O|X1"] - ref.loc[common, "EW"]).abs().max())

    # 구간 표(X1)
    def cum(s):
        s = s.dropna()
        return float(np.prod(1 + s) - 1)
    if year == 2026:
        wins = {"05-08~06-30": ("2026-05-08", "2026-06-30"), "07-01~10-30": ("2026-07-01", "2026-10-30"),
                "11-02~12-16": ("2026-11-02", "2026-12-16"), "Q4 10-01~12-16": ("2026-10-01", "2026-12-16"),
                "full 05-08~12-16": ("2026-05-08", "2026-12-16"), "Dec 12-01~12-16": ("2026-12-01", "2026-12-16")}
    else:
        wins = {"full": ("2025-03-10", "2025-12-30"), "03~06": ("2025-03-10", "2025-06-30"),
                "07~12": ("2025-07-01", "2025-12-30")}
    table = {}
    for wn, (a, b) in wins.items():
        sub = df.loc[a:b]
        row = {"n": int(len(sub))}
        o = cum(sub["O|X1"])
        for tm in TIMINGS + ["PM6"]:
            c, ce = cum(sub[f"{tm}|X1"]), cum(sub[f"EW|{tm}|X1"])
            row[tm] = {"cum_pct": round(100 * c, 3), "vs_O_pp": round(100 * (c - o), 3),
                       "ew_pct": round(100 * ce, 3), "excess_pp": round(100 * (c - ce), 3)}
        table[wn] = row
    # X2 요약(전체)
    x2 = {tm: round(100 * cum(df[f"{tm}|X2"]), 3) for tm in TIMINGS + ["PM6"]}
    # 월별 PM6 − O (X1)
    mon = {}
    for mth, sub in df.groupby(df.index.str[:7]):
        mon[mth] = {"n": int(len(sub)), "PM6_pct": round(100 * cum(sub["PM6|X1"]), 3),
                    "O_pct": round(100 * cum(sub["O|X1"]), 3),
                    "PM6_minus_O_pp": round(100 * (cum(sub["PM6|X1"]) - cum(sub["O|X1"])), 3)}
    # 이상 체결 제외 결과(PM6·각 시각 X1)
    anom_df = pd.DataFrame(anomalies)
    excl = None
    if len(anom_df):
        bad = set(zip(anom_df.entry_date, anom_df.ticker, anom_df.timing))
        excl = {}
        for tm in ["A1"] + PRE:
            ser = {}
            for e in entry_days:
                g = picks[picks.entry_date == e]
                t, x = g.decision_date.iloc[0], nxt[e]
                rr = []
                for tk in g.ticker:
                    if (e, tk, tm) in bad:
                        continue
                    en, _, x1, _, _ = prices(raw[tk], t, e, x, tm)
                    if np.isfinite(en) and np.isfinite(x1):
                        rr.append(x1 / en - 1)
                ser[e] = np.mean(rr) if rr else np.nan
            excl[tm] = pd.Series(ser)
        pm6x = pd.concat([excl[p] for p in PRE], axis=1).mean(axis=1)
        excl = {wn: {"PM6_cum_pct": round(100 * cum(pm6x.loc[a:b]), 3),
                     "vs_O_pp": round(100 * (cum(pm6x.loc[a:b]) - cum(df.loc[a:b, "O|X1"])), 3)}
                for wn, (a, b) in wins.items()}
    # 스프레드 민감도(편도 c, 진입·매도 모두): (1+r)(1-c)/(1+c)-1 — 종목별 적용 대신 일평균에 적용(동일 c라 일평균과 같다)
    sens = {}
    for c in SPREADS:
        k = f"{c * 100:g}%"
        sens[k] = {}
        for wn, (a, b) in wins.items():
            sub = df.loc[a:b]
            adj = lambda s: (1 + s) * (1 - c) / (1 + c) - 1  # noqa: E731
            pm, o = cum(adj(sub["PM6|X1"])), cum(adj(sub["O|X1"]))
            sens[k][wn] = {"PM6_pct": round(100 * pm, 3), "O_pct": round(100 * o, 3), "vs_O_pp": round(100 * (pm - o), 3)}
    seg = pd.DataFrame(seg_rows, columns=["A0>A1", "A1>P04", "P04>P08", "P08>O", "O>M10", "M10>C(t+1)", "C(t+1)>O(t+2)"])
    notes[str(year)] = {
        "manifest_verified": manifest.sha12(m),
        "sessions": len(sess), "entry_days": len(df), "first_entry": df.index[0], "last_entry": df.index[-1],
        "universe_n": len(uni) - len(absent), "absent": absent,
        "pick_rows": int(len(picks)),
        "anchor": {"common_dates": int(len(common)), "max_abs_diff_O_X1_vs_ref": d1, "max_abs_diff_EW_O_X1_vs_ref": d2,
                   "pass": bool(d1 < 1e-12 and d2 < 1e-12)},
        "fallback_entry_picks": {k: {"n": v["n"], "fallback": v["fallback"],
                                      "rate_pct": round(100 * v["fallback"] / v["n"], 2) if v["n"] else None,
                                      "used": v["used"]} for k, v in fb.items() if k in ["A1"] + PRE},
        "fallback_entry_picks_P04_P09_mean_rate_pct": round(float(np.mean(
            [100 * fb[p]["fallback"] / fb[p]["n"] for p in PRE])), 2),
        "fallback_exit_X2_picks": {k: {"n": v["n"], "fallback": v["fallback"],
                                        "rate_pct": round(100 * v["fallback"] / v["n"], 2)} for k, v in fbx2.items()},
        "fallback_entry_EW": {k: {"n": v["n"], "fallback": v["fallback"],
                                   "rate_pct": round(100 * v["fallback"] / v["n"], 2)} for k, v in fb_ew.items()},
        "median_window_dollar_volume_picks_usd": {k: (round(float(np.nanmedian(v))) if len(v) else None) for k, v in dv.items()},
        "EW_n_per_day_min_X1": {k: int(min(v)) for k, v in ew_n.items()},
        "window_table_X1": table,
        "monthly_PM6_minus_O_X1": mon,
        "cum_X2_full_pct": x2,
        "anomalies_gt15pct_vs_both_prev_close_and_next_open": {"count": int(len(anom_df)),
                                                                "rows": anom_df.to_dict("records") if len(anom_df) else [],
                                                                "excluded_result": excl},
        "spread_sensitivity_X1": sens,
        "segment_picks_minus_EW_mean_log_pp_per_day": {k: round(100 * float(v), 4) for k, v in seg.mean().items()},
        "segment_days": int(len(seg)),
    }
    return df


def verdict(notes):
    t26, t25 = notes["2026"]["window_table_X1"], notes["2025"]["window_table_X1"]
    vs = lambda t, w: t[w]["PM6"]["vs_O_pp"]  # noqa: E731
    mon = notes["2026"]["monthly_PM6_minus_O_X1"]
    pos = sum(1 for v in mon.values() if v["PM6_minus_O_pp"] > 0)
    c = {
        "1_recent_and_Q4": vs(t26, "11-02~12-16") > 0 and vs(t26, "Q4 10-01~12-16") > 0,
        "2_early_windows": vs(t26, "05-08~06-30") > 0 and vs(t26, "07-01~10-30") > 0,
        "3_2025_full": vs(t25, "full") > 0,
        "4_months_positive": f"{pos}/{len(mon)}", "4_pass": pos >= 5,
        "5_fallback_le_25pct": notes["2026"]["fallback_entry_picks_P04_P09_mean_rate_pct"] <= 25,
    }
    allok = c["1_recent_and_Q4"] and c["2_early_windows"] and c["3_2025_full"] and c["4_pass"] and c["5_fallback_le_25pct"]
    all_lower = all(vs(t26, w) < 0 for w in ["05-08~06-30", "07-01~10-30", "11-02~12-16", "Q4 10-01~12-16"])
    c["verdict"] = "프리장 진입이 낫다 — 관찰" if allok else ("프리장 매수가 불리 — 시가 유지" if all_lower else "시가 유지")
    return c


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    notes = {
        "role": "independent reimplementation (BRIEF.md + raw cache + picks CSV only; premkt/code/main·results/main 미열람)",
        "cost": "0% 본값; 스프레드는 spread_sensitivity_X1에만",
        "interpretation": [
            "세션 = SPY 09:30~16:00 봉이 있는 날. t+1·t+2는 이 세션 목록의 다음 세션.",
            "정규장 봉 = 시작 09:30 이상 16:00 미만(조기 폐장 13:00 미만). A0·X2(A0) 종가 = 그 종목 마지막 정규장 봉 종가(보통 15:55, 조기 폐장 12:55).",
            "O = 09:30 봉 시가, 없으면 09:30~09:55 첫 봉 시가. M10 = 09:55 봉 종가, 없으면 09:30~09:55 마지막 봉 종가.",
            "창 VWAP: 시작 시각 [h, h+30분), 거래량>0 봉, Σ(VWAP×V)/ΣV, VWAP 결측이면 종가.",
            "A1 시각은 그 날짜(진입이면 t, X2 매도면 t+1) 18:00 ET의 UTC 오프셋으로 정함: -5h(EST) → 18:00, -4h(EDT) → 19:00.",
            "조기 폐장일은 애프터가 17:00에 끝나 A1 창이 비고 대체 사슬로 다음 거래일 P04로 넘어간다.",
            "대체 사슬: A1(t 애프터) → P04..P09(t+1 프리) → O(t+1). P_h는 자기부터 시작. X2도 같은 사슬을 t+1 애프터·t+2 프리/시가에 적용.",
            "X1 = t+2 O(모든 시각 공통). X2: A0→t+1 종가, A1→t+1 애프터 한국 08시 창, P_h→t+2 P_h, O→t+2 O, M10→t+2 M10.",
            "고른 종목 = picks CSV held==True, entry_date가 평가 구간 안. 일 수익 = 진입·매도 가격이 있는 고른 종목 평균.",
            "EW = 같은 진입·매도 정의(사슬 포함)로 가격이 둘 다 있는 유니버스 전 종목 단순 평균.",
            "PM6 = P04..P09 일 수익의 같은 비중 평균(고른 종목·EW 각각).",
            "이상 체결(설명용): 원 창 체결(대체 아님) 가격이 t 종가와 t+1 시가 둘 다에서 15% 넘게 벗어난 경우로 정의(한쪽만이면 갭으로 봄).",
            "스프레드 민감도: 진입·매도 편도 c를 (1+r)(1-c)/(1+c)-1로 일 수익에 적용.",
            "구간 나누기(설명용): 각 점은 대체 사슬 적용 가격(A1·P04·P08), 8개 점이 모두 있는 종목만, 로그 수익의 (고른 종목 평균 − EW 평균)을 날짜 평균(%p/일).",
        ],
        "ambiguities": [
            "'바로 앞뒤 정규장 가격과 ±15%'는 둘 다 벗어난 경우로 해석(어느 한쪽 기준이면 갭 상승·하락 날 정상 체결까지 걸림).",
            "A0의 '마지막 정규장 봉'이 15:55 봉이 아니면(거래 없음) 그 전 마지막 봉 종가를 씀.",
            "X2(A1) 매도에서 t+1이 조기 폐장이면 사슬로 t+2 P04 이후로 넘어감.",
            "월별 판정 4는 2026 5~12월 8개월(12월은 12-16까지).",
        ],
    }
    for y, cfg in YEARS.items():
        run_year(y, cfg, notes)
    notes["verdict_check"] = verdict(notes)
    (OUT / "notes.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1, default=float) + "\n", encoding="utf-8")
    for y in YEARS:
        a = notes[str(y)]["anchor"]
        print(y, "anchor", a)
    print(json.dumps(notes["verdict_check"], ensure_ascii=False))
    for wn, row in notes["2026"]["window_table_X1"].items():
        print(wn, {k: (v["cum_pct"], v["vs_O_pp"]) for k, v in row.items() if k != "n"})
    for wn, row in notes["2025"]["window_table_X1"].items():
        print("2025", wn, {k: (v["cum_pct"], v["vs_O_pp"]) for k, v in row.items() if k != "n"})


if __name__ == "__main__":
    main()
