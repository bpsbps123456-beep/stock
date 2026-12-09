"""R1 트레이딩뷰 지표 검증 5 — 자료 충실도: 트레이딩뷰(MCP) 정규장 5분봉·SOXX 일봉 대 연구 자료 (2026-12-09).

트레이딩뷰 원자료: ../cache/verify5_tv/ (MCP get_ohlcv 응답 그대로, columns 형식. MCP 는 정규장 봉만 준다)
  SOXL_p1..p3.json, SOXS_p1..p3.json  AMEX 5분봉 2025-11-24 ~ 2026-12-08 (8000+8000+4250 봉, has_more=False)
  SOXX_1D.json                         NASDAQ:SOXX 일봉 2018-01-02 ~ 2026-12-08
연구 자료: engine.set_era('live'), set_cutoff(2026-12-07 20:00 ET) 의 base5, ../cache/daily_yf.parquet['SOXX'].

(1) 정규장 5분봉 시가·고가·저가·종가 상대 차이, 봉 색(종가<시가) 차이
(2) ET 벽시계 40분 칸(분//40): 정규장만으로 만든 두 자료의 칸 색 차이·연속 음봉 2개 사건 차이,
    그리고 연구 24시간 자료에 정규장 5분봉만 트레이딩뷰 값으로 바꾼 '섞은 자료'의 24시간 칸·R1 신호 차이
(3) SOXX 일봉 종가 대조, 배당 조정 여부, 2026 대전제(종가<EMA20) 날짜별 차이
(4) r1_pine_port.simulate('24h') 의 대전제를 트레이딩뷰 일봉으로 바꿨을 때, 그리고 섞은 5분봉까지 바꿨을 때의 R1 결과
사용: py verify5_tvfidelity.py → ../results/verify5_tvfidelity.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402
import r1_pine_port as P  # noqa: E402

ET = "America/New_York"
MIN = 60_000_000_000
TVDIR = E.CACHE / "verify5_tv"
OUT = E.RESULTS / "verify5_tvfidelity.json"
CUT = pd.Timestamp("2026-12-07 20:00", tz=ET)
Y26 = pd.Timestamp("2026-01-02", tz=ET).value
PX = ("o", "h", "l", "c")


def q(x, p):
    return None if len(x) == 0 else float(np.quantile(x, p))


def load_tv5(sym):
    frames = []
    for p in sorted(TVDIR.glob(f"{sym}_p*.json")):
        b = json.loads(p.read_text(encoding="utf-8"))["bars"]
        frames.append(pd.DataFrame({k: b[k] for k in ("t", "o", "h", "l", "c", "v")}))
    d = pd.concat(frames, ignore_index=True).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    d["t"] = d["t"].astype(np.int64) * 1_000_000_000
    d = d[d.t < CUT.value].reset_index(drop=True)
    loc = pd.DatetimeIndex(d["t"].to_numpy(), tz="UTC").tz_convert(ET)
    d["wall"] = (loc.hour * 60 + loc.minute).to_numpy(np.int64)
    days = E.calendar()[0]
    key = loc.normalize().tz_localize(None).values.astype("datetime64[D]")
    d["sd"] = np.searchsorted(days, key).astype(np.int64)
    return d


def research5(sym, regular_only=True):
    b = E.base5(sym)
    m = b["ph"] == E.REGULAR if regular_only else np.ones(len(b["t"]), bool)
    return pd.DataFrame({k: b[k][m] for k in ("t", "o", "h", "l", "c", "v", "wall", "sd", "ph")})


# ---------------------------------------------------------------- (1) 5분봉
def compare5(sym, tv, rs):
    t0 = max(tv.t.min(), rs.t.min())
    tv_w, rs_w = tv[tv.t >= t0], rs[rs.t >= t0]
    m = rs_w.merge(tv_w, on="t", how="outer", suffixes=("_r", "_t"), indicator=True)
    both = m[m._merge == "both"].copy()
    closes = E.calendar()[2]
    both["pos"] = np.where(both.wall_r == 570, "first_0930",
                           np.where(both.t + 5 * MIN == closes[both.sd_r.to_numpy()], "last_before_close", "middle"))

    def stats(df):
        out = {"n": int(len(df))}
        for k in PX:
            rel = (df[f"{k}_r"] / df[f"{k}_t"] - 1).abs().to_numpy()
            ab = (df[f"{k}_r"] - df[f"{k}_t"]).abs().to_numpy()
            out[k] = {"rel_median": q(rel, 0.5), "rel_p95": q(rel, 0.95), "rel_p99": q(rel, 0.99), "rel_max": float(rel.max()) if len(rel) else None,
                      "share_exact": float((ab < 5e-5).mean()) if len(ab) else None, "abs_p95_usd": q(ab, 0.95)}
        red_r, red_t = df.c_r < df.o_r, df.c_t < df.o_t
        out["color_differs"] = int((red_r != red_t).sum())
        out["color_differs_share"] = float((red_r != red_t).mean()) if len(df) else None
        doji_any = (df.c_r == df.o_r) | (df.c_t == df.o_t)
        out["color_differs_with_doji_in_either"] = int(((red_r != red_t) & doji_any).sum())
        out["color_opposite_red_vs_green"] = int(((red_r != red_t) & ~doji_any).sum())
        out["doji_research"] = int((df.c_r == df.o_r).sum())
        out["doji_tv"] = int((df.c_t == df.o_t).sum())
        out["volume_ratio_research_over_tv_median"] = float((df.v_r / df.v_t.replace(0, np.nan)).median())
        return out

    res = {"window_start_utc": str(pd.Timestamp(t0, tz="UTC")), "window_end_excl_et": str(CUT),
           "tv_bars": int(len(tv_w)), "research_regular_bars": int(len(rs_w)),
           "matched": int(len(both)), "tv_only": int((m._merge == "right_only").sum()),
           "research_only": int((m._merge == "left_only").sum()),
           "tv_only_examples_utc": [str(pd.Timestamp(x, tz="UTC")) for x in m[m._merge == "right_only"].t.head(8)],
           "research_only_examples_utc": [str(pd.Timestamp(x, tz="UTC")) for x in m[m._merge == "left_only"].t.head(8)]}
    res["all"] = stats(both)
    res["y2026"] = stats(both[both.t >= Y26])
    res["by_position_y2026"] = {p: stats(g) for p, g in both[both.t >= Y26].groupby("pos")}
    split = pd.Timestamp("2026-03-05", tz=ET).value   # SOXS 역분할 날(트레이딩뷰 정수 가격이 끝나는 날)
    res["y2026_before_2026_03_05"] = stats(both[(both.t >= Y26) & (both.t < split)])
    res["from_2026_03_05"] = stats(both[both.t >= split])
    dif = both[(both.t >= Y26) & ((both.c_r < both.o_r) != (both.c_t < both.o_t))]
    res["color_diff_detail_y2026_first10"] = [
        {"et": str(pd.Timestamp(r.t, tz="UTC").tz_convert(ET))[:16], "res_oc": [r.o_r, r.c_r], "tv_oc": [r.o_t, r.c_t]}
        for r in dif.head(10).itertuples()]
    return res, both


# ---------------------------------------------------------------- 40분 칸
def buckets(df, grid):
    """df(t,o,c,wall,sd 시간순) → 칸 DataFrame. grid='reg' 정규장만 ET 분//40, '24h' 세션일 + 20:00 기준 40분(=ET 분//40)."""
    t, w, sd = df.t.to_numpy(), df.wall.to_numpy(), df.sd.to_numpy()
    b = (((w - 1200) % 1440) // 40) if grid == "24h" else (w // 40)
    key = sd * 1000 + b
    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    last = np.r_[starts[1:] - 1, len(t) - 1]
    st = t[starts] - (w[starts] % 40) * MIN
    end = st + 40 * MIN
    if grid == "reg":
        closes = E.calendar()[2]
        end = np.minimum(end, closes[sd[starts]])
    o = df.o.to_numpy()[starts]
    c = df.c.to_numpy()[last]
    return pd.DataFrame({"key": key[starts], "start": st, "end": end, "o": o, "c": c, "sd": sd[starts],
                         "first_t": t[starts], "last_t": t[last], "n5": np.diff(np.r_[starts, len(t)])})


def run2_events(bk):
    red = (bk.c < bk.o).to_numpy()
    run = E.run_length(red)
    return bk[run == 2].copy()


def tag_r1(ev, premise):
    ev = ev.copy()
    ev["kst"] = [P.is_kst(x) for x in ev.end]
    ev["prem"] = [premise(int(x)) for x in ev.end]
    ev["in26"] = ev.end.to_numpy() >= Y26
    ev["r1"] = ev.kst & ev.prem & ev.in26 & (ev.end.to_numpy() <= CUT.value)
    return ev


def compare_events(ea, eb, label_a, label_b):
    ka, kb = set(ea.key), set(eb.key)
    return {"n_" + label_a: len(ka), "n_" + label_b: len(kb), "both": len(ka & kb),
            "only_" + label_a: len(ka - kb), "only_" + label_b: len(kb - ka)}


def part2(sym, tv, rs, prem_yf):
    out = {}
    # 정규장만, ET 분//40, 두 자료 각자
    br, bt = buckets(rs, "reg"), buckets(tv[tv.t >= rs.t.min()], "reg")
    j = br.merge(bt, on="key", suffixes=("_r", "_t"))
    j26 = j[j.start_r >= Y26]
    dif = (j26.c_r < j26.o_r) != (j26.c_t < j26.o_t)
    same_members = (j26.n5_r == j26.n5_t) & (j26.first_t_r == j26.first_t_t)
    out["reg_only_et40"] = {
        "buckets_research": int(len(br[br.start >= Y26])), "buckets_tv": int(len(bt[bt.start >= Y26])),
        "buckets_both_2026": int(len(j26)), "color_differs_2026": int(dif.sum()),
        "color_differs_share_2026": float(dif.mean()),
        "buckets_same_5m_membership": int(same_members.sum()),
        "color_differs_same_membership": int((dif & same_members).sum()),
        "diff_detail_first10": [{"start_et": str(pd.Timestamp(r.start_r, tz="UTC").tz_convert(ET))[:16],
                                 "res_oc": [r.o_r, r.c_r], "tv_oc": [r.o_t, r.c_t]} for r in j26[dif].head(10).itertuples()],
    }
    er = tag_r1(run2_events(br), prem_yf)
    et = tag_r1(run2_events(bt), prem_yf)
    er26, et26 = er[er.in26], et[et.in26]
    out["reg_only_et40"]["run2_events_2026"] = compare_events(er26, et26, "research", "tv")
    out["reg_only_et40"]["run2_events_2026_kst_premise"] = compare_events(er26[er26.r1], et26[et26.r1], "research", "tv")
    a, b = er26[er26.r1], et26[et26.r1]
    out["reg_only_et40"]["kst_premise_only_research_kst"] = [P.kst(x) for x in a[~a.key.isin(b.key)].end]
    out["reg_only_et40"]["kst_premise_only_tv_kst"] = [P.kst(x) for x in b[~b.key.isin(a.key)].end]
    return out


# ---------------------------------------------------------------- 섞은 자료(연구 24시간 + 트레이딩뷰 정규장)
def hybrid5(sym, tv):
    b = E.base5(sym)
    rs = pd.DataFrame({k: b[k] for k in ("t", "o", "h", "l", "c", "wall", "sd", "ph")})
    reg = rs.ph == E.REGULAR
    t_first = tv.t.min()
    tvi = tv.set_index("t")
    hit = reg & rs.t.isin(tvi.index) & (rs.t >= t_first)
    for k in PX:
        rs.loc[hit, k] = tvi.loc[rs.loc[hit, "t"], k].to_numpy()
    # 트레이딩뷰에만 있는 정규장 봉은 넣는다
    extra = tv[~tv.t.isin(rs.t)].copy()
    days, opens, closes, _ = E.calendar()
    if len(extra):
        extra["ph"] = np.where((extra.t >= opens[extra.sd]) & (extra.t < closes[extra.sd]), E.REGULAR, E.AFTER).astype(np.int8)
        rs = pd.concat([rs, extra[rs.columns]], ignore_index=True).sort_values("t").reset_index(drop=True)
    return rs, int(hit.sum()), int(len(extra))


def part2_hybrid(sym, tv, prem_yf):
    rs_all = research5(sym, regular_only=False)
    hy, n_rep, n_add = hybrid5(sym, tv)
    br, bh = buckets(rs_all, "24h"), buckets(hy, "24h")
    # 점검: 내 칸 만들기 = 엔진 bars(sym, 40, '24h') 색
    eb = E.bars(sym, 40, "24h")
    eng_check = {"n_engine": int(len(eb)), "n_mine": int(len(br)),
                 "same_start": bool(len(eb) == len(br) and np.array_equal(eb.start.to_numpy(), br.start.to_numpy())),
                 "same_color": bool(len(eb) == len(br) and np.array_equal((eb.close < eb.open).to_numpy(), (br.c < br.o).to_numpy()))}
    j = br.merge(bh, on="key", suffixes=("_r", "_h"))
    j26 = j[j.start_r >= Y26]
    touched = (j26.o_r != j26.o_h) | (j26.c_r != j26.c_h)
    dif = (j26.c_r < j26.o_r) != (j26.c_h < j26.o_h)
    er = tag_r1(run2_events(br), prem_yf)
    eh = tag_r1(run2_events(bh), prem_yf)
    er26, eh26 = er[er.in26], eh[eh.in26]
    only_r = er26[er26.r1 & ~er26.key.isin(eh26[eh26.r1].key)]
    only_h = eh26[eh26.r1 & ~eh26.key.isin(er26[er26.r1].key)]
    return {
        "regular_bars_replaced": n_rep, "tv_only_bars_added": n_add, "engine_bucket_check": eng_check,
        "buckets_24h_2026": int(len(j26)), "buckets_with_changed_open_or_close": int(touched.sum()),
        "color_differs_2026": int(dif.sum()), "color_differs_share_2026": float(dif.mean()),
        "color_differs_share_among_changed": float(dif[touched].mean()) if touched.any() else None,
        "run2_events_2026": compare_events(er26, eh26, "research", "hybrid"),
        "run2_events_2026_kst_premise(R1 signals)": compare_events(er26[er26.r1], eh26[eh26.r1], "research", "hybrid"),
        "r1_signals_only_research_kst": [P.kst(x) for x in only_r.end],
        "r1_signals_only_hybrid_kst": [P.kst(x) for x in only_h.end],
    }, hy


# ---------------------------------------------------------------- (3) SOXX 일봉
def tv_soxx():
    b = json.loads((TVDIR / "SOXX_1D.json").read_text(encoding="utf-8"))["bars"]
    s = pd.Series(b["c"], index=pd.to_datetime(np.array(b["t"]), unit="s", utc=True).tz_convert(ET).strftime("%Y-%m-%d"))
    return s[s.index <= "2026-12-07"]


def yf_soxx():
    s = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
    s.index = pd.Index(s.index).astype(str).str[:10]
    return s


def part3():
    tv, yf = tv_soxx(), yf_soxx()
    j = pd.concat([yf.rename("yf"), tv.rename("tv")], axis=1, join="inner")
    rel = (j.yf / j.tv - 1)
    j25 = j[j.index >= "2025-06-01"]
    r25 = (j25.yf / j25.tv - 1).abs()
    out = {"yf_range": [yf.index[0], yf.index[-1]], "tv_range_used": [tv.index[0], tv.index[-1]],
           "overlap_days_all": int(len(j)), "overlap_days_2025_06_on": int(len(j25)),
           "rel_abs_2025_06_on": {"median": float(r25.median()), "p95": float(r25.quantile(0.95)), "max": float(r25.max())},
           "ratio_yf_over_tv_all_overlap": {"min": float((1 + rel).min()), "max": float((1 + rel).max()),
                                            "first_date": j.index[0], "ratio_first": float(1 + rel.iloc[0]),
                                            "ratio_last": float(1 + rel.iloc[-1])},
           "dates_only_in_tv_2025_06_on": sorted(set(tv[tv.index >= "2025-06-01"].index) - set(yf.index)),
           "dates_only_in_yf_2025_06_on": sorted(set(yf[yf.index >= "2025-06-01"].index) - set(tv.index))}
    # 대전제: 연구 = yf 2023-06~ EMA20(adjust=False), 트레이딩뷰 = 과제 지시대로 2025-06-02~ 와 전체 이력 두 가지
    tv25 = tv[tv.index >= "2025-06-01"]
    e_yf = pd.Series(E.ema(yf.to_numpy(float), 20), index=yf.index)
    e_tv25 = pd.Series(E.ema(tv25.to_numpy(float), 20), index=tv25.index)
    e_tvall = pd.Series(E.ema(tv.to_numpy(float), 20), index=tv.index)
    d26 = [d for d in yf.index if "2026-01-02" <= d <= "2026-12-07" and d in tv.index]
    b_yf = (yf < e_yf)[d26]
    b_tv = (tv25 < e_tv25)[d26]
    b_tvall = (tv < e_tvall)[d26]
    diff = b_yf != b_tv
    m_yf = (yf / e_yf - 1)[d26]
    m_tv = (tv25 / e_tv25 - 1)[d26]
    close5 = m_yf.abs().sort_values().head(5).index
    out["premise_2026"] = {
        "sessions_compared": len(d26), "first": d26[0], "last": d26[-1],
        "below_days_yf": int(b_yf.sum()), "below_days_tv": int(b_tv.sum()),
        "differ_days": int(diff.sum()), "differ_dates": [d for d in d26 if diff[d]],
        "tv_ema_from_2025_06_vs_full_history_differ_days": int((b_tv != b_tvall).sum()),
        "ema_rel_diff_yf_vs_tv25_max_2026": float((e_yf[d26] / e_tv25[d26] - 1).abs().max()),
        "closest_calls_yf": [{"date": d, "margin_yf": round(float(m_yf[d]), 6), "margin_tv": round(float(m_tv[d]), 6)} for d in close5],
        "dec07_tv": {"close": float(tv["2026-12-07"]), "ema20": float(e_tv25["2026-12-07"]), "below": bool(tv["2026-12-07"] < e_tv25["2026-12-07"])}
        if "2026-12-07" in tv.index else None,
        "dec04_yf_below": bool(yf["2026-12-04"] < e_yf["2026-12-04"]),
        "note": "yf 캐시는 2026-12-04 에서 끝난다. 연구 세계(자료 끝 12-07 20:00 ET)에서 12-07 16:00~20:00 ET 신호는 yf 로는 12-04 종가, 트레이딩뷰로는 12-07 종가를 본다.",
    }
    return out, tv25


# ---------------------------------------------------------------- (4) R1 모의
def run_sim(premise=None, bars_override=None):
    orig = P.bars5
    if bars_override is not None:
        def patched(sym, session):
            d = bars_override[sym]
            keep = np.ones(len(d), bool) if session == "24h" else (
                (d.ph != E.OVERNIGHT).to_numpy() if session == "ext" else (d.ph == E.REGULAR).to_numpy())
            return {k: d[k].to_numpy()[keep] for k in ("t", "o", "h", "l", "c", "wall")}
        P.bars5 = patched
    try:
        df, op = P.simulate("24h", premise=premise)
    finally:
        P.bars5 = orig
    return df[df.exit_t <= CUT.value].reset_index(drop=True)


def diff_trades(a, b, la, lb):
    m = a.merge(b, on="entry_t", how="outer", suffixes=("_" + la, "_" + lb), indicator=True)
    both = m[m._merge == "both"]
    chg = both[(both["ret_" + la] - both["ret_" + lb]).abs() > 1e-12]
    rows = lambda df, col: [{"entry_kst": P.kst(r.entry_t), "ret": round(float(getattr(r, col)), 5)} for r in df.itertuples()]  # noqa: E731
    return {"both": int(len(both)), "only_" + la: rows(m[m._merge == "left_only"], "ret_" + la),
            "only_" + lb: rows(m[m._merge == "right_only"], "ret_" + lb),
            "same_entry_ret_changed": [{"entry_kst": P.kst(r.entry_t), "ret_" + la: round(float(getattr(r, "ret_" + la)), 5),
                                         "ret_" + lb: round(float(getattr(r, "ret_" + lb)), 5),
                                         "how_" + la: getattr(r, "how_" + la), "how_" + lb: getattr(r, "how_" + lb)} for r in chg.itertuples()]}


def summ(df, ref_set=None):
    if ref_set is not None:
        df = df[df.entry_t.isin(ref_set)]
    s = P.summarize(df)
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}


def phase_at(t):
    return {E.OVERNIGHT: "overnight", E.PRE: "pre", E.REGULAR: "regular", E.AFTER: "after"}[int(E.phase_of_time(np.array([int(t) + 1]))[0])]


def trade_phases(df, tv_soxs):
    """기준 거래의 매수 봉·손절/목표 봉 시간대, 정규장 매수 봉의 트레이딩뷰 시가 대 연구 시가."""
    ent = pd.Series([phase_at(t) for t in df.entry_t]).value_counts().to_dict()
    ex = df[df.how != "LOC"]
    exi = pd.Series([f"{h}:{phase_at(t)}" for h, t in zip(ex.how, ex.exit_t)]).value_counts().to_dict()
    tvo = tv_soxs.set_index("t").o
    reg_ent = df[[phase_at(t) == "regular" for t in df.entry_t]]
    cmp = [{"entry_kst": P.kst(r.entry_t), "open_research": float(r.entry_px), "open_tv": float(tvo.get(r.entry_t, np.nan))}
           for r in reg_ent.itertuples()]
    return {"entry_bar_phase": ent, "sl_tp_exit_bar": exi, "loc_exits": int((df.how == "LOC").sum()),
            "regular_entries_open_research_vs_tv": cmp}


def quantized_soxs(split_day="2026-03-05"):
    """SOXS 역분할(트레이딩뷰 정규장 5분봉이 이날 전까지 1달러 단위) 전 봉을 모든 시간대에서 1달러 단위로 반올림한 자료."""
    b = E.base5("SOXS")
    d = pd.DataFrame({k: b[k] for k in ("t", "o", "h", "l", "c", "wall", "ph")})
    pre = b["sd"] < E.session_index(split_day)
    for k in PX:
        d.loc[pre, k] = np.round(d.loc[pre, k].to_numpy())
    return d, int(pre.sum())


def research_full(sym):
    b = E.base5(sym)
    return pd.DataFrame({k: b[k] for k in ("t", "o", "h", "l", "c", "wall", "ph")})


def main():
    E.set_era("live")
    E.set_cutoff(CUT)
    prem_yf = P.soxx_premise_fn()
    out = {"tv_source": "TradingView MCP get_ohlcv (정규장만, 분할 반영만), 받은 날 2026-12-09",
           "research_world": "engine live era, cutoff 2026-12-07 20:00 ET"}
    tvs, hy = {}, {}
    out["part1_5m"], out["part2_40m"] = {}, {}
    for sym in ("SOXL", "SOXS"):
        tv = load_tv5(sym)
        tvs[sym] = tv
        rs = research5(sym)
        out["part1_5m"][sym], _ = compare5(sym, tv, rs)
        if sym == "SOXL":
            out["part2_40m"][sym] = part2(sym, tv, rs, prem_yf)
            out["part2_40m"][sym]["hybrid_24h"], hy[sym] = part2_hybrid(sym, tv, prem_yf)
        else:
            hy[sym], n_rep, n_add = hybrid5(sym, tv)
            out["part2_40m"]["SOXS_hybrid_regular_bars_replaced"] = {"replaced": n_rep, "added": n_add}
    # SOXS 역분할: 트레이딩뷰 정규장 종가가 전부 정수인 마지막 날
    tvx = tvs["SOXS"].copy()
    tvx["d"] = pd.to_datetime(tvx.t, utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
    ints = tvx.groupby("d").c.apply(lambda x: float((np.abs(x - np.round(x)) < 1e-9).mean()))
    out["part1_5m"]["SOXS_tv_integer_price_days"] = {"first": ints[ints >= 0.99].index.min(), "last": ints[ints >= 0.99].index.max(),
                                                     "first_day_below_0.5": ints[ints < 0.5].index.min(),
                                                     "note": "역분할 전 트레이딩뷰 SOXS 가격은 1달러(분할 전 1센트) 단위로 저장되어 있다"}
    p3, tv25 = part3()
    out["part3_soxx_daily"] = p3
    prem_tv = P.soxx_premise_fn((list(tv25.index), tv25.to_numpy(float)))
    ref = P.reference()
    ref_set = set(ref.t_entry.astype(np.int64))
    base = run_sim()
    with_tvprem = run_sim(premise=prem_tv)
    with_hybrid = run_sim(bars_override=hy)
    with_both = run_sim(premise=prem_tv, bars_override=hy)
    qs, n_q = quantized_soxs()
    with_quant = run_sim(bars_override={"SOXL": research_full("SOXL"), "SOXS": qs})
    with_all = run_sim(premise=prem_tv, bars_override={"SOXL": hy["SOXL"], "SOXS": qs.assign(
        **{k: np.where(qs.t.isin(tvs["SOXS"].t) & (qs.ph == E.REGULAR).to_numpy(),
                       tvs["SOXS"].set_index("t")[k].reindex(qs.t).to_numpy(), qs[k].to_numpy()) for k in PX})})
    out["part4_r1"] = {
        "reference_engine_ledger": summ(ref.rename(columns={"t_entry": "entry_t"})),
        "baseline_yf_premise_research_bars": {"all": summ(base), "ref_window": summ(base, ref_set),
                                              "trade_phases": trade_phases(base, tvs["SOXS"])},
        "tv_premise_research_bars": {"all": summ(with_tvprem), "ref_window": summ(with_tvprem, ref_set),
                                     "diff_vs_baseline": diff_trades(base, with_tvprem, "base", "tvprem")},
        "yf_premise_hybrid_bars(regular 5m = TV)": {"all": summ(with_hybrid), "ref_window": summ(with_hybrid, ref_set),
                                                    "diff_vs_baseline": diff_trades(base, with_hybrid, "base", "hybrid")},
        "hybrid_patch_check(regular entries: entry_px == TV open)": int(sum(
            abs(r.entry_px - tvs["SOXS"].set_index("t").o.get(r.entry_t, np.nan)) < 1e-9
            for r in with_hybrid.itertuples() if phase_at(r.entry_t) == "regular")),
        "tv_premise_hybrid_bars": {"all": summ(with_both), "ref_window": summ(with_both, ref_set),
                                   "diff_vs_baseline": diff_trades(base, with_both, "base", "both")},
        "yf_premise_soxs_quantized_presplit_all_sessions": {"bars_rounded": n_q, "all": summ(with_quant), "ref_window": summ(with_quant, ref_set),
                                                            "diff_vs_baseline": diff_trades(base, with_quant, "base", "quant")},
        "tv_premise_hybrid_plus_quantized": {"all": summ(with_all), "ref_window": summ(with_all, ref_set),
                                             "diff_vs_baseline": diff_trades(base, with_all, "base", "allTV")},
        "note": "ref_window = 연구 원장 169건(cost0_short_events_main R1, 2026, sequential)과 매수 시각이 같은 거래만. all = 자료 끝(12-07 20:00 ET)까지 청산된 포트 거래(연구 창 밖 3건 포함). "
                "quantized = 역분할(2026-03-05) 전 SOXS 5분봉을 모든 시간대에서 1달러 단위로 반올림(트레이딩뷰가 야간·프리장도 정규장처럼 저장한다는 가정의 근사).",
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
