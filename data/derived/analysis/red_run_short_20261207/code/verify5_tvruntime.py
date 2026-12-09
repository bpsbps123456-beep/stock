"""verify5 — 트레이딩뷰 실행 대조(TV runtime cross-check) (2026-12-09).

r1_soxs.pine 를 사용자 스크립트 USER;b2587c16e933424bafb957ee7380a048 v2.0 으로 저장한 뒤 MCP 계산 서버(정규장 봉만)에서
AMEX:SOXS 40분·4시간, 기본 입력과 in_6=false(한국 시간 거르기 끔)로 돌린 결과(plot_4~plot_10)에서 거래 목록을 되살리고,
r1_pine_port.simulate('reg', kst_only=…) 를 연구 자료(live 시대, 자료 끝 2026-12-07 20:00 ET)에서 돌린 거래와 매수 시각으로 맞춘다.

입력(원자료): TV_DIR 의 run40_def/run4h_def(기본 입력), run40_all/run1h_all/run2h_all/run4h_all(in_6=false) .json
             (run_pine_indicator columns 출력 원문, return_bars 1000),
             TV_DIR/ohlcv/<SYM>_p*.json (get_ohlcv 5m columns, 2025-12-29~2026-12-08 정규장 — 연구 5분봉과 대조하고,
             포트에 넣어 TV 지표 거래를 그대로 내는지 본다).
사용: py verify5_tvruntime.py [TV_DIR]  → ../results/verify5_tvruntime.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

ET = "America/New_York"
NS = 1_000_000_000
TV_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    r"C:\Users\geunt\AppData\Local\Temp\claude\0863eea63a43f407\e5739eb2-0ca0-48de-a5ae-d98f9eabfc15\scratchpad\tv")
OUT = E.RESULTS / "verify5_tvruntime.json"
CUT = pd.Timestamp("2026-12-07 20:00", tz=ET)
START = pd.Timestamp("2026-01-01 20:00", tz=ET)
PLOTS = {"n": "plot_4", "cum": "plot_5", "eT": "plot_6", "ePx": "plot_7", "xT": "plot_8", "xPx": "plot_9",
         "ret": "plot_10", "inpos": "plot_1"}


def et(sec):
    return None if sec is None else pd.Timestamp(int(sec), unit="s", tz="UTC").tz_convert(ET).strftime("%Y-%m-%d %H:%M")


def load_run(name):
    d = json.loads((TV_DIR / f"{name}.json").read_text(encoding="utf-8"))
    v = d["values"]
    df = pd.DataFrame({"t": v["t"]})
    for k, p in PLOTS.items():
        df[k] = pd.to_numeric(pd.Series(v["plots"][p]), errors="coerce")
    meta = {"timeframe": d["timeframe"], "version": d["version"], "bars": len(df), "first_bar_et": et(df.t.iloc[0]),
            "last_bar_et": et(df.t.iloc[-1]), "n_first": int(df.n.iloc[0]), "n_last": int(df.n.iloc[-1]),
            "cum_last_pct": float(df.cum.iloc[-1]), "last_values": d["last_values"]}
    return df, meta


def same(a, b):
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and abs(a - b) < 1e-9)


def reconstruct(df):
    """막대별 값 변화에서 거래를 되살린다.
    한 막대에서 거래 수가 2 늘고 (직전 막대 끝에 보유, 이번 막대 끝에 미보유, 마지막 매수 시각 바뀜) 이면
    앞 거래 = 직전 막대의 매수(청산 시각 숨음, 수익률은 누적 % 비율에서), 뒤 거래 = 이번 막대 값으로 되살린다.
    그 밖의 2 이상 점프는 되살릴 수 없음으로 적는다."""
    trades, bad, changes = [], [], []
    p = df.iloc[0]
    for k in range(1, len(df)):
        c = df.iloc[k]
        dn = int(c.n - p.n)
        e_chg = not same(c.eT, p.eT)
        prev_open, cur_open = not pd.isna(p.inpos), not pd.isna(c.inpos)
        if dn or e_chg or not same(c.xT, p.xT):
            changes.append({k2: (None if pd.isna(c[k2]) else float(c[k2])) for k2 in PLOTS} | {"t": int(c.t)})
        if dn == 0:
            p = c
            continue
        last = {"bar_t": int(c.t), "exit_t": int(c.xT), "exit_px": float(c.xPx), "ret": float(c.ret) / 100,
                "n_after": int(c.n), "exit_hidden": False}
        if dn == 1:
            if prev_open and not cur_open and not e_chg:
                last.update(entry_t=int(p.eT), entry_px=float(p.ePx))
            elif prev_open and cur_open and e_chg:
                last.update(entry_t=int(p.eT), entry_px=float(p.ePx))
            elif not prev_open and not cur_open and e_chg:
                last.update(entry_t=int(c.eT), entry_px=float(c.ePx))
            else:
                last.update(entry_t=None, entry_px=None)
                bad.append({"bar_t_et": et(c.t), "jump": dn, "why": "entry hidden (prev_open=%s, entry_changed=%s, cur_open=%s)"
                            % (prev_open, e_chg, cur_open)})
            trades.append(last)
        elif dn == 2 and prev_open and not cur_open and e_chg:
            ratio = (1 + c.cum / 100) / (1 + p.cum / 100)
            r_a = ratio / (1 + last["ret"]) - 1
            trades.append({"bar_t": int(c.t), "exit_t": None, "exit_px": None, "ret": float(r_a), "n_after": int(c.n) - 1,
                           "exit_hidden": True, "entry_t": int(p.eT), "entry_px": float(p.ePx)})
            last.update(entry_t=int(c.eT), entry_px=float(c.ePx))
            trades.append(last)
            bad.append({"bar_t_et": et(c.t), "jump": dn, "why": "two closes in one bar: first trade's exit time hidden, "
                        "its return inferred from cumulative-% ratio", "first_entry_et": et(p.eT), "first_ret_inferred": float(r_a)})
        else:
            bad.append({"bar_t_et": et(c.t), "jump": dn, "why": "trade count jumped by more than one (not recoverable)",
                        "last_trade_exit_et": et(c.xT), "last_trade_ret": float(c.ret) / 100})
        p = c
    return pd.DataFrame(trades), bad, changes


def tv_trades(names):
    """여러 봉 크기 실행을 거래 단위로 합친다(매수 시각 기준). 같은 매수 시각이면 청산·수익률이 모든 실행에서 같은지 본다.
    완전한 기록(청산 시각 있음)을 숨은 기록보다 앞세운다. names 는 고운 봉 → 거친 봉 순."""
    recs, info, bad_all = [], {}, {}
    for nm in names:
        d, meta = load_run(nm)
        t, bad, ch = reconstruct(d)
        t["run"] = nm
        recs.append(t)
        info[nm] = meta | {"reconstructed": int(len(t)), "coverage_from_et": et(d.t.iloc[1])}
        bad_all[nm] = bad
        info[nm]["changes"] = ch
    allr = pd.concat(recs, ignore_index=True)
    known = allr.dropna(subset=["entry_t"]).copy()
    known["entry_t"] = known.entry_t.astype(np.int64)
    # 실행 간 일치(같은 매수 시각의 완전한 기록끼리)
    full = known[~known.exit_hidden]
    g = full.groupby("entry_t")
    disagree = []
    for e, grp in g:
        if grp.exit_t.nunique() > 1 or (grp.ret.max() - grp.ret.min()) > 1e-9 or (grp.entry_px.max() - grp.entry_px.min()) > 1e-9:
            disagree.append({"entry_et": et(e), "runs": grp.run.tolist(), "exit": [et(x) for x in grp.exit_t],
                             "ret": grp.ret.tolist()})
    # 숨은 기록의 추정 수익률이 다른 실행의 완전한 기록과 같은지
    hid = known[known.exit_hidden]
    hid_chk = []
    for x in hid.itertuples():
        f = full[full.entry_t == x.entry_t]
        hid_chk.append({"entry_et": et(x.entry_t), "run": x.run, "inferred_ret": x.ret,
                        "full_record_ret": None if f.empty else float(f.ret.iloc[0]),
                        "abs_diff": None if f.empty else float(abs(f.ret.iloc[0] - x.ret))})
    order = {nm: i for i, nm in enumerate(names)}
    known["full_first"] = known.exit_hidden.astype(int)
    known["ord"] = known.run.map(order)
    merged = known.sort_values(["entry_t", "full_first", "ord"]).drop_duplicates("entry_t").sort_values("entry_t")
    merged = merged.drop(columns=["full_first", "ord"]).reset_index(drop=True)
    return merged, {"runs": info, "unreconstructable": bad_all, "runs_disagree": disagree, "hidden_exit_checks": hid_chk}


def summarize(r):
    r = np.asarray(r, float)
    if len(r) == 0:
        return {"n": 0}
    eq = np.cumprod(1 + r)
    return {"n": int(len(r)), "cum_pct": round(float(eq[-1] - 1) * 100, 4), "win": round(float((r > 0).mean()), 4),
            "mdd_pct": round(float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min()) * 100, 4)}


def port_trades(kst_only):
    import r1_pine_port as P
    df, open_pos = P.simulate("reg", kst_only=kst_only)
    df = df.copy()
    for c in ("sig_t", "entry_t", "exit_t"):
        df[c] = (df[c] // NS).astype(np.int64)
    return df, open_pos


def compare(tv, port):
    cut = CUT.value // NS
    xt = tv.exit_t.fillna(tv.bar_t)
    tv_c = tv[(xt <= cut)].copy()
    tv_after = tv[(xt > cut)].copy()
    pt = port[port.exit_t <= cut].copy()
    m = tv_c.merge(pt, on="entry_t", how="outer", suffixes=("_tv", "_port"), indicator="side")
    both = m[m.side == "both"].copy()
    both["px_ratio"] = both.entry_px_tv / both.entry_px_port
    both["exit_same"] = both.exit_t_tv == both.exit_t_port
    n_hidden = int(both.exit_t_tv.isna().sum())
    both["ret_diff"] = (both.ret_tv - both.ret_port).abs()
    rows = []
    for x in m.sort_values("entry_t").itertuples():
        rows.append({"entry_et": et(x.entry_t), "side": {"both": "both", "left_only": "tv_only", "right_only": "port_only"}[x.side],
                     "tv_entry_px": None if pd.isna(x.entry_px_tv) else x.entry_px_tv,
                     "port_entry_px": None if pd.isna(x.entry_px_port) else x.entry_px_port,
                     "tv_exit_et": None if pd.isna(x.exit_t_tv) else et(x.exit_t_tv), "tv_run": None if pd.isna(x.run) else x.run,
                     "port_exit_et": None if pd.isna(x.exit_t_port) else et(x.exit_t_port),
                     "port_how": None if pd.isna(x.how) else x.how,
                     "tv_ret": None if pd.isna(x.ret_tv) else round(float(x.ret_tv), 6),
                     "port_ret": None if pd.isna(x.ret_port) else round(float(x.ret_port), 6)})
    ratio = both.px_ratio
    out = {"tv_trades_exit_le_cutoff": int(len(tv_c)), "tv_trades_exit_after_cutoff": int(len(tv_after)),
           "port_trades_exit_le_cutoff": int(len(pt)),
           "matched": int(len(both)), "tv_only": int((m.side == "left_only").sum()),
           "port_only": int((m.side == "right_only").sum()),
           "matched_exit_time_same": int(both.exit_same.sum()), "matched_tv_exit_hidden": n_hidden,
           "matched_ret_abs_diff_le_1e-4": int((both.ret_diff <= 1e-4).sum()),
           "matched_ret_abs_diff_max": None if both.empty else float(both.ret_diff.max()),
           "matched_entry_px_ratio_tv_over_port": None if both.empty else
           {"min": float(ratio.min()), "median": float(ratio.median()), "max": float(ratio.max())},
           "tv_summary_exit_le_cutoff": summarize(tv_c.ret), "port_summary_exit_le_cutoff": summarize(pt.ret),
           # 누적 차이 분해: 같은 매수 거래끼리(체결가 차이) 와 서로 다른 거래(신호 차이)
           "decomposition": {"matched_tv": summarize(both.ret_tv), "matched_port": summarize(both.ret_port),
                             "unmatched_tv": summarize(m[m.side == "left_only"].ret_tv),
                             "unmatched_port": summarize(m[m.side == "right_only"].ret_port)},
           "tv_after_cutoff": [{"entry_et": et(x.entry_t) if not pd.isna(x.entry_t) else None,
                                "exit_et": None if pd.isna(x.exit_t) else et(x.exit_t),
                                "ret": round(x.ret, 6)} for x in tv_after.itertuples()],
           "rows": rows}
    return out, m


def tv5(sym):
    """TV_DIR/ohlcv/<SYM>_p*.json(get_ohlcv 5m columns, 정규장만) 을 합쳐 시간순 DataFrame(t 초, o h l c v)."""
    parts = []
    for f in sorted((TV_DIR / "ohlcv").glob(f"{sym}_p*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        parts.append(pd.DataFrame({k: j["bars"][k] for k in ("t", "o", "h", "l", "c", "v")}))
    if not parts:
        return None
    return pd.concat(parts).drop_duplicates("t", keep="last").sort_values("t").reset_index(drop=True)


def ohlcv_check():
    """TV 5분봉(정규장) 과 연구 E.base5 정규장 5분봉을 봉 단위·40분 칸 단위로 비교한다."""
    res = {}
    for sym in ("SOXL", "SOXS"):
        tv = tv5(sym)
        if tv is None:
            continue
        b = E.base5(sym)
        rs = pd.DataFrame({"t": b["t"] // NS, "o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"], "ph": b["ph"]})
        lo, hi = int(tv.t.min()), min(int(tv.t.max()), CUT.value // NS)
        rs = rs[(rs.t >= lo) & (rs.t <= hi) & (rs.ph == E.REGULAR)]
        tvc = tv[(tv.t >= lo) & (tv.t <= hi)]
        m = tvc.merge(rs, on="t", how="outer", suffixes=("_tv", "_rs"), indicator="side")
        bb = m[m.side == "both"].copy()
        rel = {k: ((bb[f"{k}_tv"] - bb[f"{k}_rs"]).abs() / bb.c_rs) for k in "ohlc"}
        anyd = np.maximum.reduce([rel[k].to_numpy() for k in "ohlc"])
        # 40분 칸(ET 자정 기준) 음봉 판정 비교: 칸 시가 = 첫 5분봉 시가, 칸 종가 = 마지막 5분봉 종가
        def buckets(df, o, c):
            loc = pd.to_datetime(df.t, unit="s", utc=True).dt.tz_convert(ET)
            wall = loc.dt.hour * 60 + loc.dt.minute
            key = df.t - (wall % 40) * 60
            g = df.assign(key=key).groupby("key")
            return pd.DataFrame({"o": g[o].first(), "c": g[c].last(), "n": g[o].size()})
        btv = buckets(tvc, "o", "c")
        brs = buckets(rs, "o", "c")
        jb = btv.join(brs, lsuffix="_tv", rsuffix="_rs", how="inner")
        red_tv, red_rs = jb.c_tv < jb.o_tv, jb.c_rs < jb.o_rs
        flip = jb[red_tv != red_rs]
        res[sym] = {"window_et": [et(lo), et(hi)], "tv_bars": int(len(tvc)), "research_reg_bars": int(len(rs)),
                    "both": int(len(bb)), "tv_only": int((m.side == "left_only").sum()),
                    "research_only": int((m.side == "right_only").sum()),
                    "tv_only_first_et": [et(t) for t in m[m.side == "left_only"].t][:20],
                    "research_only_first_et": [et(t) for t in m[m.side == "right_only"].t][:20],
                    "exact_ohlc_equal": int((anyd < 1e-9).sum()),
                    "max_rel_diff_gt_1e-4": int((anyd > 1e-4).sum()), "max_rel_diff_gt_1e-3": int((anyd > 1e-3).sum()),
                    "open_rel_diff_gt_1e-4": int((rel["o"] > 1e-4).sum()), "close_rel_diff_gt_1e-4": int((rel["c"] > 1e-4).sum()),
                    "open_0930_rel_diff_gt_1e-4": int(((rel["o"] > 1e-4) & (pd.to_datetime(bb.t, unit="s", utc=True)
                                                       .dt.tz_convert(ET).dt.strftime("%H:%M") == "09:30")).sum()),
                    "n_0930_bars": int((pd.to_datetime(bb.t, unit="s", utc=True).dt.tz_convert(ET).dt.strftime("%H:%M") == "09:30").sum()),
                    "buckets40_both": int(len(jb)), "buckets40_red_flag_differs": int(len(flip)),
                    "buckets40_red_flips_et": [{"bucket_et": et(k), "tv_oc": [x.o_tv, x.c_tv], "research_oc": [x.o_rs, x.c_rs]}
                                               for k, x in flip.iterrows()][:60]}
    return res


def _bar(df, t):
    r = df[df.t == t]
    return None if r.empty else [float(r.o.iloc[0]), float(r.h.iloc[0]), float(r.l.iloc[0]), float(r.c.iloc[0])]


def _buckets40(df):
    loc = pd.to_datetime(df.t, unit="s", utc=True).dt.tz_convert(ET)
    wall = loc.dt.hour * 60 + loc.dt.minute
    g = df.assign(key=df.t - (wall % 40) * 60).groupby("key")
    return pd.DataFrame({"o": g.o.first(), "c": g.c.last()})


def attribute(rows, port_tv_ok):
    """연구 자료 포트 대 TV 지표의 다른 거래마다 원인 봉을 찾는다. port_tv_ok = TV 5분봉 포트가 TV 지표를 그대로 냈는가."""
    tvL, tvS = tv5("SOXL"), tv5("SOXS")
    bL, bS = E.base5("SOXL"), E.base5("SOXS")
    rsL = pd.DataFrame({"t": bL["t"] // NS, "o": bL["o"], "c": bL["c"], "ph": bL["ph"]})
    rsL = rsL[rsL.ph == E.REGULAR]
    rsS = pd.DataFrame({"t": bS["t"] // NS, "o": bS["o"], "h": bS["h"], "l": bS["l"], "c": bS["c"], "ph": bS["ph"]})
    rsS = rsS[rsS.ph == E.REGULAR]
    out = []
    for r in rows:
        diff_px = r["side"] == "both" and abs(r["tv_entry_px"] - r["port_entry_px"]) > 1e-9
        diff_exit = r["side"] == "both" and r["tv_exit_et"] is not None and r["tv_exit_et"] != r["port_exit_et"]
        diff_ret = r["side"] == "both" and abs(r["tv_ret"] - r["port_ret"]) > 1e-4
        if r["side"] == "both" and not (diff_px or diff_exit or diff_ret):
            continue
        e = pd.Timestamp(r["entry_et"], tz=ET)
        item = {"entry_et": r["entry_et"], "side": r["side"], "kind": [], "evidence": {}}
        if r["side"] != "both":
            item["kind"].append("signal")
            lo, hi = (e - pd.Timedelta(days=4)).value // NS, e.value // NS
            A = _buckets40(tvL[(tvL.t >= lo) & (tvL.t < hi)])
            B = _buckets40(rsL[(rsL.t >= lo) & (rsL.t < hi)])
            J = A.join(B, lsuffix="_tv", rsuffix="_rs", how="inner")
            fl = J[(J.c_tv < J.o_tv) != (J.c_rs < J.o_rs)]
            item["evidence"]["soxl_40min_red_flips_in_prior_4_days"] = [
                {"bucket_et": et(k), "tv_oc": [x.o_tv, x.c_tv], "research_oc": [x.o_rs, x.c_rs],
                 "tv_red": bool(x.c_tv < x.o_tv), "research_red": bool(x.c_rs < x.o_rs)} for k, x in fl.iterrows()]
        else:
            te = e.value // NS
            item["evidence"]["soxs_entry_bar_ohlc"] = {"tv": _bar(tvS, te), "research": _bar(rsS, te)}
            if diff_px:
                item["kind"].append("entry_open_differs")
            for lab, xe in (("tv_exit", r["tv_exit_et"]), ("port_exit", r["port_exit_et"])):
                if xe is None:
                    continue
                xt = pd.Timestamp(xe, tz=ET)
                if xt.strftime("%H:%M") in ("16:00", "13:00"):
                    xt = xt - pd.Timedelta(minutes=5)   # 정규장 차트엔 종가 시각 봉이 없어 직전 봉 종가로 청산
                tt = xt.value // NS
                item["evidence"][f"soxs_bar_at_{lab}_ohlc"] = {"bar_et": et(tt), "tv": _bar(tvS, tt), "research": _bar(rsS, tt)}
            if diff_exit:
                item["kind"].append("exit_time_differs")
            if diff_ret and not diff_exit:
                item["kind"].append("exit_fill_differs(open/close at exit bar)" if not diff_px else "fill_differs")
        item["tv_data_port_reproduces_tv_trade"] = port_tv_ok
        item["cause"] = "data" if port_tv_ok else "unresolved"
        out.append(item)
    return out


def tv_bars5(sym, session):
    tv = tv5(sym)
    loc = pd.to_datetime(tv.t, unit="s", utc=True).dt.tz_convert(ET)
    return {"t": tv.t.to_numpy(np.int64) * NS, "o": tv.o.to_numpy(float), "h": tv.h.to_numpy(float),
            "l": tv.l.to_numpy(float), "c": tv.c.to_numpy(float), "wall": (loc.dt.hour * 60 + loc.dt.minute).to_numpy(np.int64)}


def port_on_tv_data(kst_only, tv_trades_df):
    """포트에 TV 5분봉(SOXL·SOXS) 을 넣어 돌린다(대전제는 연구 yfinance SOXX 일봉 그대로). TV 지표 거래와 같으면 차이는 자료 탓."""
    import r1_pine_port as P
    orig = P.bars5
    P.bars5 = tv_bars5
    try:
        df, open_pos = P.simulate("reg", kst_only=kst_only)
    finally:
        P.bars5 = orig
    for c in ("sig_t", "entry_t", "exit_t"):
        df[c] = (df[c] // NS).astype(np.int64)
    tv = tv_trades_df
    m = tv.merge(df, on="entry_t", how="outer", suffixes=("_tv", "_port"), indicator="side")
    both = m[m.side == "both"]
    exit_ok = (both.exit_t_tv == both.exit_t_port) | both.exit_t_tv.isna()
    ret_ok = (both.ret_tv - both.ret_port).abs() <= 1e-9
    px_ok = (both.entry_px_tv - both.entry_px_port).abs() <= 1e-9
    return {"port_on_tv_n": int(len(df)), "port_on_tv_summary": summarize(df.ret), "tv_indicator_n": int(len(tv)),
            "matched": int(len(both)), "tv_only": int((m.side == "left_only").sum()), "port_only": int((m.side == "right_only").sum()),
            "matched_entry_px_equal": int(px_ok.sum()), "matched_exit_equal": int(exit_ok.sum()),
            "matched_ret_equal_1e-9": int(ret_ok.sum()),
            "max_abs_ret_diff": None if both.empty else float((both.ret_tv - both.ret_port).abs().max()),
            "open_position": None if open_pos is None else {"entry_et": et(open_pos["entry_t"] // NS), "entry_px": open_pos["entry_px"]},
            "diff_rows": [{"entry_et": et(x.entry_t), "side": x.side, "tv_exit": None if pd.isna(x.exit_t_tv) else et(x.exit_t_tv),
                           "port_exit": None if pd.isna(x.exit_t_port) else et(x.exit_t_port),
                           "tv_ret": None if pd.isna(x.ret_tv) else x.ret_tv, "port_ret": None if pd.isna(x.ret_port) else x.ret_port}
                          for x in m.itertuples() if x.side != "both" or not ((x.exit_t_tv == x.exit_t_port or pd.isna(x.exit_t_tv))
                                                                               and abs(x.ret_tv - x.ret_port) <= 1e-9)][:40]}


def main():
    E.set_era("live")
    E.set_cutoff(CUT)
    out = {"script": {"id": "USER;b2587c16e933424bafb957ee7380a048", "version_saved": "2.0",
                      "source_file": "data/derived/analysis/red_run_short_20261207/r1_soxs.pine"},
           "cutoff_et": str(CUT), "start_et": str(START)}
    for key, kst_only, names in (("kst_on_default", True, ["run40_def", "run4h_def"]),
                                 ("kst_off_in6_false", False, ["run40_all", "run1h_all", "run2h_all", "run4h_all"])):
        tv, info = tv_trades(names)
        port, open_pos = port_trades(kst_only)
        cmp_, _ = compare(tv, port)
        runs = info["runs"]
        coarse = runs[names[-1]]
        out[key] = {"tv_runs": {nm: {k: v for k, v in m.items() if k != "changes"} for nm, m in runs.items()},
                    "tv_final_table": {"trades": coarse["n_last"], "cum_pct": coarse["cum_last_pct"],
                                       "last_bar_et": coarse["last_bar_et"],
                                       "all_runs_same_final": all(m["n_last"] == coarse["n_last"] and
                                                                  abs(m["cum_last_pct"] - coarse["cum_last_pct"]) < 1e-9
                                                                  for m in runs.values())},
                    "tv_reconstructed_all": summarize(tv.ret), "tv_reconstructed_n": int(len(tv)),
                    "tv_reconstructed_cum_equals_tv_plot": abs(summarize(tv.ret)["cum_pct"] - coarse["cum_last_pct"]) < 1e-3,
                    "runs_disagree": info["runs_disagree"], "hidden_exit_checks": info["hidden_exit_checks"],
                    "unreconstructable": info["unreconstructable"],
                    "port_all_to_cutoff": summarize(port.ret), "port_open_at_cutoff": None if open_pos is None else
                    {"entry_et": et(open_pos["entry_t"] // NS), "entry_px": open_pos["entry_px"]},
                    "compare": cmp_,
                    "port_on_tv_5min_data": port_on_tv_data(kst_only, tv) if tv5("SOXL") is not None else None,
                    "tv_change_rows": {nm: m["changes"] for nm, m in runs.items()}}
    for key in ("kst_on_default", "kst_off_in6_false"):
        o = out[key]
        ok = o["port_on_tv_5min_data"] is not None and o["port_on_tv_5min_data"]["tv_only"] == 0 and             o["port_on_tv_5min_data"]["port_only"] == 0 and             o["port_on_tv_5min_data"]["matched_ret_equal_1e-9"] == o["port_on_tv_5min_data"]["matched"]
        o["mismatch_attribution"] = attribute(o["compare"]["rows"], ok)
        o["mismatch_kinds"] = pd.Series([k for it in o["mismatch_attribution"] for k in it["kind"]]).value_counts().to_dict()
    out["ohlcv_check"] = ohlcv_check()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    for key in ("kst_on_default", "kst_off_in6_false"):
        o = out[key]
        print(key, "TV final", o["tv_final_table"], "recon", o["tv_reconstructed_n"], o["tv_reconstructed_all"], "port", o["port_all_to_cutoff"])
        print(" disagree", o["runs_disagree"], "hidden", o["hidden_exit_checks"])
        print(" unrec", {k: [b for b in v if "not recoverable" in b["why"] or "entry hidden" in b["why"]] for k, v in o["unreconstructable"].items()})
        c = {k: v for k, v in o["compare"].items() if k not in ("rows",)}
        print(json.dumps(c, ensure_ascii=False, default=float))
        for r in o["compare"]["rows"]:
            if r["side"] != "both" or r["tv_exit_et"] != r["port_exit_et"] or abs((r["tv_ret"] or 0) - (r["port_ret"] or 0)) > 1e-4:
                print("  ", r)
    for key in ("kst_on_default", "kst_off_in6_false"):
        print(key, "mismatch kinds", out[key]["mismatch_kinds"], "n items", len(out[key]["mismatch_attribution"]))
        print(key, "port on TV data:", json.dumps(out[key]["port_on_tv_5min_data"], ensure_ascii=False, default=float)[:3000])
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "buckets40_red_flips_et"} for k, v in out["ohlcv_check"].items()},
                     ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
