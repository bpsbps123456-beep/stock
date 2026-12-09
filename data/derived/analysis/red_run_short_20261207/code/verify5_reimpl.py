"""R1 Pine(r1_soxs.pine) 독립 재구현 검증 (2026-12-09, verify5 독립 재구현 렌즈).

Pine 원문만 읽고 그 while 루프를 파이썬으로 다시 썼다(r1_pine_port.py 는 1단계가 끝나 결과를 저장한 뒤에만 연다).
- 1단계(--phase 1): SOXL·SOXS 5분봉을 Pine 과 같은 순서(시각 오름차순, 같은 시각이면 SOXL 먼저)로 합쳐 상태 기계를 돌린다.
  세계 (a) 24시간 전부, (b) 연장(ph != 0), (c) 정규장(ph == 2). 연구 원장(비용 0%, R1, resolved, 2026-01-02 이후, 순차)과
  (a)를 거래마다 대조한다.
- 2단계(--phase 2): r1_pine_port.simulate('24h'|'ext'|'reg') 와 거래마다 대조한다.
비용 0%(AGENTS.md 연구 보고 규칙). 주문 지시가 아니다.
"""
import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engine as E  # noqa: E402

OUT = HERE.parent / "results" / "verify5_reimpl.json"
REF = HERE.parent.parent / "soxl_soxs_longshort_20261208" / "cache" / "cost0_short_events_main.parquet"
ETZ = ZoneInfo("America/New_York")
KST = ZoneInfo("Asia/Seoul")
MIN = 60_000_000_000
P5 = 5 * MIN
P40 = 40 * MIN
START_T = pd.Timestamp("2026-01-02T01:00:00+00:00").value      # Pine startT 기본값 = 2026-01-01 20:00 ET
CUT = pd.Timestamp("2026-12-07 20:00", tz="America/New_York").value
K_RUN, SL, TP, CAP_N, HS = 2, 0.05, 0.05, 1, 0.0

# Pine 원문에 박힌 휴장·반일장 목록(달력 대조용으로만 쓴다; 계산은 XNYS)
PINE_HOL = [20240101, 20240115, 20240219, 20240329, 20240527, 20240619, 20240704, 20240902, 20241128, 20241225,
            20250101, 20250109, 20250120, 20250217, 20250418, 20250526, 20250619, 20250704, 20250901, 20251127,
            20251225, 20260101, 20260119, 20260216, 20260403, 20260525, 20260619, 20260703, 20260907, 20261126,
            20261225, 20270101, 20270118, 20270215, 20270326, 20270531, 20270618, 20270705, 20270906, 20271125,
            20271224]
PINE_HALF = [20240703, 20241129, 20241224, 20250703, 20251128, 20251224, 20261127, 20261224, 20271126]


# ---------------------------------------------------------------- 달력(XNYS)
def xnys():
    cal = xcals.get_calendar("XNYS", start="2024-01-01", end="2027-12-31")
    sch = cal.schedule
    days = [d.date() for d in sch.index]
    closes = pd.DatetimeIndex(sch["close"]).as_unit("ns").asi8
    return days, closes


DAYS, CLOSES = xnys()
DAY_POS = {d: i for i, d in enumerate(DAYS)}


def calendar_check():
    """Pine 하드코딩 목록 vs XNYS(2024~2027 평일)."""
    allwk = pd.bdate_range("2024-01-01", "2027-12-31")
    trade = set(DAYS)
    hol = sorted(int(d.strftime("%Y%m%d")) for d in allwk if d.date() not in trade)
    half = sorted(int(d.strftime("%Y%m%d")) for d, c in zip(DAYS, CLOSES)
                  if pd.Timestamp(c, tz="UTC").tz_convert(ETZ).hour < 16)
    return {"xnys_holidays_not_in_pine": sorted(set(hol) - set(PINE_HOL)),
            "pine_holidays_not_in_xnys": sorted(set(PINE_HOL) - set(hol)),
            "xnys_halfdays_not_in_pine": sorted(set(half) - set(PINE_HALF)),
            "pine_halfdays_not_in_xnys": sorted(set(PINE_HALF) - set(half))}


def deadline_of(t_entry, n=CAP_N):
    """Pine deadlineOf: 매수일(ET 날짜)이 거래일이고 그날 종가가 매수보다 뒤면 그날, 아니면 다음 거래일 → n 거래일 더 → 종가."""
    d = datetime.fromtimestamp(t_entry / 1e9, ETZ).date()
    i = DAY_POS.get(d)
    if i is None or CLOSES[i] <= t_entry:
        k = int(np.searchsorted(np.array([x.toordinal() for x in DAYS]), d.toordinal(), side="right"))
        i = k
    return int(CLOSES[i + n])


# ---------------------------------------------------------------- 대전제(SOXX 일봉 종가 < EMA20)
def premise_table():
    c = pd.read_parquet(E.CACHE / "daily_yf.parquet")["SOXX"].dropna()
    dates = [pd.Timestamp(str(x)).date() for x in c.index]
    v = c.to_numpy(float)
    ema = E.ema(v, 20)
    known = np.array([int(CLOSES[DAY_POS[d]]) if d in DAY_POS else
                      pd.Timestamp(f"{d} 16:00", tz="America/New_York").value for d in dates], np.int64)
    flag = v < ema
    return known, flag, dates, v, ema


PREM_KNOWN, PREM_FLAG, PREM_DATES, PREM_C, PREM_E = premise_table()


def premise_at(ts):
    j = int(np.searchsorted(PREM_KNOWN, ts, side="right")) - 1
    return bool(PREM_FLAG[j]) if j >= 0 else False


def is_kst(t):
    h = (t // (60 * MIN)) % 24
    return h >= 23 or h < 15


# ---------------------------------------------------------------- 자료
def load(world):
    E.set_era("live")
    E.set_cutoff(pd.Timestamp("2026-12-07 20:00", tz="America/New_York"))
    out = {}
    for sym in ("SOXL", "SOXS"):
        b = E.base5(sym)
        if world == "24h":
            m = np.ones(len(b["t"]), bool)
        elif world == "ext":
            m = b["ph"] != 0
        elif world == "reg":
            m = b["ph"] == 2
        else:
            raise ValueError(world)
        out[sym] = {k: np.asarray(b[k])[m] for k in ("t", "o", "h", "l", "c", "wall")}
    return out


# ---------------------------------------------------------------- Pine while 루프
def simulate(world, data=None):
    d = data or load(world)
    L, S = d["SOXL"], d["SOXS"]
    Lt, Lo, Lc, Lw = L["t"].tolist(), L["o"].tolist(), L["c"].tolist(), L["wall"].tolist()
    St, So, Sh, Sl, Sc, Sw = (S["t"].tolist(), S["o"].tolist(), S["h"].tolist(), S["l"].tolist(),
                              S["c"].tolist(), S["wall"].tolist())
    nL, nS = len(Lt), len(St)
    bStart = None
    bO = bC = None
    run = 0
    pendSig = None
    pendBump = False
    inPos = False
    ePx = eT = dlT = sigOfPos = None
    freeAt = 0
    prevLC = prevLT = prevSC = prevST = None
    trades, signals, buckets = [], [], []
    counts = {"signals_ok": 0, "pend_bump": 0, "pend_late": 0, "pend_notkst": 0, "pend_inpos": 0,
              "pend_freeat": 0, "pend_before_start": 0, "pend_overwritten": 0, "L_0400_collapse": 0,
              "S_0400_collapse": 0, "buckets": 0}

    def finalize(tEnd):
        nonlocal run, bStart, pendSig, pendBump
        r = run + 1 if bC < bO else 0
        prem = premise_at(tEnd)
        kst = is_kst(tEnd)
        ok = r == K_RUN and prem and kst
        counts["buckets"] += 1
        buckets.append((bStart, tEnd, bO, bC, r))
        run = r
        bStart = None
        if r == K_RUN:
            signals.append({"t_sig": tEnd, "premise": prem, "kst": kst, "ok": ok})
        if ok:
            if pendSig is not None:
                counts["pend_overwritten"] += 1
            pendSig = tEnd
            pendBump = False
            counts["signals_ok"] += 1

    i = j = 0
    while i < nL or j < nS:
        tl = Lt[i] if i < nL else None
        ts = St[j] if j < nS else None
        useL = tl is not None and (ts is None or tl <= ts)
        tau = tl if useL else ts
        # (1) 시간으로 칸 닫기
        if bStart is not None and tau >= bStart + P40:
            finalize(bStart + P40)
        if useL:
            o, c, w = Lo[i], Lc[i], Lw[i]
            if w == 240 and prevLC is not None:
                if tau - prevLT <= 480 * MIN:
                    o = prevLC
                else:
                    o = c
                    counts["L_0400_collapse"] += 1
            bs = tau - (w % 40) * MIN
            if bStart is None:
                bStart = bs
                bO = o
            bC = c
            prevLC, prevLT = c, tau
            i += 1
            if tau + P5 >= bStart + P40:
                finalize(bStart + P40)
        else:
            o, h, lo, c, w = So[j], Sh[j], Sl[j], Sc[j], Sw[j]
            if w == 240 and prevSC is not None:
                if tau - prevST <= 480 * MIN:
                    o = prevSC
                else:
                    o = c
                    counts["S_0400_collapse"] += 1
                h, lo = max(o, c), min(o, c)
            # (2) 기한 종가
            if inPos and tau >= dlT:
                px = (o if tau == dlT else prevSC) * (1 - HS)
                r = px / ePx - 1
                trades.append({"t_sig": sigOfPos, "t_entry": eT, "entry_px": ePx, "t_exit": dlT, "t_exit_bar": tau,
                               "exit_px": px, "how": "LOC" if tau == dlT else "LOC_prev", "ret": r})
                inPos = False
                freeAt = dlT
            # (3) 손절·목표
            if inPos and tau > eT:
                stopPx = ePx * (1 - SL)
                tgtPx = ePx * (1 + TP)
                px = None
                if SL > 0 and lo <= stopPx:
                    px, how = min(o, stopPx) * (1 - HS), "SL"
                elif TP > 0 and h >= tgtPx * (1 + max(0.0002, HS)):
                    px, how = max(o, tgtPx), "TP"
                if px is not None:
                    r = px / ePx - 1
                    trades.append({"t_sig": sigOfPos, "t_entry": eT, "entry_px": ePx, "t_exit": tau + P5,
                                   "t_exit_bar": tau, "exit_px": px, "how": how, "ret": r})
                    inPos = False
                    freeAt = tau + P5
            # (4) 매수
            if pendSig is not None and tau >= pendSig:
                if w == 240 and not pendBump:
                    pendBump = True
                    counts["pend_bump"] += 1
                else:
                    if tau - pendSig > 15 * MIN:
                        counts["pend_late"] += 1
                    elif not is_kst(tau):
                        counts["pend_notkst"] += 1
                    elif inPos:
                        counts["pend_inpos"] += 1
                    elif tau < freeAt:
                        counts["pend_freeat"] += 1
                    elif tau < START_T:
                        counts["pend_before_start"] += 1
                    else:
                        inPos = True
                        ePx = o * (1 + HS)
                        eT = tau
                        dlT = deadline_of(tau, CAP_N)
                        sigOfPos = pendSig
                    pendSig = None
                    pendBump = False
            prevSC, prevST = c, tau
            j += 1
    open_pos = {"t_sig": sigOfPos, "t_entry": eT, "entry_px": ePx, "deadline": dlT} if inPos else None
    tr = [t for t in trades if t["t_exit"] <= CUT]
    simulate.last_buckets = buckets
    return tr, signals, counts, open_pos


def bucket_check(world, buckets):
    """내 40분 칸(시작·끝·시가·종가·연속 수) vs 연구 엔진 E.bars('SOXL', 40, mode) — 같은 자료 세계."""
    b = E.bars("SOXL", 40, world)
    run = E.run_length(E.red_mask(b, "co"))
    ref = {int(e): (int(s), float(o), float(c), int(k)) for s, e, o, c, k in
           zip(b["start"].to_numpy(), b["end"].to_numpy(), b["open"].to_numpy(), b["close"].to_numpy(), run)}
    mine = {int(e): (int(s), float(o), float(c), int(k)) for s, e, o, c, k in buckets}
    diff_open, diff_red, diff_run, diff_start = [], [], [], []
    for e, (s, o, c, k) in mine.items():
        if e not in ref:
            continue
        rs, ro, rc, rk = ref[e]
        if rs != s:
            diff_start.append(e)
        if abs(ro - o) > 1e-9 or abs(rc - c) > 1e-9:
            diff_open.append(e)
        if (c < o) != (rc < ro):
            diff_red.append(e)
        if k != rk:
            diff_run.append(e)
    return {"n_mine": len(mine), "n_ref": len(ref), "only_mine": len(set(mine) - set(ref)),
            "only_ref": len(set(ref) - set(mine)), "start_differs": len(diff_start),
            "ohlc_differs": len(diff_open), "red_differs": len(diff_red), "run_differs": len(diff_run),
            "ohlc_differs_et": [et_str(e - P40) for e in diff_open[:20]],
            "red_differs_et": [et_str(e - P40) for e in diff_red[:20]],
            "run_differs_first_et": [et_str(e - P40) for e in diff_run[:10]]}


def signal_check(signals, ref_full):
    """내 R1 신호(정확히 2연속·대전제·한국 시간) vs 연구 사건표(체결 가능 사건만, 2025-09-02 세션부터)."""
    r = ref_full[ref_full.rule == "R1"]
    ref_sig = set(int(x) for x in r.t_sig.values)
    t0 = int(r.t_sig.min())
    S = E.base5("SOXS")
    st, sw = S["t"], S["wall"]

    def fillable(ts):
        j = int(np.searchsorted(st, ts, side="left"))
        if j < len(st) and sw[j] == 240:
            j += 1
        return j < len(st) and st[j] - ts <= 15 * MIN and is_kst(int(st[j]))

    mine_ok = set(s["t_sig"] for s in signals if s["ok"] and s["t_sig"] >= t0 and fillable(s["t_sig"]))
    return {"ref_events": len(ref_sig), "mine_ok_signals_since_ref_start": len(mine_ok),
            "ref_events_missing_in_mine": [kst_str(x) for x in sorted(ref_sig - mine_ok)],
            "mine_signals_not_in_ref_count": len(mine_ok - ref_sig),
            "mine_signals_not_in_ref_kst": [kst_str(x) for x in sorted(mine_ok - ref_sig)]}


# ---------------------------------------------------------------- 성과·표기
def kst_str(t):
    return pd.Timestamp(int(t), tz="UTC").tz_convert(KST).strftime("%Y-%m-%d %H:%M") if t is not None and t >= 0 else None


def et_str(t):
    return pd.Timestamp(int(t), tz="UTC").tz_convert(ETZ).strftime("%Y-%m-%d %H:%M") if t is not None and t >= 0 else None


def stats(rets):
    r = np.asarray(rets, float)
    if len(r) == 0:
        return {"n": 0}
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(min(0.0, (eq / peak - 1).min()))
    return {"n": int(len(r)), "compound_pct": float((eq[-1] - 1) * 100), "win_rate_pct": float((r > 0).mean() * 100),
            "mdd_pct": mdd * 100, "mean_pct": float(r.mean() * 100),
            "n_sl": None, "n_tp": None, "n_loc": None}


def tstats(tr):
    s = stats([t["ret"] for t in tr])
    s["n_sl"] = sum(t["how"] == "SL" for t in tr)
    s["n_tp"] = sum(t["how"] == "TP" for t in tr)
    s["n_loc"] = sum(t["how"].startswith("LOC") for t in tr)
    return s


def reference():
    d = pd.read_parquet(REF)
    r = d[(d.rule == "R1") & d.resolved & (d.session_date >= "2026-01-02")].reset_index(drop=True)
    take = E.sequential(r.t_entry.values, r.t_exit.values, r.ret.values)
    return r, r[take].reset_index(drop=True)


def compare(mine, ref_seq, ref_all, my_signals, tol=1e-9):
    """mine: 거래 dict 목록, ref_seq: 연구 순차 원장 DataFrame. 매수 시각으로 맞춘다."""
    ref_by = {int(t): k for k, t in enumerate(ref_seq.t_entry.values)}
    my_by = {int(t["t_entry"]): t for t in mine}
    ref_all_by = {int(t): k for k, t in enumerate(ref_all.t_entry.values)}
    sig_set = {s["t_sig"]: s for s in my_signals}
    full = 0
    rows = []
    for te, t in my_by.items():
        if te in ref_by:
            rr = ref_seq.iloc[ref_by[te]]
            same_exit = int(rr.t_exit) == int(t["t_exit"])
            same_ret = abs(float(rr.ret) - t["ret"]) < tol
            if same_exit and same_ret:
                full += 1
            else:
                rows.append({"kind": "exit_or_ret_differs", "entry_kst": kst_str(te), "entry_et": et_str(te),
                             "mine_exit_kst": kst_str(t["t_exit"]), "ref_exit_kst": kst_str(int(rr.t_exit)),
                             "mine_ret": t["ret"], "ref_ret": float(rr.ret), "mine_how": t["how"],
                             "ref_how": rr.exit_how, "mine_entry_px": t["entry_px"], "ref_entry_px": float(rr.epx)})
        else:
            k = ref_all_by.get(te)
            rows.append({"kind": "only_mine", "entry_kst": kst_str(te), "entry_et": et_str(te),
                         "sig_kst": kst_str(t["t_sig"]), "mine_exit_kst": kst_str(t["t_exit"]), "mine_ret": t["ret"],
                         "mine_how": t["how"],
                         "in_ref_event_table": k is not None,
                         "ref_event_resolved_ret": (float(ref_all.ret.iat[k]) if k is not None else None)})
    for te, k in ref_by.items():
        if te not in my_by:
            rr = ref_seq.iloc[k]
            ts = int(rr.t_sig)
            rows.append({"kind": "only_ref", "entry_kst": kst_str(te), "entry_et": et_str(te), "sig_kst": kst_str(ts),
                         "ref_exit_kst": kst_str(int(rr.t_exit)), "ref_ret": float(rr.ret), "ref_how": rr.exit_how,
                         "mine_has_signal": ts in sig_set,
                         "mine_signal_ok": (sig_set[ts]["ok"] if ts in sig_set else None)})
    rows.sort(key=lambda x: x["entry_kst"])
    return {"matched_entry": len(set(my_by) & set(ref_by)), "matched_full": full, "n_mine": len(my_by),
            "n_ref": len(ref_by), "mismatches": rows}


def serial(tr):
    return [{**t, "entry_kst": kst_str(t["t_entry"]), "exit_kst": kst_str(t["t_exit"]),
             "sig_kst": kst_str(t["t_sig"])} for t in tr]


# ---------------------------------------------------------------- 1단계
def phase1():
    res = {"calendar_check": calendar_check(), "worlds": {}}
    ref_all, ref_seq = reference()
    res["reference"] = {"n": int(len(ref_seq)), "compound_pct": float((np.prod(1 + ref_seq.ret) - 1) * 100),
                        "stats": stats(ref_seq.ret.values), "n_events_resolved_2026": int(len(ref_all))}
    for w in ("24h", "ext", "reg"):
        tr, sig, cnt, op = simulate(w)
        res["worlds"][w] = {"stats": tstats(tr), "counts": cnt, "open_position_at_end": op and {
            k: (kst_str(v) if k.startswith("t_") or k == "deadline" else v) for k, v in op.items()},
            "n_signals_k2": len(sig), "n_signals_ok": sum(s["ok"] for s in sig), "trades": serial(tr)}
        res["worlds"][w]["bucket_check_vs_engine_bars"] = (bucket_check(w, simulate.last_buckets)
                                                          if w in ("24h", "ext") else "n/a (engine reg grid = 09:30 anchor)")
        if w == "24h":
            res["vs_reference_24h"] = compare(tr, ref_seq, ref_all, sig)
            full = pd.read_parquet(REF)
            res["signal_check_24h"] = signal_check(sig, full)
            # 연구 원장에서 끝에 남은 거래 3건이 왜 빠졌는지: 연구는 기한(C1 종가)이 자료 끝 뒤면 손절·목표가 먼저 났어도 미결
            r = full[(full.rule == "R1")]
            extra = []
            for m in res["vs_reference_24h"]["mismatches"]:
                if m["kind"] != "only_mine":
                    continue
                te = pd.Timestamp(m["entry_et"], tz="America/New_York").value
                row = r[r.t_entry == te]
                extra.append({"entry_kst": m["entry_kst"], "ref_rows": int(len(row)),
                              "ref_resolved": (bool(row.resolved.iat[0]) if len(row) else None),
                              "ref_exit_how": (row.exit_how.iat[0] if len(row) else None),
                              "ref_deadline_kst": (kst_str(int(row.t_deadline.iat[0])) if len(row) else None),
                              "cutoff_kst": kst_str(CUT)})
            res["vs_reference_24h"]["only_mine_diagnosis"] = extra
            m169 = [t for t in tr if t["t_entry"] in set(int(x) for x in ref_seq.t_entry.values)]
            res["vs_reference_24h"]["stats_on_matched"] = tstats(m169)
        print(w, res["worlds"][w]["stats"], cnt)
        print("  buckets:", res["worlds"][w]["bucket_check_vs_engine_bars"])
    print("signals:", res["signal_check_24h"])
    print("vs ref:", {k: v for k, v in res["vs_reference_24h"].items() if k != "mismatches"})
    for m in res["vs_reference_24h"]["mismatches"]:
        print(m)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", OUT)


# ---------------------------------------------------------------- 2단계(1단계 결과 저장 뒤에만 r1_pine_port 를 연다)
def phase2():
    res = json.loads(OUT.read_text(encoding="utf-8"))
    import r1_pine_port as P   # noqa: E402  (1단계 뒤에만)
    E.set_era("live")
    E.set_cutoff(pd.Timestamp("2026-12-07 20:00", tz="America/New_York"))
    out = {}
    for w in ("24h", "ext", "reg"):
        df, op = P.simulate(w)
        df = df[df.exit_t <= CUT].reset_index(drop=True) if len(df) else df
        port = {}
        for x in df.itertuples():
            te = int(x.exit_t) + (0 if x.how == "LOC" else P5)     # 손절·목표는 봉 끝(+5분) 관례로 맞춘다
            port[int(x.entry_t)] = {"t_sig": int(x.sig_t), "t_exit": te, "ret": float(x.ret), "how": x.how,
                                    "entry_px": float(x.entry_px), "exit_px": float(x.exit_px)}
        mine = {int(t["t_entry"]): t for t in res["worlds"][w]["trades"]}
        both = sorted(set(mine) & set(port))
        diffs = []
        full = 0
        maxd = 0.0
        for te in both:
            a, b = mine[te], port[te]
            how_a = "LOC" if a["how"].startswith("LOC") else a["how"]
            d = abs(a["ret"] - b["ret"])
            maxd = max(maxd, d)
            same = (a["t_exit"] == b["t_exit"] and d < 1e-12 and how_a == b["how"] and a["t_sig"] == b["t_sig"]
                    and abs(a["entry_px"] - b["entry_px"]) < 1e-12 and abs(a["exit_px"] - b["exit_px"]) < 1e-12)
            if same:
                full += 1
            else:
                diffs.append({"kind": "differs", "entry_kst": kst_str(te), "mine": {**a}, "port": b})
        for te in sorted(set(mine) - set(port)):
            diffs.append({"kind": "only_mine", "entry_kst": kst_str(te), "mine_ret": mine[te]["ret"]})
        for te in sorted(set(port) - set(mine)):
            diffs.append({"kind": "only_port", "entry_kst": kst_str(te), "port_ret": port[te]["ret"]})
        ps = stats([port[k]["ret"] for k in sorted(port)])
        out[w] = {"n_mine": len(mine), "n_port": len(port), "matched_entry": len(both), "matched_full": full,
                  "max_abs_ret_diff": maxd, "port_stats": ps, "mine_stats": res["worlds"][w]["stats"],
                  "port_open_position": (None if op is None else {"entry_kst": kst_str(op["entry_t"])}),
                  "differences": diffs}
        print(w, {k: v for k, v in out[w].items() if k != "differences"})
        for dd in diffs[:10]:
            print("  ", dd)
    res["vs_r1_pine_port"] = out
    # 민감도(참고): 5분 차트에서 SOXS 봉이 없는 시각의 SOXL 하위 봉이 차트 봉에 안 붙어 버려진다고 가정한 최악 경우
    d = load("24h")
    keep = np.isin(d["SOXL"]["t"], d["SOXS"]["t"])
    d2 = {"SOXL": {k: v[keep] for k, v in d["SOXL"].items()}, "SOXS": d["SOXS"]}
    tr2, _, _, _ = simulate("24h", d2)
    ref_all, ref_seq = reference()
    cmp2 = compare(tr2, ref_seq, ref_all, [])
    res["sensitivity_5m_chart_drop_soxl_without_soxs_bar"] = {
        "soxl_bars_dropped": int((~keep).sum()), "soxl_bars_total": int(len(keep)), "stats": tstats(tr2),
        "vs_reference_matched_full": cmp2["matched_full"], "vs_reference_n_ref": cmp2["n_ref"],
        "mismatch_count": len(cmp2["mismatches"])}
    print("sens:", res["sensitivity_5m_chart_drop_soxl_without_soxs_bar"])
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("saved", OUT)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=1)
    a = ap.parse_args()
    if a.phase == 1:
        phase1()
    else:
        phase2()
