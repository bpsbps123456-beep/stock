"""soxs_low_rebound.pine을 1분봉 위에서 쓰인 순서 그대로 돌려 연구 거래(hold.py·maxpoint_trades.csv)와 맞춘다.

Pine 순서(봉마다): 1) 청산(세션 번호 올리기 전 sessIdx) → 2) newDay면 sessIdx+1·달리는 저점 초기화, 아니면 정규장 새 저점 →
3) 직전 봉 신호면 이번 봉 시가 진입(정규장·newDay 아님) → enterNext 끔 → 4) 봉 종가 확정 신호(보유 중이면 건너뜀).
inReg = 봉 시작이 ET 09:30~15:59(달력과 무관, Pine time(…, "0930-1600") 그대로). 차트 두 가지:
  ext = SIP 전체 봉(04:00~20:00 ET, 12/7부터 야간 봉 포함), rth = XNYS 정규장 봉만(반일장은 13:00 전까지, TradingView RTH 차트와 같음).
신호는 진입일 2026-07-01~12-09만 받는다(6/24부터 돌려 상태를 데운다). 자료 끝 뒤에 청산될 자리는 '미청산'으로 둔다.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/pine_mirror.py   → verify/pine_mirror.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "code"))
import hold as Hd  # noqa: E402

ET = "America/New_York"
WARM = "2026-06-24"
WIN = (20260701, 20261209)
EXIT_PINE = {"C0": "그날 종가", "A0": "애프터 끝(20:00 ET)", "O1": "다음 날 시가", "C1": "다음 날 종가"}
SETTINGS = [(120, 4.0, "C1"), (60, 6.0, "C1"), (90, 6.0, "C0"), (60, 6.0, "A0"), (120, 4.0, "O1")]
OUT = HERE / "pine_mirror.json"


def tag(W, x, e):
    return f"W{W}_X{x:g}|{e}"


# ───────────────────────── 차트 봉 ─────────────────────────

def sip():
    d = pd.read_parquet(Hd.COMBINED)
    d = d[d["feed"] == "sip"].sort_values("start").drop_duplicates("start").reset_index(drop=True)
    return d[d["start"] >= pd.Timestamp(WARM, tz=ET).tz_convert("UTC")].reset_index(drop=True)


def chart(d, variant):
    if variant == "rth":
        import exchange_calendars as xc
        s = xc.get_calendar("XNYS").schedule.loc[WARM:str(d["start"].dt.tz_convert(ET).dt.date.max())]
        ns = d["start"].dt.as_unit("ns").astype("int64").to_numpy()
        keep = np.zeros(len(d), bool)
        for o, c in zip(s["open"].dt.as_unit("ns").astype("int64"), s["close"].dt.as_unit("ns").astype("int64")):
            a, b = np.searchsorted(ns, [o, c])
            keep[a:b] = True
        d = d[keep].reset_index(drop=True)
    et = d["start"].dt.tz_convert(ET)
    return dict(n=len(d), et=et.dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                o=d["open"].to_numpy(float), h=d["high"].to_numpy(float), l=d["low"].to_numpy(float),
                c=d["close"].to_numpy(float), hh=et.dt.hour.to_numpy(), mm=et.dt.minute.to_numpy(),
                dkey=(et.dt.year * 10000 + et.dt.month * 100 + et.dt.day).to_numpy())


# ───────────────────────── Pine 거울 ─────────────────────────

def simulate(B, winMin, xPct, e, gate=True):
    exitSel = EXIT_PINE[e]
    sessIdx, runLow, lowMin, fired, enterNext, posOpen = 0, math.nan, None, False, False, False
    entryPx, entrySess, entryDate, ahLast = math.nan, None, None, math.nan
    cur = None
    trades, signals = [], []
    o, h, l, c, hh, mm, dk, et = B["o"], B["h"], B["l"], B["c"], B["hh"], B["mm"], B["dkey"], B["et"]
    prev_in, prev_dk = False, None
    for t in range(B["n"]):
        tod = hh[t] * 60 + mm[t]
        inReg = 570 <= tod < 960
        minsOpen = (hh[t] - 9) * 60 + mm[t] - 30
        dkey = int(dk[t])
        newDay = inReg and ((not prev_in) or dkey != prev_dk)
        endedSess = prev_in and ((not inReg) or newDay)
        # 1) 청산
        exitPx, src = math.nan, None
        if posOpen:
            if exitSel == "그날 종가" and endedSess and sessIdx == entrySess:
                exitPx, src = c[t - 1], et[t - 1] + " close"
            elif exitSel == "다음 날 종가" and endedSess and sessIdx == entrySess + 1:
                exitPx, src = c[t - 1], et[t - 1] + " close"
            elif exitSel == "다음 날 시가" and newDay and sessIdx == entrySess:
                exitPx, src = o[t], et[t] + " open"
            elif exitSel == "애프터 끝(20:00 ET)":
                if dkey != entryDate or hh[t] >= 20:
                    exitPx, src = ahLast, cur["ah_src"]
                else:
                    ahLast = c[t]
                    cur["ah_src"] = et[t] + " close"
        if not math.isnan(exitPx):
            cur.update(exit_px=float(exitPx), exit_src=src, exit_bar=et[t], r=float(exitPx / entryPx - 1))
            trades.append(cur)
            cur, posOpen = None, False
        # 2) 새 정규장 세션·달리는 저점
        if newDay:
            sessIdx += 1
            runLow, lowMin, fired = l[t], minsOpen, False
        elif inReg and not math.isnan(runLow) and l[t] < runLow:
            runLow, lowMin = l[t], minsOpen
        # 3) 직전 봉 신호 → 이번 봉 시가 진입
        if enterNext and inReg and not newDay:
            posOpen, entryPx, entrySess, entryDate, ahLast = True, o[t], sessIdx, dkey, c[t]
            cur = dict(date=f"{dkey // 10000}-{dkey // 100 % 100:02d}-{dkey % 100:02d}", entry_et=et[t][11:],
                       entry_px=float(o[t]), signal_et=sig_t, low=float(sig_low), low_min=int(sig_lm),
                       ah_src=et[t] + " close")
        enterNext = False
        # 4) 신호(봉 종가 확정)
        trig = runLow * (1 + xPct / 100)
        armed = inReg and not fired and not math.isnan(runLow) and lowMin <= winMin - 1
        sigNow = armed and c[t] >= trig and minsOpen <= 388
        if sigNow and gate and not (WIN[0] <= dkey <= WIN[1]):
            fired = True            # 창 밖 날 신호는 받지 않는다(상태만 데움)
            sigNow = False
        if sigNow:
            fired = True
            signals.append(dict(date=et[t][:10], et=et[t][11:], low=float(runLow), low_min=int(lowMin),
                                skipped=bool(posOpen)))
            if not posOpen:
                enterNext = True
                sig_t, sig_low, sig_lm = et[t][11:], runLow, lowMin
        prev_in, prev_dk = inReg, dkey
    open_pos = None
    if posOpen:
        open_pos = dict(cur, mark_px=float(c[B["n"] - 1]), mark_bar=et[B["n"] - 1],
                        mark_r=float(c[B["n"] - 1] / entryPx - 1))
    return trades, signals, open_pos


# ───────────────────────── 연구 거래 ─────────────────────────

def research(D, W, x, e):
    X = x / 100
    ev = Hd.detect(D, X, W)
    df = Hd.outcomes(D, ev, exits=(e,))
    ds = Hd.dstr(df["date"])
    kk = Hd.kept(ds, df["next_date"].to_numpy(), e)
    t0 = pd.Series(pd.to_datetime(D["open_ns"][df["day"].to_numpy()], utc=True))
    sig_et = (t0 + pd.to_timedelta(df["sig"].to_numpy(), "min")).dt.tz_convert(ET).dt.strftime("%H:%M").to_numpy()
    ent_et = (t0 + pd.to_timedelta(df["j"].to_numpy(), "min")).dt.tz_convert(ET).dt.strftime("%H:%M").to_numpy()
    ex = D["EX"][e][df["day"].to_numpy()]
    allsig = [dict(date=ds[i], signal_et=sig_et[i], entry_et=ent_et[i], kept=bool(kk[i])) for i in range(len(df))]
    trades = [dict(date=ds[i], signal_et=sig_et[i], entry_et=ent_et[i], entry_px=float(df["p0"].iloc[i]),
                   exit_px=float(ex[i]), r=float(df[f"R_{e}"].iloc[i]), low=float(df["low"].iloc[i]),
                   low_min=int(df["lowbar"].iloc[i]), next_date=str(df["next_date"].iloc[i]))
              for i in range(len(df)) if kk[i]]
    return trades, allsig


def cum(rs):
    return float(np.prod([1 + r for r in rs]) - 1) if rs else 0.0


# ───────────────────────── 비교 ─────────────────────────

def compare(rt, rsig, pt, psig, popen, D, e, variant):
    rd = {t["date"]: t for t in rt}
    pd_ = {t["date"]: t for t in pt}
    if popen:
        pd_open = {popen["date"]: popen}
    else:
        pd_open = {}
    rsig_d = {s["date"]: s for s in rsig}
    psig_d = {s["date"]: s for s in psig}
    half = {"2026-11-27", "2026-12-24"}
    dropped = set(D["dropped"])
    matched = sorted(set(rd) & set(pd_))
    rows = []
    for d in matched:
        a, b = rd[d], pd_[d]
        rows.append(dict(date=d, sig_same=a["signal_et"] == b["signal_et"], entry_same=a["entry_et"] == b["entry_et"],
                         entry_diff=b["entry_px"] - a["entry_px"], exit_research=a["exit_px"], exit_pine=b["exit_px"],
                         exit_src_pine=b["exit_src"], exit_diff=b["exit_px"] - a["exit_px"],
                         r_research=a["r"], r_pine=b["r"], r_diff=b["r"] - a["r"]))

    def prev_trade(trs, d):
        p = [t for t in trs if t["date"] < d]
        return p[-1] if p else None

    reasons = []
    for d in sorted(set(rd) - set(pd_)):
        if d in pd_open:
            reasons.append(dict(date=d, side="research_only", code="pine_open_at_data_end",
                                why=f"Pine도 같은 날 진입했지만 청산 봉이 자료 끝 뒤라 미청산(표시가 {pd_open[d]['mark_px']:.4g})"))
            continue
        ps = psig_d.get(d)
        if ps and ps["skipped"]:
            pv = prev_trade(pt, d)
            why = f"Pine은 {ps['et']} 신호를 보유 중이라 건너뜀(직전 Pine 진입 {pv['date']}, 청산 봉 {pv['exit_bar']})"
            if pv and pv["date"] not in rd:
                why += f"; 그 진입 {pv['date']}는 연구에 없는 거래"
            elif pv:
                why += "; 청산 시점이 연구보다 늦음"
            reasons.append(dict(date=d, side="research_only", code="pine_holding", why=why))
        elif ps:
            reasons.append(dict(date=d, side="research_only", code="pine_signal_no_entry",
                                why=f"Pine 신호 {ps['et']}이 있으나 다음 봉 진입 없음"))
        else:
            reasons.append(dict(date=d, side="research_only", code="pine_no_signal",
                                why=f"Pine 신호 없음(연구 신호 {rd[d]['signal_et']})"))
    for d in sorted(set(pd_) - set(rd)):
        rs = rsig_d.get(d)
        if d in half:
            why = (f"반일장: 연구는 반일장 진입일을 뺀다(D 제외). Pine 신호 {pd_[d]['signal_et']} 진입 {pd_[d]['entry_et']}"
                   + (", ext 차트는 13:00~15:59 애프터 봉도 정규장으로 셈" if variant == "ext" else ""))
            reasons.append(dict(date=d, side="pine_only", code="half_day", why=why))
        elif d in dropped:
            reasons.append(dict(date=d, side="pine_only", code="research_dropped_day", why="연구 D에서 뺀 날(봉 수 부족 등)"))
        elif rs and not rs["kept"]:
            pv = prev_trade(rt, d)
            why = f"연구는 {rs['signal_et']} 신호를 한 자리 규칙으로 건너뜀(직전 연구 진입 {pv['date'] if pv else '-'})"
            if pv and pv["date"] not in pd_:
                why += f"; 그 진입 {pv['date']}는 Pine에 없는 거래"
            reasons.append(dict(date=d, side="pine_only", code="research_holding", why=why))
        elif rs:
            reasons.append(dict(date=d, side="pine_only", code="research_signal_kept_but_missing", why="확인 필요"))
        else:
            reasons.append(dict(date=d, side="pine_only", code="research_no_signal",
                                why=f"연구 신호 없음(Pine 신호 {pd_[d]['signal_et']})"))
    ed = [abs(r["entry_diff"]) for r in rows]
    xd = [abs(r["exit_diff"]) for r in rows]
    rdf = [abs(r["r_diff"]) for r in rows]
    only = {u["date"] for u in reasons if u["side"] == "pine_only"}
    return dict(
        research_trades=len(rt), pine_trades=len(pt), pine_open=popen,
        research_cum=cum([t["r"] for t in rt]), pine_cum=cum([t["r"] for t in pt]),
        pine_only_r={t["date"]: t["r"] for t in pt if t["date"] in only},
        pine_cum_wo_pine_only=cum([t["r"] for t in pt if t["date"] not in only]),
        mean_r_diff=float(np.mean([r["r_diff"] for r in rows])) if rows else 0.0,
        r_diff_pos=int(sum(r["r_diff"] > 1e-12 for r in rows)), r_diff_neg=int(sum(r["r_diff"] < -1e-12 for r in rows)),
        matched=len(matched), sig_time_same=int(sum(r["sig_same"] for r in rows)),
        entry_px_same=int(sum(abs(r["entry_diff"]) < 1e-9 for r in rows)),
        exit_px_same=int(sum(abs(r["exit_diff"]) < 1e-9 for r in rows)),
        max_abs_entry_diff=max(ed) if ed else 0.0, max_abs_exit_diff=max(xd) if xd else 0.0,
        mean_abs_r_diff=float(np.mean(rdf)) if rdf else 0.0, max_abs_r_diff=max(rdf) if rdf else 0.0,
        matched_cum_research=cum([r["r_research"] for r in rows]), matched_cum_pine=cum([r["r_pine"] for r in rows]),
        exit_mismatch=[r for r in rows if abs(r["exit_diff"]) >= 1e-9],
        entry_mismatch=[r for r in rows if abs(r["entry_diff"]) >= 1e-9 or not r["sig_same"]],
        unmatched=reasons)


def main():
    Hd.raw = lambda: pd.read_parquet(Hd.COMBINED)     # 캐시를 다시 쓰지 않고 읽기만
    D = Hd.load()
    raw_bars = sip()
    charts = {v: chart(raw_bars, v) for v in ("ext", "rth")}
    # 기본 설정 연구 거래: maxpoint_trades.csv와 hold 재계산이 같은지
    mp = pd.read_csv(ROOT / "results/maxpoint_trades.csv")
    rt_def, _ = research(D, 120, 4.0, "C1")
    csv_check = dict(rows=len(mp), hold_rows=len(rt_def),
                     same_dates=bool(list(mp["date"]) == [t["date"] for t in rt_def]),
                     max_abs_r_diff=float(np.max(np.abs(mp["R_C1"].to_numpy() - np.array([t["r"] for t in rt_def]))))
                     if len(mp) == len(rt_def) else None,
                     max_abs_p0_diff=float(np.max(np.abs(mp["p0"].to_numpy() - np.array([t["entry_px"] for t in rt_def]))))
                     if len(mp) == len(rt_def) else None)
    out = dict(meta=dict(data=str(Hd.COMBINED.relative_to(Hd.REPO)), warm_start=WARM, window=list(WIN),
                         bars={v: B["n"] for v, B in charts.items()}, last_bar={v: B["et"][-1] for v, B in charts.items()},
                         default_csv_check=csv_check), settings={})
    summary = []
    for W, x, e in SETTINGS:
        rt, rsig = research(D, W, x, e)      # 기본 설정도 hold 재계산을 쓴다(CSV는 6자리 반올림, 위 csv_check로 같음 확인)
        res =dict(research=dict(trades=rt, cum=cum([t["r"] for t in rt]), n=len(rt)))
        for v, B in charts.items():
            pt, psig, popen = simulate(B, W, x, e)
            pt_u, _, _ = simulate(B, W, x, e, gate=False)
            pt_u = [t for t in pt_u if WIN[0] <= int(t["date"].replace("-", "")) <= WIN[1]]
            cmpd = compare(rt, rsig, pt, psig, popen, D, e, v)
            cmpd["ungated_same_trades"] = [t["date"] for t in pt_u] == [t["date"] for t in pt]
            res[v] = dict(trades=pt, signals=psig, compare=cmpd)
            summary.append(dict(setting=tag(W, x, e), chart=v, research_n=len(rt), pine_n=len(pt),
                                matched=cmpd["matched"], research_cum=cmpd["research_cum"], pine_cum=cmpd["pine_cum"],
                                pine_cum_wo_pine_only=cmpd["pine_cum_wo_pine_only"],
                                sig_same=cmpd["sig_time_same"], entry_px_same=cmpd["entry_px_same"],
                                exit_px_same=cmpd["exit_px_same"], mean_r_diff=cmpd["mean_r_diff"],
                                max_abs_r_diff=cmpd["max_abs_r_diff"],
                                unmatched=[(u["date"], u["side"], u["code"]) for u in cmpd["unmatched"]],
                                pine_open=(popen or {}).get("date"), ungated_same=cmpd["ungated_same_trades"]))
        out["settings"][tag(W, x, e)] = res
    out["summary"] = summary
    out["explain"] = dict(
        entries="연구 진입일·신호 분·진입가가 다섯 설정·두 차트 모두 연구 거래 전부와 같다(연구에만 있는 거래 0건).",
        half_day=("Pine에만 있는 거래는 모두 2026-11-27(반일장) 하나다. 연구는 반일장을 진입일에서 뺀다. C1 설정은 11/25 자리를 "
                  "11/27 종가까지 들고 있어 그날 신호를 건너뛰므로 생기지 않는다. 빼면 Pine 누적 = pine_cum_wo_pine_only."),
        close_px=("C0·C1 청산가: Pine은 정규장 마지막 1분봉(15:59) 종가 close[1], 연구는 종가 경매가(16:00 시작 봉 시가). "
                  "ext 차트는 반일장 13:00~15:59 애프터 봉도 inReg라 11/27 '종가'가 15:59 애프터 봉 종가(54.22, 연구 52.94)."),
        a0_rth="RTH 차트에는 애프터 봉이 없어 '애프터 끝' 청산가 = 그날 15:59 봉 종가(연구 A0와 다름). ext 차트는 연구와 같다.",
        o1="O1 청산가는 두 차트 모두 연구와 같다(다음 정규장 첫 봉 시가).")
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print(json.dumps(csv_check, ensure_ascii=False))
    for s in summary:
        print(json.dumps(s, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()
