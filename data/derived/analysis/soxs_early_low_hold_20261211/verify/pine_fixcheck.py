"""고친 Pine(반일장 13:00 마감·반일장 진입 안 함·종가 시각 봉 시가를 종가로)의 파이썬 미러 vs 연구 거래 — 연장 시간(ext)·정규장만(rth) 차트."""
import math, sys, inspect, textwrap
from pathlib import Path
REPO = Path(r"C:/Users/geunt/OneDrive/Desktop/주식")
sys.path.insert(0, str(REPO / "data/derived/analysis/soxs_early_low_hold_20261211/verify"))
import pine_mirror as PM
import pandas as pd

def is_half(dkey, dow):
    mon, dom = dkey // 100 % 100, dkey % 100
    return (mon == 11 and dow == 4 and 23 <= dom <= 29) or (mon == 12 and dom == 24) or (mon == 7 and dom == 3)

def simulate_fix(B, winMin, xPct, e):
    exitSel = PM.EXIT_PINE[e]
    sessIdx, runLow, lowMin, fired, enterNext, posOpen = 0, math.nan, None, False, False, False
    entryPx = entrySess = entryDate = None; ahLast = math.nan; cur = None; trades = []
    o, h, l, c, hh, mm, dk, et = B["o"], B["h"], B["l"], B["c"], B["hh"], B["mm"], B["dkey"], B["et"]
    dow = pd.to_datetime(pd.Series(et).str[:10]).dt.dayofweek.to_numpy()
    prev_in, prev_dk = False, None
    for t in range(B["n"]):
        tod = hh[t] * 60 + mm[t]
        dkey = int(dk[t]); half = is_half(dkey, dow[t])
        endMin = 780 if half else 960
        inReg = 570 <= tod < endMin
        minsOpen = (hh[t] - 9) * 60 + mm[t] - 30
        newDay = inReg and ((not prev_in) or dkey != prev_dk)
        endedSess = prev_in and ((not inReg) or newDay)
        exitPx = math.nan
        closePx = o[t] if (not inReg and tod == endMin) else c[t - 1]
        if posOpen:
            if exitSel == "그날 종가" and endedSess and sessIdx == entrySess:
                exitPx = closePx
            elif exitSel == "다음 날 종가" and endedSess and sessIdx == entrySess + 1:
                exitPx = closePx
            elif exitSel == "다음 날 시가" and newDay and sessIdx == entrySess:
                exitPx = o[t]
            elif exitSel == "애프터 끝(20:00 ET)":
                if dkey != entryDate or hh[t] >= 20:
                    exitPx = ahLast
                else:
                    ahLast = c[t]
        if not math.isnan(exitPx):
            cur.update(exit_px=float(exitPx), r=float(exitPx / entryPx - 1)); trades.append(cur); cur, posOpen = None, False
        if newDay:
            sessIdx += 1; runLow, lowMin, fired = l[t], minsOpen, False
        elif inReg and not math.isnan(runLow) and l[t] < runLow:
            runLow, lowMin = l[t], minsOpen
        if enterNext and inReg and not newDay:
            posOpen, entryPx, entrySess, entryDate, ahLast = True, o[t], sessIdx, dkey, c[t]
            cur = dict(date=f"{dkey // 10000}-{dkey // 100 % 100:02d}-{dkey % 100:02d}", entry_px=float(o[t]))
        enterNext = False
        trig = runLow * (1 + xPct / 100)
        armed = inReg and not fired and not math.isnan(runLow) and lowMin <= winMin - 1 and not half
        sigNow = armed and c[t] >= trig and minsOpen <= 388
        if sigNow and not (PM.WIN[0] <= dkey <= PM.WIN[1]):
            fired, sigNow = True, False
        if sigNow:
            fired = True
            if not posOpen:
                enterNext = True
        prev_in, prev_dk = inReg, dkey
    return trades

PM.Hd.raw = lambda: pd.read_parquet(PM.Hd.COMBINED)
D = PM.Hd.load()
bars = PM.sip()
for v in ("ext", "rth"):
    B = PM.chart(bars, v)
    for W, x, e in PM.SETTINGS:
        rt, _ = PM.research(D, W, x, e)
        pt = simulate_fix(B, W, x, e)
        same_dates = [t["date"] for t in rt] == [t["date"] for t in pt]
        md = max(abs(a["exit_px"] - b["exit_px"]) for a, b in zip(rt, pt)) if same_dates else None
        nx = sum(abs(a["exit_px"] - b["exit_px"]) > 1e-9 for a, b in zip(rt, pt)) if same_dates else None
        print(v, PM.tag(W, x, e), len(rt), len(pt), same_dates, "exit_diff_n", nx, "max", md,
              "cum R %.2f P %.2f" % (PM.cum([t["r"] for t in rt]) * 100, PM.cum([t["r"] for t in pt]) * 100))
