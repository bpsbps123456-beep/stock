"""(g) 12/10 예시 감사: 원 SIP 봉(델타 파일)에서 시가·첫 90분 저점·최대 상승·종가·애프터·X별 신호를 따로 계산해
main.json['example']과 맞춘다. N은 12/10을 넣은 D(end=12/10)의 12월 묶음(11월+12월, 자기 날 제외)으로 따로 잰다.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/audit_example.py  → verify/audit_example.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import hold as Hd  # noqa: E402

ET = "America/New_York"


def main():
    b = pd.read_parquet(Hd.CACHE / "m1_SOXS_delta.parquet")
    b = b[b["feed"] == "sip"].copy()
    b["et"] = b["start"].dt.tz_convert(ET)
    b = b[b["et"].dt.strftime("%Y-%m-%d") == "2026-12-10"].sort_values("et").reset_index(drop=True)
    b["hm"] = b["et"].dt.strftime("%H:%M")
    reg = b[(b["hm"] >= "09:30") & (b["hm"] < "16:00")].reset_index(drop=True)
    first90 = reg[reg["hm"] < "11:00"]
    i_low = int(first90["low"].idxmin())
    low90 = float(reg.loc[i_low, "low"])
    close = float(b.loc[b["hm"] == "16:00", "open"].iloc[0])
    ah = b[(b["hm"] >= "16:00") & (b["hm"] < "20:00")]
    mine = dict(open=float(reg.loc[0, "open"]), n_reg=int(len(reg)), low90=low90, low90_time=reg.loc[i_low, "hm"],
                day_low=float(reg["low"].min()), day_low_time=reg.loc[int(reg["low"].idxmin()), "hm"],
                max_rise_from_low90=float(reg.loc[i_low:, "high"].max()) / low90 - 1,
                max_rise_time=reg.loc[int(reg.loc[i_low:, "high"].idxmax()), "hm"],
                close=close, ah=float(ah["close"].iloc[-1]), ah_last=ah["hm"].iloc[-1])
    # X별 신호(독립 루프)
    D = Hd.load(end=Hd.EXAMPLE)
    k = int(np.flatnonzero(D["dates"] == Hd.EXAMPLE)[0])
    ym = D["dates"].year * 100 + D["dates"].month
    same = np.flatnonzero(ym == 202612)
    pool = np.concatenate([np.flatnonzero(ym == 202611), same]) if len(same) - 1 < 10 else same
    pool = pool[pool != k]
    rows = []
    lows, highs, closes, opens = (reg[c].to_numpy() for c in ("low", "high", "close", "open"))
    for X in (0.01,) + Hd.X_GRID:
        rl, lb, sig = np.inf, -1, None
        for i in range(len(reg)):
            if lows[i] < rl:
                rl, lb = lows[i], i
            if lb <= 89 and closes[i] >= rl * (1 + X):
                sig = i
                break
        if sig is None or sig + 1 >= len(reg):
            rows.append(dict(X=X, signal=None)); continue
        j = sig + 1
        p0 = float(opens[j])
        n_c0 = float(np.mean(D["EX"]["C0"][pool] / D["O"][pool, j] - 1))
        n_a0 = float(np.mean(D["EX"]["A0"][pool] / D["O"][pool, j] - 1))
        rows.append(dict(X=X, signal=reg.loc[sig, "hm"], entry=reg.loc[j, "hm"], p0=p0, low_at_signal=float(rl),
                         R_C0=close / p0 - 1, N_C0=n_c0, R_A0=mine["ah"] / p0 - 1, N_A0=n_a0))
    code = json.load(open(Hd.RESULTS / "main.json", encoding="utf-8"))["example"]
    diffs = {}
    for key in ("open", "low90", "day_low", "max_rise_from_low90", "close", "ah"):
        diffs[key] = float(code[key] - mine[key])
    diffs["low90_time"] = (code["low90_time"][:5], mine["low90_time"])
    row_diff = []
    for a, c in zip(rows, code["rows"]):
        if a.get("signal") is None or c.get("signal") is None:
            row_diff.append(dict(X=a["X"], mine=a.get("signal"), code=c.get("signal"))); continue
        row_diff.append(dict(X=a["X"], sig=(a["signal"], c["signal"][:5]), entry=(a["entry"], c["entry"][:5]),
                             dp0=a["p0"] - c["p0"], dR_C0=a["R_C0"] - c["R_C0"], dN_C0=a["N_C0"] - c["N_C0"],
                             dR_A0=a["R_A0"] - c["R_A0"], dN_A0=a["N_A0"] - c["N_A0"], low_at_signal=a["low_at_signal"],
                             E_C0=a["R_C0"] - a["N_C0"], E_A0=a["R_A0"] - a["N_A0"]))
    out = dict(mine=mine, rows=rows, diffs=diffs, row_diff=row_diff,
               pool_months=sorted(set(str(D["dates"][x].date())[:7] for x in pool)), pool_n=int(len(pool)))
    json.dump(out, open(HERE / "audit_example.json", "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps(out, default=float, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
