"""(b) 청산가 감사: C0·A0·O1·C1을 원 SIP 봉에서 따로 다시 계산해 hold.load()의 D['EX']와 맞춘다.

py data/derived/analysis/soxs_early_low_hold_20261211/verify/audit_exits.py  → verify/audit_exits.json
독립 경로: pandas ET 시각 문자열로 봉을 고른다(searchsorted·ns 산술 안 씀). 세션 목록만 XNYS 달력에서 받는다.
교차 확인: Yahoo 일봉(indicator_review_20261209/results/daily_SOXS.csv, ~12/8)의 Close·Open.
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

REPO = Hd.REPO
ET = "America/New_York"


def bars():
    d = pd.concat([pd.read_parquet(p) for p in Hd.SRC], ignore_index=True)
    d = d[d["feed"] == "sip"].sort_values("start").reset_index(drop=True)
    d["et"] = d["start"].dt.tz_convert(ET)
    d["day"] = d["et"].dt.strftime("%Y-%m-%d")
    d["hm"] = d["et"].dt.strftime("%H:%M")
    return d


def main():
    import exchange_calendars as xc
    D = Hd.load()
    days = Hd.eval_days(D)
    sch = xc.get_calendar("XNYS").schedule.loc["2026-06-01":"2026-12-10"]
    sess = [str(x.date()) for x in sch.index]
    close_hm = {str(x.date()): c.tz_convert(ET).strftime("%H:%M") for x, c in zip(sch.index, sch["close"])}
    b = bars()
    g = {k: v for k, v in b.groupby("day")}
    rows = []
    for k in days:
        dt = str(D["dates"][k].date())
        nx = sess[sess.index(dt) + 1]
        def c0(day):
            x = g[day]; ch = close_hm[day]
            reg = x[(x["hm"] >= "09:30") & (x["hm"] < ch)]
            auc = x[x["hm"] == ch]
            return (float(auc["open"].iloc[0]), "auction") if len(auc) else (float(reg["close"].iloc[-1]), "last_bar")
        C0, how0 = c0(dt)
        x = g[dt]
        ah = x[(x["hm"] >= close_hm[dt]) & (x["hm"] < "20:00")]
        A0 = float(ah["close"].iloc[-1]) if len(ah) else C0
        A0_last = ah["hm"].iloc[-1] if len(ah) else None
        y = g.get(nx)
        if y is None:
            O1 = C1 = np.nan; how1 = None; o930 = False
        else:
            o930 = bool((y["hm"] == "09:30").any())
            reg = y[(y["hm"] >= "09:30") & (y["hm"] < close_hm[nx])]
            O1 = float(y.loc[y["hm"] == "09:30", "open"].iloc[0]) if o930 else float(reg["open"].iloc[0])
            C1, how1 = c0(nx)
        code = {e: float(D["EX"][e][k]) for e in Hd.EXITS}
        mine = dict(C0=C0, A0=A0, O1=O1, C1=C1)
        rows.append(dict(date=dt, dow=pd.Timestamp(dt).day_name()[:3], next=nx, next_close=close_hm[nx],
                         code_next=str(D["next_date"][k]), how_C0=how0, how_C1=how1, A0_last_bar=A0_last,
                         next_has_0930=o930, **{f"mine_{e}": v for e, v in mine.items()},
                         **{f"code_{e}": v for e, v in code.items()},
                         **{f"d_{e}": (code[e] / mine[e] - 1) if np.isfinite(mine[e]) else None for e in Hd.EXITS}))
    df = pd.DataFrame(rows)
    # Yahoo 일봉 교차 확인
    y = pd.read_csv(REPO / "data/derived/analysis/indicator_review_20261209/results/daily_SOXS.csv")
    y["Date"] = y["Date"].astype(str)
    ymap = y.set_index("Date")
    df["yahoo_close"] = df["date"].map(ymap["Close"])
    df["yahoo_next_open"] = df["next"].map(ymap["Open"])
    df["yahoo_next_close"] = df["next"].map(ymap["Close"])
    with np.errstate(invalid="ignore"):
        df["dy_C0"] = df["code_C0"] / df["yahoo_close"] - 1
        df["dy_O1"] = df["code_O1"] / df["yahoo_next_open"] - 1
        df["dy_C1"] = df["code_C1"] / df["yahoo_next_close"] - 1
    worst = {e: float(df[f"d_{e}"].abs().max()) for e in Hd.EXITS}
    focus_dates = ["2026-11-26", "2026-12-09", "2026-11-25", "2026-07-02", "2026-12-08"]
    fri = df[df["dow"] == "Fri"]["date"].tolist()
    pick = sorted(set(focus_dates) | set(fri[:12]) | set(df["date"].iloc[::8].tolist()))
    sample = df[df["date"].isin(pick)]
    out = dict(
        n_days=int(len(df)), worst_abs_rel_diff_code_vs_mine=worst,
        n_mismatch={e: int((df[f"d_{e}"].abs() > 1e-12).sum()) for e in Hd.EXITS},
        next_date_mismatch=int((df["code_next"] != df["next"]).sum()),
        C0_fallback_last_bar=df.loc[df["how_C0"] != "auction", "date"].tolist(),
        C1_fallback_last_bar=df.loc[df["how_C1"] != "auction", "date"].tolist(),
        next_missing_0930=df.loc[~df["next_has_0930"], "date"].tolist(),
        A0_last_bar_counts=df["A0_last_bar"].value_counts().head(8).to_dict(),
        A0_none=df.loc[df["A0_last_bar"].isna(), "date"].tolist(),
        yahoo=dict(n=int(df["dy_C0"].notna().sum()),
                   C0_absmax=float(df["dy_C0"].abs().max()), C0_absmed=float(df["dy_C0"].abs().median()),
                   C0_over_0p2pct=df.loc[df["dy_C0"].abs() > 0.002, ["date", "code_C0", "yahoo_close", "dy_C0"]].to_dict("records"),
                   O1_absmax=float(df["dy_O1"].abs().max()), O1_absmed=float(df["dy_O1"].abs().median()),
                   O1_over_0p5pct=df.loc[df["dy_O1"].abs() > 0.005, ["date", "next", "code_O1", "yahoo_next_open", "dy_O1"]].to_dict("records"),
                   C1_absmax=float(df["dy_C1"].abs().max())),
        sample_n=int(len(sample)),
        sample=sample[["date", "dow", "next", "next_close", "how_C0", "how_C1", "A0_last_bar", "code_C0", "mine_C0",
                       "code_A0", "mine_A0", "code_O1", "mine_O1", "code_C1", "mine_C1", "yahoo_close",
                       "yahoo_next_open"]].to_dict("records"))
    json.dump(out, open(HERE / "audit_exits.json", "w", encoding="utf-8"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "sample"}, default=float, ensure_ascii=False, indent=1))
    print(sample[["date", "dow", "next", "next_close", "code_C0", "mine_C0", "code_A0", "mine_A0", "code_O1", "mine_O1",
                  "code_C1", "mine_C1"]].to_string())


if __name__ == "__main__":
    main()
