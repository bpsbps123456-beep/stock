"""최대 수익 지점 찾기(2026-12-11 사용자 "일단 최대 수익을 내는 지점을 찾아보고 그걸 지표로 만들어 보면 내가 쭉 확인해 보면 될 거 아냐").

원래 수익(같은 분 대조 없음), 7월 이후 진입일 7/1~12/9, 한 자리 복리(다음 날 종가 청산은 들고 있는 동안 새 신호 건너뜀), 비용 0%.
격자: X 1~12%(0.5% 간격) 23 × 저점 창 60·90·120분 × 청산 4(종가·애프터 끝·다음 날 시가·다음 날 종가) = 276설정.
py data/derived/analysis/soxs_early_low_hold_20261211/code/maxpoint.py   → results/maxpoint.json·maxpoint_grid.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hold as Hd  # noqa: E402
import raw as RW  # noqa: E402

S = Hd.S
WS = (60, 90, 120)


def main():
    h = Hd.check_manifest()
    D = Hd.load()
    days = Hd.eval_days(D)
    pos = {d: i for i, d in enumerate(days)}
    rows, cols, names, evlog = [], [], [], {}
    for W in WS:
        for X in Hd.CURVE:
            ev = Hd.detect(D, X, W)
            df = Hd.outcomes(D, ev)
            ds, nx = Hd.dstr(df["date"]), df["next_date"].to_numpy()
            ym = (df["date"].dt.year * 100 + df["date"].dt.month).to_numpy()
            for e in Hd.EXITS:
                R = df[f"R_{e}"].to_numpy()
                kk = Hd.kept(ds, nx, e)
                cum, mdd = RW.equity(R[kk])
                q = ym >= 202610
                top3 = np.sort(R[kk])[::-1][:3]
                rest = np.sort(R[kk])[:-3] if kk.sum() > 3 else np.array([])
                mon = {str(m): float(np.prod(1 + R[kk & (ym == m)]) - 1) for m in RW.MONTHS}
                rows.append(dict(W=W, X=X, exit=e, n=int(kk.sum()), signals=int(len(R)), cum=cum, mdd=mdd,
                                 mean=float(R[kk].mean()) if kk.any() else None,
                                 win=float((R[kk] > 0).mean()) if kk.any() else None,
                                 Q4_cum=RW.equity(R[kk & q])[0], A_cum=RW.equity(R[kk & ~q])[0],
                                 cum_wo_top3=float(np.prod(1 + rest) - 1) if len(rest) else None,
                                 top3=[float(x) for x in top3], months=mon))
                col = np.zeros(len(days))
                col[[pos[x] for x in df["day"].to_numpy()[kk]]] = R[kk]
                cols.append(col); names.append(f"W{W}_X{Hd.xs(X)}|{e}")
                evlog[names[-1]] = df[kk][["date", "sig", "j", "p0", "low", f"R_{e}"]]
    G = pd.DataFrame(rows)
    G["name"] = names
    b = int(G["cum"].idxmax())
    best = G.loc[b]
    from gbrc import overfit
    Rm = np.column_stack(cols)
    live = np.flatnonzero((Rm != 0).sum(0) >= 5)
    chl = int(np.flatnonzero(live == b)[0])
    ov = overfit.report_line(Rm[:, live], chl, generation=6)
    # 이웃(같은 창·청산에서 X ±0.5~1%)
    nb = G[(G.W == best.W) & (G.exit == best.exit) & (abs(G.X - best.X) <= 0.0101)][["X", "n", "cum", "mdd", "win"]]
    # 거래 목록
    tl = evlog[best["name"]].copy()
    t0 = pd.Series(pd.to_datetime(D["open_ns"][[np.flatnonzero(D["dates"] == d)[0] for d in tl["date"]]], utc=True))
    tl["signal_et"] = (t0 + pd.to_timedelta(tl["sig"].to_numpy(), "min")).dt.tz_convert(Hd.ET).dt.strftime("%H:%M").to_numpy()
    tl["entry_kst"] = (t0 + pd.to_timedelta(tl["j"].to_numpy(), "min")).dt.tz_convert(Hd.KST).dt.strftime("%H:%M").to_numpy()
    tl = tl.drop(columns=["sig", "j"])
    tl.to_csv(Hd.RESULTS / "maxpoint_trades.csv", index=False, float_format="%.6g")
    G.drop(columns=["months", "top3"]).to_csv(Hd.RESULTS / "maxpoint_grid.csv", index=False, float_format="%.6g")
    top = G.sort_values("cum", ascending=False).head(10)[["name", "n", "cum", "mdd", "win", "mean", "Q4_cum", "A_cum",
                                                          "cum_wo_top3"]]
    out = dict(manifest=h, configs=len(G), best=best.drop(labels=[]).to_dict(), neighbors=nb.to_dict("records"),
               top10=top.to_dict("records"), overfit=ov,
               best_by_exit={e: G[G.exit == e].sort_values("cum").iloc[-1][["name", "n", "cum", "mdd", "win"]].to_dict()
                             for e in Hd.EXITS})
    json.dump(out, open(Hd.RESULTS / "maxpoint.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(top.round(4).to_string())
    print(nb.round(4).to_string())
    print(json.dumps(out["best_by_exit"], ensure_ascii=False, default=float))
    print(ov)
    print(best[["name", "months", "top3", "cum_wo_top3"]].to_dict())


if __name__ == "__main__":
    main()
