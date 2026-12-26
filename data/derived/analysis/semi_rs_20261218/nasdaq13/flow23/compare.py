"""13세대 23분 선택 모형을 재생하고 두 개 봉만 IEX로 바꾸어 대조한다."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parents[5]))
from desk import accel_early as early, accel_flow as flow
from gbrc import manifest


def replay():
    manifest.verify(D / "inputs_manifest.json")
    raw = flow.history()
    model = pd.read_csv(D.parent / "model_trades.csv")
    extra = pd.read_csv(D / "iex.csv")
    current = model.merge(extra, on=["e", "ticker"], validate="one_to_one").merge(
        raw, on=["e", "ticker", "rank"], validate="one_to_one")
    assert len(current) == len(extra) == len(model) and current.groupby("e").size().eq(3).all()
    out = []
    for _, g in current.groupby("e"):
        fitted = flow.train(raw, g.t.iloc[0])
        sip = fitted.predict(flow.features(g).to_numpy())
        np.testing.assert_allclose(sip, g.forecast, atol=5.1e-11, rtol=0)
        assert np.array_equal(sip > 0, g.early)
        proxy = g.assign(c15=g.iex15, c23=g.iex23)
        iex = fitted.predict(flow.features(proxy).to_numpy())
        ok = np.isfinite(iex)
        result = np.where((iex > 0) & np.isfinite(g.o24), g.o24 / g.open - 1, g["next"] / g.open - 1)
        later = np.where((iex > 0) & np.isfinite(g.o25), g.o25 / g.open - 1, g["next"] / g.open - 1)
        status = np.where(~ok, "missing", np.where((iex > 0) == g.early, "same", "different"))
        out.append(g[["e", "ticker", "rank", "forecast", "early", "realized", "sell", "keep"]].assign(
            iex=iex, status=status, proxy_ret=result, late_ret=later, delta_pp=(result - g.realized) * 100 / 3))
    return pd.concat(out, ignore_index=True)


def compare(rows):
    r = rows.groupby("e")[["realized", "proxy_ret", "late_ret"]].mean()
    ref = pd.read_csv(D.parent / "comparison.csv", index_col=0).reindex(r.index)
    np.testing.assert_allclose(r.realized, ref.Model, atol=1e-9)
    r["T1"] = ref.K3_T1
    stats = []
    for name, days in (("all", r), ("Q4", r.loc["2026-10":]), ("Nov+", r.loc["2026-11":]),
                       ("Nov", r.loc["2026-11":"2026-11-30"]), ("Dec", r.loc["2026-12":]), ("last5", r.tail(5))):
        sub = rows.loc[rows.e.isin(days.index)]
        ok = sub.status != "missing"
        same = sub.status == "same"
        ret = (1 + days).prod() - 1
        nav = np.r_[1., (1 + days.proxy_ret).cumprod()]
        stats.append(dict(window=name, days=len(days), tickers=len(sub), available=ok.sum(), same=same.sum(),
                          missing=(~ok).sum(), different=(ok & ~same).sum(), full_days=sub.groupby("e").status.apply(
                              lambda x: "missing" not in x.values).sum(),
                          sip=ret.realized, proxy=ret.proxy_ret, late=ret.late_ret,
                          T1=ret.T1, mdd=(nav / np.maximum.accumulate(nav) - 1).min()))
    return pd.DataFrame(stats)


def contributions():
    """같은 SIP 가격으로 계산한 실험 2·3·4의 전 종목 기여도. 큰 손익과 작은 손익을 모두 남긴다."""
    a = flow.history().copy()
    ref = pd.read_csv(D.parent / "comparison.csv", index_col=0)
    part = np.expm1(a.ret1).map(early.early_share)
    summer = {d: early.early_cut(d).hour == 10 for d in a.e.unique()}
    price = a.c30.where(a.e.map(summer), a.c25)
    a["ret"] = (part * price + (1 - part) * a["next"]) / a.open - 1
    summary = []
    for name, weights in (("K1_T1", early.SINGLE_WEIGHTS), ("Half_T1", early.HALF_WEIGHTS), ("K3_T1", (1/3,)*3)):
        w = a["rank"].map(dict(enumerate(weights, 1)))
        held = a.loc[w > 0].copy()
        held["share"] = held.ret * w.loc[held.index]
        daily = held.groupby("e").share.sum()
        np.testing.assert_allclose(daily, ref.loc[daily.index, name], atol=1e-9)
        for window, subset in (("Jul+", daily), ("Q4", daily.loc["2026-10":]), ("Nov+", daily.loc["2026-11":]),
                               ("Nov", daily.loc["2026-11":"2026-11-30"]), ("Dec", daily.loc["2026-12":]),
                               ("last5", daily.tail(5))):
            nav = (1 + subset).cumprod()
            group = held.loc[held.e.isin(nav.index)].copy()
            group["pp"] = group.share * group.e.map(nav.shift(1, fill_value=1)) * 100
            totals = group.groupby("ticker").pp.agg(["size", "sum"]).sort_values("sum", ascending=False)
            np.testing.assert_allclose(totals["sum"].sum(), (nav.iloc[-1]-1)*100, atol=1e-9)
            for ticker, count, amount in totals.itertuples():
                summary.append(dict(window=window, strategy=name, ticker=ticker, entries=count, contribution_pp=amount))
    return pd.DataFrame(summary)


def sensitivity(rows):
    """종목과 날짜를 지우지 않는다. 신호가 없던 때의 처리만 바꾸고, 매도 시각도 비교한다."""
    ref = pd.read_csv(D.parent / "comparison.csv", index_col=0)
    results, intervals = [], []
    rng = np.random.default_rng(20261226)
    for label, subset in (("all", rows), ("Q4", rows[rows.e >= "2026-10"]),
                          ("Nov+", rows[rows.e >= "2026-11"]),
                          ("Nov", rows[rows.e.str.startswith("2026-11")]),
                          ("Dec", rows[rows.e >= "2026-12"]), ("last5", rows.tail(15))):
        n = subset.e.nunique()
        # 같은 날짜의 모든 종목·방법을 함께 뽑는다. 5거래일 순환 블록, 2만 회.
        starts = rng.integers(0, n, size=(20000, (n + 4) // 5))
        idx = ((starts[:, :, None] + np.arange(5)) % n).reshape(20000, -1)[:, :n]
        for mode, sample in (("K3", subset), ("K1", subset[subset["rank"] == 1])):
            missing = sample.status.eq("missing")
            asserted = ~missing & sample.sell.notna() & sample.keep.notna()
            diff = sample.sell - sample.keep
            better = diff.where(sample.iex > 0, -diff)
            dfs = sample.assign(
                fill_sip=sample.proxy_ret.mask(missing, sample.realized),
                ddog_sip=sample.proxy_ret.mask(missing & sample.ticker.eq("DDOG"), sample.realized))
            daily = dfs.groupby("e")[["realized", "keep", "proxy_ret", "late_ret", "fill_sip", "ddog_sip"]].mean()
            daily["T1"] = ref.loc[daily.index, mode + "_T1"]
            daily["half"] = ref.loc[daily.index, "Half_T1"]
            daily["K1"] = ref.loc[daily.index, "K1_T1"]
            assert len(daily) == n and daily.notna().all().all()
            if mode == "K3":
                np.testing.assert_allclose(daily.keep, ref.loc[daily.index, "K3_Next"], atol=1e-9)
            total = (daily + 1).prod() - 1
            results.append(dict(window=label, ranks=mode, days=n, available=(~missing).sum(),
                                missing=missing.sum(), missing_early=(missing & sample.early).sum(),
                                same=sample.status.eq("same").sum(), early=(asserted & (sample.iex > 0)).sum(),
                                scored=asserted.sum(), right=(asserted & (better > 0)).sum(),
                                tied=(asserted & (better == 0)).sum(), **total.to_dict()))
            if label not in ("Nov+", "Dec"):
                continue
            pairs = [("realized", "T1"), ("proxy_ret", "T1"), ("T1", "keep")]
            if mode == "K3":
                pairs.extend([("K1", "half"), ("half", "T1")])
            for a, b in pairs:
                paths = np.prod(1 + daily[a].to_numpy()[idx], axis=1) - np.prod(1 + daily[b].to_numpy()[idx], axis=1)
                lo, hi = np.quantile(paths, [.025, .975]) * 100
                intervals.append(dict(window=label, ranks=mode, left=a, right=b,
                                      diff_pp=(total[a]-total[b])*100, lo_pp=lo, hi_pp=hi))
    return pd.DataFrame(results), pd.DataFrame(intervals)


if __name__ == "__main__":
    data = replay()
    stats = compare(data)
    diagnostic, intervals = sensitivity(data)
    print(stats.to_string(index=False))
    print(data[(data.e >= "2026-11") & (data.status != "same")].to_string(index=False))
    for name, df in (("comparison", data), ("summary", stats), ("contributions", contributions()),
                     ("sensitivity", diagnostic), ("intervals", intervals)):
        df.to_csv(D / f"{name}.csv", index=False, float_format="%.10f", lineterminator="\n")
