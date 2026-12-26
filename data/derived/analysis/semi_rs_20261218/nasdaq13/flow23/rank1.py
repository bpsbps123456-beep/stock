"""13세대 매도 판단에서 1위 몫만 본다. 1위 수익으로 모형을 다시 고르지 않는다."""
from math import comb
from pathlib import Path
import sys

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent))
from audit import learn, read
from desk import accel_flow
from desk.accel_early import early_cut, early_share
from gbrc import manifest


def movement(k3, k1, size):
    # rolling.py와 같이 전날 진입한 표본은 청산 전이므로 건너뛴다. 가능한 시작 요일을 모두 쓴다.
    paths = []
    for offset in range(5):
        r = pd.Series(index=k1.index, dtype=float)
        for j in range(size + 1 + offset, len(k3), 5):
            table = k3.iloc[j-size-1:j-1]
            model = (1 + table).prod().idxmax()
            r.iloc[j:j+5] = k1[model].iloc[j:j+5]
        assert r.loc["2026-11":].notna().all()
        paths.append(r)
    return pd.concat(paths, axis=1)


def check_choice(raw, daily):
    """방향 적중, 직접 비교와 학습 입력 한 건의 영향을 분리한다. 모든 평가일을 유지한다."""
    sample = raw[raw["rank"] <= 3]
    short = (sample.e == "2026-11-27") & (sample.ticker == "ANT")
    assert short.sum() == 1
    values = []
    for date, row in daily.loc["2026-11":].iterrows():
        r = sample[(sample.e == date) & (sample["rank"] == 1)]
        other = accel_flow.train(sample[~short], r.t.item())
        score = other.predict(accel_flow.features(r).to_numpy())[0]
        values.append(dict(e=date, skip_training_ant=score, alt=row.sell if score > 0 else row.hold))
    a = daily.join(pd.DataFrame(values).set_index("e"), how="inner")
    a["right"] = a.early == (a.sell > a.hold)
    a["different"] = a.early != (a.T1_part > 0)
    a["right_t1_flag"] = (a.T1_part > 0) == (a.sell > a.hold)
    a["delta_pp"] = (a.model - a.T1) * 100
    a.to_csv(D / "rank1_checks.csv", index_label="entry", float_format="%.10f", lineterminator="\n")
    for label, g in (("Nov+", a), ("Dec", a.loc["2026-12":]), ("Dec16", a.loc["2026-12":"2026-12-16"])):
        win, loss = (g.delta_pp > 1e-6).sum(), (g.delta_pp < -1e-6).sum()
        diff = g[g.different]
        count = len(diff)
        successes = int(diff.right.sum())
        tail = min(successes, count - successes)
        p = min(1., 2 * sum(comb(count, j) for j in range(tail + 1)) / 2**count)
        t1 = g[g.T1_part > 0]
        print(label, "W/L/tie", win, loss, len(g)-win-loss, "right", g.right.sum(), g.right_t1_flag.sum(),
              "different", successes, count, "sign", p,
              "T1 vs hold", (t1.T1 > t1.hold).sum(), len(t1),
              "alt flips", (g.early != (g.skip_training_ant > 0)).sum(),
              ((1 + g[["T1", "model", "alt"]]).prod()-1).to_dict())


def main():
    manifest.verify(D / "inputs_manifest.json")
    a = read()
    predictions = {}
    k3 = learn(a, 1, forecasts=predictions)
    one = a[a["rank"] == 1].set_index("e").loc[k3.index]
    keep = one["next"] / one.open - 1
    sell = one.o24 / one.open - 1
    models = {}
    for (window, peers, alpha), pred in predictions.items():
        for threshold in (0, .005):
            models[f"{window}_{peers}_{alpha}_{threshold}"] = np.where(
                (pred[:, 0] > threshold) & sell.notna(), sell, keep)
    k1 = pd.DataFrame(models, index=k3.index)
    assert k3.columns.equals(k1.columns) and len(k1.columns) == 24
    ref = pd.read_csv(D.parent / "comparison.csv", index_col=0).loc[k1.index]
    full = pd.read_csv(D.parent / "model_trades.csv")
    chosen = full[full["rank"] == 1].set_index("e").loc[k1.index]
    np.testing.assert_allclose(k1["0_0_1_0"], chosen.realized, atol=5.1e-11, rtol=0)
    np.testing.assert_allclose(k3.mean(axis=1), ref.Learn, atol=5.1e-11, rtol=0)
    for bound in ("2026-10-29", "2026-11-27"):
        part = k3.loc[:"2026-10-29"] if bound.endswith("10-29") else k3.loc["2026-11":bound]
        assert (1 + part).prod().idxmax() == "0_0_1_0"
    rets = pd.DataFrame(dict(hold=keep, T1=ref.K1_T1, model=k1["0_0_1_0"], avg_24=k1.mean(axis=1)))
    part = np.expm1(one.ret1).map(early_share)
    flag = pd.Series([early_cut(e).hour == 10 for e in one.index], index=one.index)
    cutoff = one.c30.where(flag, one.c25) / one.open - 1
    np.testing.assert_allclose(keep + part * (cutoff - keep), rets.T1, atol=1e-9)
    delivery = pd.DataFrame(dict(T1=rets.T1, model=rets.model,
        at_T1_time=cutoff.where(chosen.early, keep), T1_at_0954=keep + part * (sell - keep),
        at_0955=(one.o25 / one.open - 1).where(chosen.early, keep)))
    for bps in (10, 25):
        # 1위 매일 재진입과 전량 청산 양쪽에 같은 스프레드. 서로 다른 주문 시각의 호가까지 알 수는 없다.
        cost = bps / 10000
        for col in ("T1", "model"):
            delivery[f"{col}_{bps}bp"] = (1 + rets[col]) * (1 - cost) / (1 + cost) - 1
    slices = {"Q4": rets.loc["2026-10":], "Nov+": rets.loc["2026-11":],
              "Nov": rets.loc["2026-11":"2026-11-30"], "Dec": rets.loc["2026-12":], "last5": rets.tail(5)}
    rolling = {n: movement(k3, k1, n) for n in (20, 40)}
    stats, attribution, timing = [], [], []
    for name, frame in slices.items():
        nav = (1 + frame).cumprod()
        result = (nav.iloc[-1] - 1).to_dict()
        for col in frame:
            result[f"{col}_mdd"] = (nav[col] / nav[col].cummax().clip(lower=1) - 1).min()
            result[f"{col}_gain"] = (frame[col] > 0).sum()
        if name != "Q4":
            for length, paths in rolling.items():
                values = (1 + paths.loc[frame.index]).prod() - 1
                result[f"w{length}_mean"] = values.mean()
                result[f"w{length}_worst"] = values.min()
        stats.append(dict(window=name, days=len(frame), **result))
        simultaneous = delivery.loc[frame.index]
        assert simultaneous.notna().all().all()
        timing.append(dict(window=name, **((1 + simultaneous).prod() - 1).to_dict()))
        by_ticker = (frame * nav.shift(1, fill_value=1)).groupby(one.ticker).sum() * 100
        np.testing.assert_allclose(by_ticker.sum(), (nav.iloc[-1] - 1) * 100, atol=1e-9)
        by_ticker["delta_pp"] = by_ticker.model - by_ticker.T1
        attribution.append(by_ticker.assign(window=name).sort_values("delta_pp", ascending=False))
    summary = pd.DataFrame(stats)
    print(summary.round(4).to_string(index=False))
    daily = rets.assign(ticker=one.ticker, early=chosen.early, sell=sell, forecast=chosen.forecast, T1_part=part)
    check_choice(a, daily)
    pd.DataFrame(timing).to_csv(D / "rank1_timing.csv", index=False, float_format="%.10f", lineterminator="\n")
    daily.rename_axis("entry").to_csv(D / "rank1_daily.csv", float_format="%.10f", lineterminator="\n")
    summary.to_csv(D / "rank1_summary.csv", index=False, float_format="%.10f", lineterminator="\n")
    pd.concat(attribution).rename_axis("ticker").to_csv(D / "rank1_pp.csv", float_format="%.10f", lineterminator="\n")


if __name__ == "__main__":
    main()
