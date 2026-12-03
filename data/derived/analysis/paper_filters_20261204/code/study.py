"""논문 신호를 7종목 주간 모델의 필터로 얹는 시험. 기준과 후보는 ../PREREG.md에 고정돼 있다.

실행: py data/derived/analysis/paper_filters_20261204/code/study.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from desk import strategies as S  # noqa: E402
from paperlab import config as P  # noqa: E402
from paperlab import data as pdata  # noqa: E402
from paperlab import spec as pspec  # noqa: E402
from paperlab import tools  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
COST = P.COST_PER_SIDE
MIN_SHIFT = 10


# --- 기준선: 데스크 모델의 날짜별 보유 비중과 시가→시가 수익 -------------------------
def baseline():
    book = S.load_book()
    path = S.run_model(book)
    days = pd.to_datetime(path.days)
    tickers = sorted({book.ticker[k] for w in path.weights for k in w})
    weights = pd.DataFrame(0.0, index=days, columns=tickers)
    for day, w in zip(days, path.weights):
        for key, value in w.items():
            weights.loc[day, book.ticker[key]] = value
    opens = book.opn.copy()
    opens.index = pd.to_datetime(opens.index)
    rets = (opens[tickers].shift(-1) / opens[tickers] - 1).reindex(days)
    value = pd.Series(path.value, index=days)
    check = (weights * rets.fillna(0.0)).sum(axis=1).iloc[:-1]
    actual = (value.shift(-1) / value - 1).iloc[:-1]
    gap = float((check - actual).abs().max())
    if gap > 1e-9:
        raise SystemExit(f"기준선 재구성이 데스크 경로와 다르다: 최대 차이 {gap}")
    return weights.iloc[:-1], rets.iloc[:-1], actual


# --- 신호 (모두 날짜 t의 종가까지 본 값. 적용은 t+1) -----------------------------------
def panel_for(held: list[str]) -> pdata.Panel:
    universe = sorted(set(P.named_universe("us_ai")) | set(held))
    return pdata.panel(universe, ["^VIX", "SPY", "SOXX"])


def overlay_warning(slug: str) -> pd.Series:
    """동결된 논문 전략 코드에서 경보일을 꺼낸다: 경보 전략의 비중이 무경보 변동성 목표 전략보다 낮은 날."""
    item = pspec.load_all(slug)[0]
    base_item = pspec.load_all("momentum_vol_target")[0]
    impl = item["implementation"]
    tickers = pspec.tickers_of(impl["universe"])
    extra = list(impl.get("extra_data", [])) + ["MTUM"]
    pan = pdata.panel(tickers, extra)
    module, base = pspec.load_module(item), pspec.load_module(base_item)
    w = module.signal(pan, dict(module.PARAMS)).reindex(pan.dates).fillna(0.0).sum(axis=1)
    b = base.signal(pan.with_tradable(["MTUM"]), dict(base.PARAMS)).reindex(pan.dates).fillna(0.0).sum(axis=1)
    return w < b - 1e-9


def rsi(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return 100 - 100 / (1 + gain / loss)


def monthly_rank_flags(pan: pdata.Panel, score: pd.DataFrame, fraction: float, high: bool) -> pd.DataFrame:
    """새 달 첫 거래일의 점수 순위로 상위(high) 또는 하위 fraction을 표시하고 다음 결정까지 유지한다."""
    decide = tools.month_start(pan.dates)
    pct = score.rank(axis=1, pct=True, ascending=not high)   # 1에 가까울수록 걸러낼 쪽
    flags = (pct > 1 - fraction).astype(float).where(score.notna(), 0.0)
    return tools.hold(flags, decide) > 0.5


def stock_scores(pan: pdata.Panel) -> dict[str, pd.DataFrame]:
    close = pan.close[pan.tradable]
    ret = close.pct_change(fill_method=None)
    month = pd.Series(pan.dates.year * 12 + pan.dates.month, index=pan.dates)
    market = pan.close["SPY"].pct_change(fill_method=None)
    max_prev, ivol_prev, season = {}, {}, {}
    month_ret = close.groupby(month).last().pct_change(fill_method=None)   # 달별 종가 대 전달 종가
    for m in sorted(month.unique()):
        days = month.index[month == m - 1]
        if len(days):
            r, mk = ret.loc[days], market.loc[days]
            max_prev[m] = r.max()
            beta = r.apply(lambda col: np.polyfit(mk[col.notna() & mk.notna()], col[col.notna() & mk.notna()], 1)
                           if (col.notna() & mk.notna()).sum() >= 15 else (np.nan, np.nan))
            resid = r - (mk.to_numpy()[:, None] * beta.iloc[0].to_numpy()[None, :] + beta.iloc[1].to_numpy()[None, :])
            ivol_prev[m] = resid.std(ddof=1).where(r.notna().sum() >= 15)
        same = [x for x in month_ret.index if x < m and (x - m) % 12 == 0]
        past = month_ret.loc[same]
        season[m] = past.mean().where(past.notna().sum() >= 2)
    first = month.index[tools.month_start(pan.dates)]
    out = {}
    for name, table in (("max", max_prev), ("ivol", ivol_prev), ("season", season)):
        frame = pd.DataFrame(np.nan, index=pan.dates, columns=close.columns)
        for day in first:
            if month[day] in table:
                frame.loc[day] = table[month[day]].reindex(close.columns)
        out[name] = frame
    return out


def build_filters(weights: pd.DataFrame):
    held = list(weights.columns)
    pan = panel_for(held)
    days = weights.index
    close = pan.close
    vix = close["^VIX"]
    crisis = tools.vix_regime(vix, 126, 0.8, crisis=True)
    calm = tools.vix_regime(vix, 126, 0.2, crisis=False)
    soxx_below = close["SOXX"] < close["SOXX"].rolling(100).mean()
    scores = stock_scores(pan)
    hot = rsi(close[pan.tradable])

    def applied(flag):      # t 종가 신호 -> t+1 구간
        return flag.shift(1).reindex(days).fillna(False).astype(bool)

    exposure = {
        "E1 VIX 위기": applied(crisis), "E2 VIX 평온 아님": applied(~calm & vix.notna()),
        "E3 산업 위상 경보": applied(overlay_warning("industry_phase_overlay")),
        "E4 규모·스타일 상관 경보": applied(overlay_warning("size_value_correlation_overlay")),
    }
    filters = {}
    for name, flag in exposure.items():
        for tag, level in (("a 절반", 0.5), ("b 현금", 0.0)):
            scale = pd.DataFrame(1.0, index=days, columns=held)
            scale.loc[flag.to_numpy()] = level
            filters[f"{name}{tag[0]}({tag[2:]})"] = scale
    veto = {
        "V1 복권주(MAX 상위)": [(f, monthly_rank_flags(pan, scores["max"], f, True)) for f in (0.10, 0.20)],
        "V2 고IVOL": [(f, monthly_rank_flags(pan, scores["ivol"], f, True)) for f in (0.10, 0.20)],
        "V3 계절성 하위": [(f, monthly_rank_flags(pan, scores["season"], f, False)) for f in (0.10, 0.20)],
        "V4 RSI 과열": [(70, hot >= 70), (80, hot >= 80)],
    }
    for name, pair in veto.items():
        for tag, (level, flags) in zip("ab", pair):
            scale = 1.0 - applied(flags.reindex(columns=held).fillna(False)).astype(float)
            filters[f"{name}{tag}({level})"] = scale
    reference = pd.DataFrame(1.0, index=days, columns=held)
    reference.loc[applied(soxx_below).to_numpy()] = 0.0
    filters["R0 SOXX 100일선 아래 현금(참고)"] = reference
    return filters


# --- 평가 ---------------------------------------------------------------------
def run(weights, rets, scale) -> pd.Series:
    w = weights * scale
    traded = (w - weights).diff().abs().sum(axis=1)       # 필터 때문에 생긴 매매만
    traded.iloc[0] = (w - weights).iloc[0].abs().sum()
    return (w * rets.fillna(0.0)).sum(axis=1) - COST * traded


def total(series) -> float:
    return float((1 + series).prod() - 1)


def drawdown(series) -> float:
    curve = (1 + series).cumprod()
    return float((curve / curve.cummax().clip(lower=1.0) - 1).min())


def windows(index):
    out = {"full": index, "h1": index[index < P.HALF_SPLIT], "h2": index[index >= P.HALF_SPLIT],
           "recent": index[index >= P.RECENT_START]}
    for q, (a, b) in enumerate((("01-01", "04-01"), ("04-01", "07-01"), ("07-01", "10-01"), ("10-01", "12-32")), 1):
        out[f"q{q}"] = index[(index.strftime("%m-%d") >= a) & (index.strftime("%m-%d") < b)]
    for i, crash in enumerate(P.CRASHES, 1):
        after = index[index > crash["trough"]][: P.REBOUND_DAYS]
        out[f"crash{i}"] = index[(index > crash["peak"]) & (index <= crash["trough"])].append(after)
    return out


def shifted(scale: pd.DataFrame, k: int) -> pd.DataFrame:
    return pd.DataFrame(np.roll(scale.to_numpy(), k, axis=0), index=scale.index, columns=scale.columns)


def assess(name, weights, rets, scale, base) -> dict:
    series = run(weights, rets, scale)
    win = windows(series.index)
    row = {"name": name, "active_days": int((scale.to_numpy() < 1).any(axis=1).sum()),
           "veto_name_days": int(((scale.to_numpy() < 1) & (weights.to_numpy() > 0)).sum())}
    for key, days in win.items():
        row[key] = total(series.reindex(days))
        row[f"{key}_base"] = total(base.reindex(days))
    row["mdd"], row["mdd_base"] = drawdown(series), drawdown(base)
    forward, on = [], []
    for prev, nxt in (("q1", "q2"), ("q2", "q3"), ("q3", "q4")):
        use = row[prev] > row[f"{prev}_base"]
        on.append(bool(use))
        forward.append((series if use else base).reindex(win[nxt]))
    row["forward"] = total(pd.concat(forward))
    row["forward_base"] = total(base.reindex(win["q2"].append(win["q3"]).append(win["q4"])))
    row["forward_on"] = on
    placebo = [total(run(weights, rets, shifted(scale, k))) for k in range(MIN_SHIFT, len(scale) - MIN_SHIFT + 1)]
    row["placebo_p"] = float(np.mean([x >= row["full"] for x in placebo]))
    row["placebo_n"] = len(placebo)
    crashes = sum(row[f"crash{i}"] > row[f"crash{i}_base"] + 1e-12 for i in range(1, len(P.CRASHES) + 1))
    calmar = lambda r, d: r / abs(d) if d < 0 else float("inf")
    row["gates"] = {
        "P1 최근 분기": row["recent"] > row["recent_base"] + 1e-12,
        "P2 급락 3건": crashes >= 2,
        "P3 전체": (1 + row["full"]) >= 0.9 * (1 + row["full_base"]) and calmar(row["full"], row["mdd"]) > calmar(row["full_base"], row["mdd_base"]),
        "P4 이동 전방": row["forward"] > row["forward_base"] + 1e-12,
        "P5 자리 바꾸기": row["placebo_p"] < 0.10,
    }
    row["crashes_better"] = int(crashes)
    row["pass"] = all(row["gates"].values())
    return row


def main():
    weights, rets, base = baseline()
    filters = build_filters(weights)
    rows = [assess(name, weights, rets, scale, base) for name, scale in filters.items()]
    singles = {r["name"]: r for r in rows}
    exposure = [n for n in filters if n.startswith("E") and singles[n]["gates"]["P1 최근 분기"] and singles[n]["gates"]["P2 급락 3건"]]
    veto = [n for n in filters if n.startswith("V") and singles[n]["gates"]["P1 최근 분기"] and singles[n]["gates"]["P2 급락 3건"]]
    combos = [assess(f"{a} + {b}", weights, rets, filters[a] * filters[b], base) for a in exposure for b in veto]
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {"first_day": str(base.index[0].date()), "last_day": str(base.index[-1].date()), "cost_per_side": COST,
               "baseline": {"full": total(base), "mdd": drawdown(base)}, "singles": rows, "combos": combos,
               "combo_inputs": {"exposure": exposure, "veto": veto}}
    (OUT / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pct = lambda v: f"{v * 100:+.1f}%"
    print(f"기준선 {payload['first_day']}~{payload['last_day']}: 전체 {pct(total(base))}, 낙폭 {pct(drawdown(base))}")
    for r in rows + combos:
        g = "".join("○" if v else "×" for v in r["gates"].values())
        print(f"{r['name']:<34} 날 {r['active_days']:>3} | 전체 {pct(r['full']):>8} 상 {pct(r['h1']):>8} 하 {pct(r['h2']):>7} "
              f"최근 {pct(r['recent']):>7} 낙폭 {pct(r['mdd']):>7} | 급락 {r['crashes_better']}/3 전방 {pct(r['forward'] - r['forward_base']):>7} "
              f"p {r['placebo_p']:.2f} | {g} {'통과' if r['pass'] else ''}")
    print(f"조합 {len(combos)}개 (전체 비중 {len(exposure)} x 종목 빼기 {len(veto)})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
