"""기사의 변동성 완화와 SOXX 저점 유지 재생. 저장소 루트에서 이 파일을 실행한다."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from desk import bottom, bottom_outlook, bottom_volatility as volatility, config
from desk.common import clean, write_atomic


START, H1_END, END = map(pd.Timestamp, ("2026-01-02", "2026-06-30", "2026-12-01"))
WARMUP = "2025-08-01"
ETP_STATS = "https://cdn.cboe.com/data/us/options/market_statistics/daily/{}_daily_options"
NEIGHBORS, MIN_NEIGHBORS, MIN_ALTERNATIVE, LOOKBACK = 12, 8, 5, 63
LABELS = {
    "vix10": "VIX 하루 10% 이상 하락",
    "joint": "VIX·VXN·30일−3개월 동반 하락",
    "reset": "30일−3개월 양수에서 0 이하",
    "near": "동반 하락 + 9일−30일 0 이하",
    "vvix": "동반 하락 + VVIX 하락",
    "cash": "동반 하락 + SOXX·QQQ·RSP 상승",
    "pcr": "Cboe ETP 풋/콜 거래량 비율 하락",
    "joint_pcr": "동반 하락 + ETP 풋/콜 거래량 비율 하락",
    "skew": "동반 하락 + SKEW 하락",
}


def etp_ratio(day: pd.Timestamp) -> float:
    date = day.date().isoformat()
    path = HERE / "cache" / f"{date}.json"
    if path.exists():
        stats = json.loads(path.read_text(encoding="utf-8"))
    else:
        response = requests.get(ETP_STATS.format(date), timeout=10)
        response.raise_for_status()
        stats = response.json()
        write_atomic(path, stats, indent=None)
    volume = next(row for row in stats["EXCHANGE TRADED PRODUCTS"] if row["name"] == "VOLUME")
    return int(volume["put"]) / int(volume["call"])


def download() -> None:
    calendar = config.market_calendar()
    sessions = calendar.sessions_in_range(WARMUP, END)
    with ThreadPoolExecutor(max_workers=4) as pool:
        indexes = (*volatility.INDEXES, "VVIX", "SKEW")
        columns = dict(zip(indexes, pool.map(volatility.fetch_history, indexes)))
        days = sessions[sessions >= calendar.previous_session(START)]
        etp = pd.Series(list(pool.map(etp_ratio, days)), index=days)
    for ticker in ("SOXX", "QQQ", "SPY", "RSP"):
        columns[ticker] = bottom.fetch(ticker, WARMUP)
        bottom.check_split(columns[ticker].loc[:END], ticker)
    data = pd.DataFrame(columns).reindex(sessions).assign(ETP_PC=etp)
    data.to_csv(HERE / "inputs.csv", index_label="date", float_format="%.10g", lineterminator="\n")


def make_panel(data: pd.DataFrame, lag: int = 0) -> pd.DataFrame:
    moves = volatility.measures(data)
    changes = moves.diff().round(4)
    close = data["SOXX"]
    returns = data[["SOXX", "QQQ", "RSP"]].pct_change(fill_method=None)
    panel = bottom.frame(close)
    panel["early"] = panel["up"] < bottom.CONFIRM
    panel["episode"] = (panel["in_dd"] & ~panel["in_dd"].shift(fill_value=False)).cumsum()
    panel["soxx_day"] = returns["SOXX"]
    panel["maturity"] = pd.Series(panel.index, index=panel.index).shift(-bottom.HOLD)
    panel["min10"] = close.rolling(bottom_outlook.HORIZON).min().shift(-bottom_outlook.HORIZON) / close - 1
    panel["joint"] = volatility.simultaneous_easing(changes)
    panel["vix10"] = moves["VIX"].pct_change(fill_method=None) <= -0.10
    spread = moves["VIX_VIX3M"]
    panel["reset"] = (spread.shift(1) > 0) & (spread <= 0)
    panel["near"] = panel["joint"] & (moves["VIX9D_VIX"] <= 0)
    panel["vvix"] = panel["joint"] & (data["VVIX"].diff() < 0)
    panel["cash"] = panel["joint"] & returns.gt(0).all(axis=1)
    panel["pcr"] = data["ETP_PC"].diff() < 0
    panel["joint_pcr"] = panel["joint"] & panel["pcr"]
    panel["skew"] = panel["joint"] & (data["SKEW"].diff() < 0)
    # Compare all candidates on the same days. Missing data are never read as a false signal.
    clean_inputs = data.notna().all(axis=1)
    tested_inputs = clean_inputs & clean_inputs.shift(fill_value=False)
    if lag:
        panel[list(LABELS)] = panel[list(LABELS)].shift(lag, fill_value=False)
    valid = clean_inputs & tested_inputs.shift(lag, fill_value=False) & panel["in_dd"] & panel["up"].notna()
    return panel.loc[valid].loc[START:END]


def observations(rows: pd.DataFrame) -> dict:
    done = rows.loc[rows["maturity"].notna() & rows["hold"].notna()]
    return {"n": len(done), "hits": int(done["hold"].sum()), "episodes": int(done["episode"].nunique()),
            "pending": int(rows["maturity"].isna().sum()), "min10_mean_pct": float(rows["min10"].mean() * 100),
            "min10_n": int(rows["min10"].count())}


def matched(rows: pd.DataFrame) -> dict:
    """Coarsely match on the SOXX rebound and that day's return, within 3 pp each."""
    found = []
    complete = rows.loc[rows["maturity"].notna() & rows["hold"].notna()]
    controls = complete.loc[~complete["joint"]]
    for day, row in complete.loc[complete["joint"]].iterrows():
        gaps = controls[["up", "soxx_day"]].sub(row[["up", "soxx_day"]]).abs()
        comparable = gaps.loc[gaps.le(0.03).all(axis=1)]
        if not comparable.empty:
            other = comparable.sum(axis=1).idxmin()
            found.append((day, other))
    left, right = (list(col) for col in zip(*found)) if found else ([], [])
    return {"easing": observations(complete.loc[left]), "matched_other": observations(complete.loc[right]),
            "unique_other": len(set(right))}


def forecast_losses(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Nearest price-only days, with or without one extra indicator. Ascertain outcomes before use."""
    loss, active = {}, {}
    early = panel.loc[panel["early"]]
    mature = early.loc[early["maturity"].notna() & early["hold"].notna()]
    price_only = ["up", "soxx_day"]
    for day, row in mature.iterrows():
        prior = mature.loc[mature["maturity"] < day]
        if len(prior) < MIN_NEIGHBORS:
            continue
        similar = prior.loc[prior[price_only].sub(row[price_only]).abs().sum(axis=1).sort_values(kind="stable").index]
        baseline = similar["hold"].head(NEIGHBORS)
        predict = lambda y: (y.sum() + 1) / (len(y) + 2)
        p0 = predict(baseline)
        loss[day] = {"price": (p0 - row["hold"]) ** 2}
        active[day] = {}
        for name in LABELS:
            subgroup = similar.loc[similar[name] == row[name], "hold"].head(NEIGHBORS)
            usable = len(subgroup) >= MIN_ALTERNATIVE and not subgroup.index.equals(baseline.index)
            p = predict(subgroup) if usable else p0
            loss[day][name] = (p - row["hold"]) ** 2
            active[day][name] = usable
    return pd.DataFrame.from_dict(loss, orient="index"), pd.DataFrame.from_dict(active, orient="index")


def select(loss: pd.DataFrame, active: pd.DataFrame) -> str:
    if len(loss) < 10:
        return "price"
    eligible = [name for name in LABELS if active[name].sum() >= 5]
    means = loss[["price", *eligible]].mean()
    return str(means.idxmin())


def replay(data: pd.DataFrame) -> dict:
    panel = make_panel(data)
    recent = data.index[-LOOKBACK]
    periods = {"h1": panel.loc[:H1_END], "h2": panel.loc["2026-07-01":],
               "q3": panel.loc["2026-07-01":"2026-09-30"], "q4": panel.loc["2026-10-01":],
               "recent63": panel.loc[recent:], "year": panel}
    summary = {}
    for tag, rows in periods.items():
        stats = {}
        for stage, group in rows.groupby("early"):
            stats["early" if stage else "confirmed"] = {
                "all": observations(group),
                "candidates": {name: {"on": observations(group.loc[group[name]]),
                                      "off": observations(group.loc[~group[name]])} for name in LABELS},
                "joint_matched": matched(group),
            }
        summary[tag] = stats

    loss, active = forecast_losses(panel)
    h1 = loss.loc[panel.loc[loss.index, "maturity"] <= H1_END]
    fixed = select(h1, active.loc[h1.index])
    moving = pd.Series(index=loss.index, dtype=float)
    chosen = {}
    h2 = loss.loc["2026-07-01":]
    for month, rows in h2.groupby(h2.index.to_period("M")):
        start = max(month.start_time, data.index[0])
        anchor = data.index.searchsorted(start)
        as_of = panel.loc[loss.index, "maturity"]
        history = loss.loc[(as_of >= data.index[max(0, anchor - LOOKBACK)]) & (as_of < start)]
        key = select(history, active.loc[history.index])
        chosen[str(month)] = {"selected": key, "train_n": len(history), "test_n": len(rows)}
        moving.loc[rows.index] = rows[key]
    errors = h2.assign(moving=moving, fixed=h2[fixed])
    scores = {tag: {"n": len(subset), **subset.mean().to_dict()}
              for tag, subset in ((tag, errors.loc[errors.index.intersection(rows.index)])
                                  for tag, rows in periods.items() if tag in ("h2", "q3", "q4", "recent63"))}
    late_panel = make_panel(data, lag=1)
    late_loss, _ = forecast_losses(late_panel)
    delay = {}
    for tag, since in (("h2", "2026-07-01"), ("recent63", recent)):
        late_rows = late_panel.loc[since:].loc[lambda rows: rows["early"]]
        err = late_loss.loc[since:, ["price", "joint"]]
        delay[tag] = {"on": observations(late_rows.loc[late_rows["joint"]]),
                      "off": observations(late_rows.loc[~late_rows["joint"]]),
                      "brier": err.mean().to_dict()}
    now_days = panel.loc["2026-11-19":, ["close", "low", "up", "early", *LABELS]].copy()
    return {"as_of": END.date().isoformat(), "recent_from": recent.date().isoformat(),
            "last_mature_signal": data.index[-bottom.HOLD - 1].date().isoformat(),
            "definitions": LABELS, "periods": summary, "fixed": fixed, "h1_train_n": len(h1),
            "monthly": chosen, "brier": scores, "delay": delay,
            "case": {str(d.date()): r for d, r in now_days.to_dict("index").items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Cboe·Yahoo 확정값으로 연구 입력 다시 받기")
    if parser.parse_args().download:
        download()
    inputs = pd.read_csv(HERE / "inputs.csv", index_col="date", parse_dates=True)
    result = clean(replay(inputs))
    write_atomic(HERE / "results.json", result)
    print(json.dumps({"as_of": result["as_of"], "fixed": result["fixed"], "monthly": result["monthly"],
                      "h2": result["brier"]["h2"], "recent63": result["brier"]["recent63"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
