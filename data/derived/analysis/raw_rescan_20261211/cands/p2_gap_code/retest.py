"""Replay the five p2_gap candidates using the grids declared in their cards."""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import exchange_calendars as calendars
import numpy as np
import pandas as pd

CANDS = Path(__file__).resolve().parents[1]
ANALYSIS = CANDS.parents[1]
ROOT = ANALYSIS.parents[2]
ORIG = ANALYSIS / "sox_open_switch"
ET = "America/New_York"
YEAR_START, MAIN_START, RECENT_START, END = "2026-01-02", "2026-07-01", "2026-10-01", "2026-12-10"
PREVIOUS = "2025-12-31"
QUOTE_END, SIGN_END = "2026-11-03", "2026-10-28"
MIN_TRADES = 15
SYMBOLS = ("SOXL", "SOXS")
MONTHS = pd.period_range("2026-07", "2026-12", freq="M")
SHARED = ANALYSIS / "soxs_minute_run_20261211" / "cache"
DELTA_SOXS = ANALYSIS / "soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet"
DELTA_SOXL = CANDS / "soxs-premarket-gap-fade/cache/SOXL.parquet"
OLD_QUOTES = ORIG / "cache/premarket_fade_quotes.parquet"
QUOTE_CSV = ORIG / "results/premarket_quote_trades.csv"
SIGN_CSV = ORIG / "results/confirm_daily_F3C_decide-09_00_exit-09_45_mode-fade_sig-gap_std.csv"
COST_TABLE = ORIG / "cost_table.json"
sys.path.insert(0, str(ROOT))
from gbrc import manifest  # noqa: E402


@dataclass(frozen=True)
class Setting:
    gap_pct: int
    decide: str
    exit: str
    two_sided: bool = False

    @property
    def entry(self):
        return clock(minute(self.decide) + 1)


@dataclass(frozen=True)
class Candidate:
    setting: Setting
    original_basis: str


CANDIDATES = {
    "soxs-premarket-gap-fade": Candidate(Setting(5, "09:00", "09:59"), "quote"),
    "soxl-pre-gap3-soxs-0959": Candidate(Setting(3, "09:00", "09:59"), "close"),
    "soxl-pre-gap5-soxs-0959": Candidate(Setting(5, "09:00", "09:59"), "close"),
    "soxl-pre-gap3-soxs-0945": Candidate(Setting(3, "09:00", "09:45"), "close"),
    "sox-premarket-gap-sign-fade": Candidate(Setting(0, "09:00", "09:45", True), "modeled"),
}


def minute(label):
    hour, mins = map(int, label.split(":"))
    return 60 * hour + mins


def clock(value):
    return f"{value // 60:02d}:{value % 60:02d}"


def rel(path):
    return path.relative_to(ROOT).as_posix()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def original_path(two_sided, sym):
    folder = "alp1m" if two_sided else "alp1m_premarket_fade"
    return ORIG / "cache" / folder / f"{sym}.parquet"


def inputs(two_sided):
    common = [SHARED / f"m1_{sym}.parquet" for sym in SYMBOLS] + [DELTA_SOXL, DELTA_SOXS]
    common += [original_path(two_sided, sym) for sym in SYMBOLS]
    return common + ([SIGN_CSV, COST_TABLE] if two_sided else [QUOTE_CSV, OLD_QUOTES])


def read_minutes(path, first=PREVIOUS):
    file = pd.read_parquet(path)
    if "start" in file:
        # The original rules sample SIP prints outside the overnight session.
        file = file.loc[file["feed"].eq("sip")].set_index("start")
    file = file.rename(columns=str.lower).loc[:, ["close", "volume"]]
    file.index = file.index.tz_convert(ET)
    return file.between_time("04:00", "19:59").sort_index().loc[first:END]


class Replay:
    def __init__(self, two_sided):
        self.two_sided = two_sided
        original_end = SIGN_END if two_sided else QUOTE_END
        schedule = calendars.get_calendar("XNYS").schedule.loc[PREVIOUS:END]
        self.days = schedule.index
        last_minute = schedule["close"].dt.tz_convert(ET)
        last_minute = last_minute.dt.hour * 60 + last_minute.dt.minute - 1
        self.raw, self.close, self.overlap = {}, {}, {}
        for sym, delta in zip(SYMBOLS, (DELTA_SOXL, DELTA_SOXS)):
            old = read_minutes(original_path(two_sided, sym))
            current = read_minutes(SHARED / f"m1_{sym}.parquet")
            extra = read_minutes(delta, END)
            if any(part.index.has_duplicates for part in (old, current, extra)):
                raise ValueError(f"중복 원분봉 {sym}")
            overlap = old.index.intersection(current.index)
            ratio = old.loc[overlap, "close"] / current.loc[overlap, "close"]
            if overlap.empty or not np.isfinite(ratio).all() or (ratio - 1).abs().max() > .001:
                raise ValueError(f"과거와 연장 {sym} 가격 단위 불일치")
            self.overlap[sym] = {
                "common_minutes": len(overlap),
                "close_mismatches": int(((ratio - 1).abs() > 1e-9).sum()),
                "max_relative_difference": float((ratio - 1).abs().max()),
            }
            extension_start = (pd.Timestamp(original_end) + pd.Timedelta(days=1)).date().isoformat()
            frame = pd.concat([old.loc[:original_end], current.loc[extension_start:], extra])
            if frame.index.has_duplicates:
                raise ValueError(f"이어 붙인 분봉 중복 {sym}")
            rth = frame.between_time("09:30", "12:59")
            if not self.days.equals(pd.DatetimeIndex(rth.index.tz_localize(None).normalize().unique())):
                raise ValueError(f"{sym} 분봉 거래일과 XNYS 달력 불일치")
            close = self.matrix(frame["close"])
            volume = self.matrix(frame["volume"]).fillna(0)
            self.raw[sym] = close.where(volume.gt(0) & close.gt(0) & np.isfinite(close))
            self.close[sym] = close.ffill(axis=1)
            if sym == "SOXL":
                if two_sided:
                    # Original F3 uses the SOXL volume heuristic and forward-filled closes.
                    half = volume.loc[:, 780:959].sum(axis=1) < .15 * volume.loc[:, 570:779].sum(axis=1)
                    rth_last = np.where(half, 779, 959)
                    self.half_day_differences = self.days[rth_last != last_minute].strftime("%Y-%m-%d").tolist()
                    signal_close = self.close[sym]
                else:
                    rth_last = last_minute.to_numpy()
                    self.half_day_differences = []
                    signal_close = self.raw[sym]
                self.prev_close = pd.Series(signal_close.to_numpy()[
                    np.arange(len(self.days)), rth_last - 240], index=self.days).shift()

    def matrix(self, values):
        stamps = values.index
        dates = stamps.tz_localize(None).normalize()
        return (values.groupby([dates, stamps.hour * 60 + stamps.minute]).first()
                .unstack().reindex(index=self.days, columns=range(240, 1200)))

    def trades(self, setting):
        decide, exit_fill = minute(setting.decide), minute(setting.exit)
        sig_bar, exit_bar = decide - 1, exit_fill - 1
        prices = self.close if self.two_sided else self.raw
        gap = prices["SOXL"][sig_bar].div(self.prev_close) - 1
        threshold = setting.gap_pct / 100
        valid = gap.notna()
        if not self.two_sided:
            # BRIEF8 required actual trades in both SOXS and the SOXL mirror.
            for sym in SYMBOLS:
                valid &= prices[sym][decide].notna() & prices[sym][exit_bar].notna()
        pieces = []
        for sym, side in (("SOXS", gap.gt(0) & gap.ge(threshold - 1e-12)),
                          ("SOXL", gap.lt(0) & gap.le(-threshold + 1e-12))):
            if sym == "SOXL" and not self.two_sided:
                continue
            eligible = valid & side
            if self.two_sided:
                eligible &= prices[sym][sig_bar].notna()
            entry, exit_ = prices[sym].loc[eligible, decide], prices[sym].loc[eligible, exit_bar]
            held = self.close[sym].loc[eligible, decide:exit_bar]
            piece = pd.DataFrame({"symbol": sym, "gap": gap[eligible], "entry": entry,
                                  "exit": exit_, "ret": exit_.div(entry) - 1,
                                  "synthetic_fill": self.raw[sym].loc[eligible, [decide, exit_bar]].isna().any(axis=1)})
            piece["mark_path"] = list(held.div(entry, axis=0).to_numpy())
            pieces.append(piece)
        trades = pd.concat(pieces).sort_index().loc[YEAR_START:]
        if trades.index.has_duplicates or not np.isfinite(trades["ret"]).all():
            raise ValueError("중복 거래 또는 비유한 손익")
        return trades, {
            "missing_signal_days": gap.loc[YEAR_START:][lambda g: g.isna()].index.strftime("%Y-%m-%d").tolist(),
            "missing_execution_days": valid.loc[YEAR_START:][lambda v: ~v & gap.notna()].index.strftime("%Y-%m-%d").tolist(),
            "synthetic_fill_days": trades.index[trades["synthetic_fill"]].strftime("%Y-%m-%d").tolist(),
        }


def cum(returns):
    return float(np.prod(1 + np.asarray(returns, dtype=float)) - 1)


def drawdown(equity):
    equity = np.r_[1.0, equity]
    return float(np.min(equity / np.maximum.accumulate(equity) - 1))


def metrics(trades, *, detailed=False):
    returns = trades["ret"].to_numpy()
    equity = np.cumprod(1 + returns)
    result = {"trades": len(returns), "cum": cum(returns), "mdd": drawdown(equity),
              "win": float(np.mean(returns > 0)) if len(returns) else None,
              "mean": float(np.mean(returns)) if len(returns) else None,
              "std": float(np.std(returns, ddof=1)) if len(returns) > 1 else None}
    if detailed:
        top = np.flatnonzero(returns > 0)
        top = top[np.argsort(-returns[top], kind="stable")[:3]]
        worst = int(np.argmin(returns)) if len(returns) else None
        marks = [capital * path for capital, path in zip(np.r_[1.0, equity], trades["mark_path"])]
        result.update(
            intraday_close_mdd=drawdown(np.concatenate(marks)) if marks else None,
            worst_trade=trade_record(trades, worst) if worst is not None else None,
            top3_removed=[trade_record(trades, i) for i in top],
            cum_without_top3=cum(np.delete(returns, top)),
            cost_sensitivity={f"{cost:.4f}": cum((1 + returns) * (1 - cost) / (1 + cost) - 1)
                              for cost in (.001, .0025)},
        )
    return result


def trade_record(trades, i):
    row = trades.iloc[i]
    return {"day": trades.index[i].date().isoformat(), "symbol": row["symbol"],
            "ret": float(row["ret"])}


def subset(trades, start, end):
    return trades.loc[start:end]


def original_reproduction(candidate, trades):
    if candidate.setting.two_sided:
        path = SIGN_CSV
        observed = subset(trades, MAIN_START, SIGN_END).copy()
        original_close = observed.copy()
        table = json.loads(COST_TABLE.read_text(encoding="utf-8"))
        buy = observed["symbol"].map({sym: table[sym]["pre"] for sym in SYMBOLS})
        sell = observed["symbol"].map({sym: table[sym]["early"] for sym in SYMBOLS})
        observed["ret"] = (1 + observed["ret"]) * (1 - sell) / (1 + buy) - 1
        expected = pd.read_csv(path, parse_dates=["day"]).set_index("day").query("period == 'conf'")
        np.testing.assert_array_equal(expected.index[expected["n"].eq(1)], observed.index)
        daily = observed["ret"].reindex(expected.index, fill_value=0)
        errors = daily - expected["ret_pct"] / 100
        np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-12)
        return {"source": rel(path), "window": [MAIN_START, SIGN_END],
                "original_cost_model": metrics(observed), "cost_free": metrics(original_close),
                "original_daily_mean": float(daily.mean()), "original_q4": metrics(observed.loc[RECENT_START:]),
                "max_daily_error": float(errors.abs().max()), "daily_rows": len(expected)}

    sys.path.insert(0, str(ORIG / "code"))
    from premarket_quotes import audit_trade, aware_timestamp

    setting = candidate.setting
    raw_quotes = pd.read_parquet(OLD_QUOTES).to_dict("records")
    lookup = {(row["sym"], aware_timestamp(row["target"]).isoformat()): row for row in raw_quotes}
    exact = subset(trades, YEAR_START, QUOTE_END)
    reference = pd.read_csv(QUOTE_CSV, parse_dates=["day"], dtype={"exit_actual_et": str})
    reference = reference.loc[(reference["threshold_pct"] == setting.gap_pct)
                              & (reference["exit_actual_et"] == setting.exit) & (reference["year"] == 2026)]
    reference = reference.set_index("day")
    np.testing.assert_array_equal(exact.index, reference.index)
    np.testing.assert_allclose(exact[["entry", "exit"]], reference[["entry_bar_close", "exit_bar_close"]],
                               rtol=0, atol=1e-10)
    quote_trades = exact.copy()
    quote_returns = []
    for day, row in exact.iterrows():
        entry_at = pd.Timestamp(f"{day.date()} {setting.entry}", tz=ET)
        exit_at = pd.Timestamp(f"{day.date()} {setting.exit}", tz=ET)
        entry, exit_ = (lookup[("SOXS", aware_timestamp(stamp).isoformat())] for stamp in (entry_at, exit_at))
        audited = audit_trade(entry, exit_, row["entry"], row["exit"])
        if not audited["quote_valid"]:
            raise ValueError(audited["quote_reason"])
        quote_returns.append(audited["quote_return_pct"] / 100)
    quote_trades["ret"] = quote_returns
    errors = quote_trades["ret"] - reference["quote_return_pct"] / 100
    np.testing.assert_allclose(errors, 0, rtol=0, atol=1e-12)
    return {"source": rel(QUOTE_CSV), "window": [MAIN_START, QUOTE_END],
            "cost_free": metrics(exact.loc[MAIN_START:]), "actual_quote": metrics(quote_trades.loc[MAIN_START:]),
            "actual_quote_full_original_year": metrics(quote_trades),
            "cost_free_q4": metrics(exact.loc[RECENT_START:]),
            "actual_quote_q4": metrics(quote_trades.loc[RECENT_START:]),
            "max_trade_error": float(errors.abs().max()), "historical_quote_trades": len(quote_trades)}


def grid(two_sided):
    axes = ((0, 1, 2), ("09:00", "09:15", "09:25")) if two_sided else ((3, 4, 5, 6, 8), ("09:00",))
    return [Setting(gap, decide, exit_, two_sided)
            for gap, decide, exit_ in itertools.product(*axes, ("09:45", "09:52", "09:59"))]


def rank(samples, method):
    ranked = []
    for setting, measured in samples.items():
        if method == "vol":
            if measured["trades"] < MIN_TRADES or measured["mdd"] == 0:
                continue
            score = measured["cum"] / abs(measured["mdd"])
        else:
            if not measured["trades"]:
                continue
            score = measured["cum"]
        ranked.append((setting, measured, score))
    if not ranked:
        return []
    best = max(row[2] for row in ranked)
    return [row for row in ranked if abs(row[2] - best) <= 1e-12]


def selection(rows, later=None):
    entries = []
    for setting, measured, score in rows:
        entry = {"setting": asdict(setting), "metrics": measured, "score": score}
        if later is not None:
            entry["later"] = later[setting]
        entries.append(entry)
    scope = "metrics" if later is None else "later"
    result = {"winners": entries}
    for name in ("cum", "mdd"):
        values = [entry[scope][name] for entry in entries]
        result[f"mean_{name}"] = float(np.mean(values)) if values else None
        result[f"worst_{name}"] = min(values) if values else None
    return result


def forward(samples, fit_start, fit_end, test_start, test_end):
    train = {setting: metrics(subset(trades, fit_start, fit_end)) for setting, trades in samples.items()}
    test = {setting: metrics(subset(trades, test_start, test_end)) for setting, trades in samples.items()}
    return {"fit": [fit_start, fit_end], "test": [test_start, test_end],
            "max_point": selection(rank(train, "raw"), test),
            "vol_adjusted_best": selection(rank(train, "vol"), test)}


def forward_result(samples):
    result = forward(samples, MAIN_START, "2026-09-29", RECENT_START, END)
    result["rolling_two_months"] = {}
    for month in MONTHS[2:]:
        fit_start = str((month - 2).start_time.date())
        fit_end = str((month - 1).end_time.date())
        test_start = str(month.start_time.date())
        test_end = min(str(month.end_time.date()), END)
        result["rolling_two_months"][str(month)] = forward(samples, fit_start, fit_end, test_start, test_end)
    return result


def pct(value):
    return f"{value:+.2%}" if value is not None else "해당 없음"


def picked_label(result, *, later=False):
    if not result["winners"]:
        return "해당 없음"
    if len(result["winners"]) > 1:
        return f"{len(result['winners'])}개 동률 평균 {pct(result['mean_cum'])}, 최악 {pct(result['worst_cum'])}"
    pick = result["winners"][0]
    rule = pick["setting"]
    measured = pick["later"] if later else pick["metrics"]
    return (f"{rule['gap_pct']}%·{rule['decide']} 판단·{rule['exit']} 청산, "
            f"{measured['trades']}건 {pct(measured['cum'])} / 낙폭 {pct(measured['mdd'])}")


def update_card(path, result, basis):
    text = path.read_text(encoding="utf-8")
    frozen_grid = text.split("<!-- grid -->")[1].strip()
    head = text.splitlines()[0]
    base, monthly = result["baseline_rule_metrics"], result["monthly"]
    fwd, original = result["forward"], result["original_reproduction"]
    original_mark = {"modeled": "original_cost_model", "quote": "actual_quote", "close": "cost_free"}[basis]
    o = original[original_mark]
    reference = (f"비용 0% 분봉 종가 {pct(original['cost_free']['cum'])}, "
                 f"실측 호가 {pct(original['actual_quote']['cum'])}." if not result["rule"]["two_sided"] else
                 f"원 연구 비용 적용 {pct(o['cum'])}, 비용 0% 분봉 종가 {pct(original['cost_free']['cum'])}.")
    worst = base["worst_trade"]
    rolling = " · ".join(f"{key[5:]}월 {pct(val['max_point']['worst_cum'])}/{pct(val['vol_adjusted_best']['worst_cum'])}"
                         for key, val in fwd["rolling_two_months"].items())
    vol_winner = result["vol_adjusted_best"]["winners"]
    vol_score = f" · 배율 {vol_winner[0]['score']:.2f}" if vol_winner else ""
    notes = "\n".join([
        f"- 원 연구 구간({original['window'][0]}~{original['window'][1]})을 재현했다. "
        f"{o['trades']}건 누적은 {reference} "
        f"{result['notes'][0]}",
        f"- 7~9월 1위의 10월 이후 성적은 누적 기준 {picked_label(fwd['max_point'], later=True)}, "
        f"변동성 조정 기준 {picked_label(fwd['vol_adjusted_best'], later=True)}였다. "
        f"직전 두 달 이동 전방(누적 1위 / 변동성 조정 1위)은 {rolling}.",
        f"- 본 구간에서 한 번도 지지 않은 설정은 {len(result['zero_drawdown_configs'])}개다. 월별 누적은 "
        + " · ".join(f"{key[5:]}월 {pct(val['cum'])}({val['trades']}건)" for key, val in monthly.items()) + ".",
        f"- {result['implementable_kst']} {result['notes'][1]} 동일한 2026년 자료의 재탐색이다.",
        "- 신호는 판단 직전 완료된 봉과 이전 거래일 정규장 마감만 사용한다. "
        "한 자리씩 체결하며, 보유 중 1분 종가로 평가했다. "
        f"입력 해시 {result['data_inputs']['sha12']}. [입력 목록](inputs_manifest.json)",
    ])
    verdict = "유망 기준 충족" if result["promising"] else "유망 기준 미충족"
    content = f"""{head}

**{verdict}** {base['trades']}건, 원래 규칙 누적 {pct(base['cum'])}, 10월 이후 {pct(base['q4']['cum'])}.

<!-- grid -->
{frozen_grid}
<!-- grid -->

| 항목 | 결과 |
|---|---|
| 본 구간 | {result['window']['start']}~{result['window']['end']} · {base['trades']}건 · 누적 {pct(base['cum'])} |
| 최대 낙폭 / 보유 중 1분 종가 평가 | {pct(base['mdd'])} / {pct(base['intraday_close_mdd'])} |
| 승률 / 거래당 평균 / 표본 표준편차 | {pct(base['win'])} / {pct(base['mean'])} / {pct(base['std'])} |
| 7~9월 / 10월~자료 끝 | {pct(base['q3']['cum'])}({base['q3']['trades']}건) / {pct(base['q4']['cum'])}({base['q4']['trades']}건) |
| 1~6월 보조 | {pct(base['h1']['cum'])}({base['h1']['trades']}건) |
| 최악 거래 / 상위 이익 3건 제거 누적 | {worst['day']} {worst['symbol']} {pct(worst['ret'])} / {pct(base['cum_without_top3'])} |
| 편도 0.1% / 0.25% 누적 | {pct(base['cost_sensitivity']['0.0010'])} / {pct(base['cost_sensitivity']['0.0025'])} |
| 원래 수익 최대 지점 | {picked_label(result['max_point'])} |
| 변동성 조정 1위(15건 이상) | {picked_label(result['vol_adjusted_best'])}{vol_score} |

{notes}

재현 명령 **py -B {rel(path.parent / 'code/retest.py')}**. [결과 JSON](results/result.json)
"""
    path.write_text(content, encoding="utf-8")


def run(candidate_id=None):
    cases = [candidate_id] if candidate_id else list(CANDIDATES)
    locked_inputs = {}
    for key in cases:
        two_sided = CANDIDATES[key].setting.two_sided
        path = CANDS / key / "inputs_manifest.json"
        files = inputs(two_sided)
        locked = manifest.verify(path) if path.exists() else manifest.write(
            path, files, provider="Alpaca SIP 1Min split-adjusted, 원 연구 호가 및 대조 원장 포함")
        if set(rel(file) for file in files) != {item["path"] for item in locked["files"]}:
            raise ValueError("입력 목록 경로 불일치")
        locked_inputs[key] = locked

    family = {}
    results = []
    for key in cases:
        candidate = CANDIDATES[key]
        two_sided = candidate.setting.two_sided
        if two_sided not in family:
            replay = Replay(two_sided)
            family[two_sided] = replay, {setting: replay.trades(setting) for setting in grid(two_sided)}
        replay, runs = family[two_sided]
        raw, audit = runs[candidate.setting]
        start = MAIN_START if len(raw.loc[MAIN_START:]) >= MIN_TRADES else YEAR_START
        samples = {setting: trades for setting, (trades, _) in runs.items()}
        measured = {setting: metrics(trades.loc[start:]) for setting, trades in samples.items()}
        baseline = metrics(raw.loc[start:], detailed=True)
        baseline.update(q3=metrics(subset(raw, MAIN_START, "2026-09-30")),
                        q4=metrics(raw.loc[RECENT_START:]), h1=metrics(raw.loc[:"2026-06-30"]))
        fwd = forward_result(samples)
        original = original_reproduction(candidate, raw)
        forward_cum = fwd["max_point"]["worst_cum"]
        promising = bool(baseline["trades"] >= MIN_TRADES and
                         min(baseline["cum"], baseline["q3"]["cum"], baseline["q4"]["cum"],
                             forward_cum if forward_cum is not None else 0) > 0)
        source = ORIG / ("report.md" if two_sided else "report8.md")
        result = {
            "id": key, "source_folder": rel(ORIG),
            "rule": {**asdict(candidate.setting), "entry": candidate.setting.entry},
            "window": {"start": start, "end": END},
            "baseline_rule_metrics": baseline,
            "max_point": selection(rank(measured, "raw")),
            "vol_adjusted_best": selection(rank(measured, "vol")),
            "forward": fwd,
            "monthly": {str(month): metrics(subset(raw, str(month.start_time.date()), str(month.end_time.date())))
                        for month in MONTHS},
            "configs_tested": len(measured), "overfit_line": None,
            "data_inputs": {"manifest": rel(CANDS / key / "inputs_manifest.json"),
                            "sha12": manifest.sha12(locked_inputs[key]),
                            "exchange_calendar": f"XNYS exchange_calendars {calendars.__version__}",
                            "original_report": rel(source),
                            "overlap": replay.overlap, **audit,
                            "session_close_heuristic_differences": replay.half_day_differences},
            "implementable_kst": (f"기본 진입·청산은 서머타임 22:01~22:{candidate.setting.exit[-2:]} KST, "
                                  f"표준시 23:01~23:{candidate.setting.exit[-2:]} KST로 허용 시간 안에 있다."),
            "tradingview_ready": True, "promising": promising,
            "original_reproduction": original,
            "grid_results": [{"setting": asdict(setting), **row} for setting, row in measured.items()],
            "zero_drawdown_configs": [{"setting": asdict(setting), **row}
                                      for setting, row in measured.items()
                                      if row["trades"] and row["mdd"] == 0],
            "notes": [
                ("원 연구 반호가를 다시 적용해 일별 원장과 대조했다. "
                 "본표는 비용을 0%로 두고 12/10까지 연장했다." if two_sided else
                 "원호가 ask→bid를 다시 계산해 원장과 대조했다. 본표는 비용 0% 분봉 종가를 쓰고 "
                 "12/10까지 연장했다. 실측 호가는 11/3까지만 확인했다."),
                ("F3 원 코드의 당일 앞 종가 채움과 SOXL 거래량 기반 반일장 판정을 적용했다. "
                 "TradingView 연장 1분봉에 옮길 수 있다." if two_sided else
                 "판단·체결에 실제 거래 1분봉을 요구했다. TradingView 연장 1분봉에 옮길 수 있다."),
                "거래당 표준편차는 표본 기준이다. 큰 수익 거래가 3건 미만이면 양수 거래만 제거한다.",
                "보유 중 낙폭은 1분 종가 평가이며 당일 청산이라 일말 평가는 거래 단위 낙폭과 같다.",
                "동률은 절대값 1e-12 이내로 판단한다. 100개 이하 격자이며 PBO 계산 대상이 아니다.",
                "같은 2026년 자료의 역사 재탐색이다.",
            ],
        }
        folder = CANDS / key
        write_json(folder / "results/result.json", result)
        update_card(folder / "card.md", result, candidate.original_basis)
        results.append({"id": key, "trades": baseline["trades"], "cum": baseline["cum"], "mdd": baseline["mdd"],
                        "q3": baseline["q3"]["cum"], "q4": baseline["q4"]["cum"], "forward_q4": forward_cum,
                        "forward_vol_q4": fwd["vol_adjusted_best"]["worst_cum"], "promising": promising,
                        "result": rel(folder / "results/result.json")})
    if candidate_id is None:
        write_json(CANDS / "p2_gap_summary.json", {
            "family": "p2_gap", "end": END, "candidates": results,
            "same_rule_ids": ["soxs-premarket-gap-fade", "soxl-pre-gap5-soxs-0959"],
            "base_fill": "분봉 종가, 비용 0%",
            "forward_promising_basis": "7~9월 누적 1위의 10월 이후 누적. 동률이면 최악 누적.",
        })
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=CANDIDATES)
    run(parser.parse_args().candidate)
