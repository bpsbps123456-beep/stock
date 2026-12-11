"""통계·전방 검증·카드 출력. 비율은 1%를 0.01로 기록한다."""
import argparse
import json

import numpy as np
import pandas as pd

from rules import CANDIDATES, MINUTE, grid
from simulation import CANDS, DELTA, END, ET, KST, ORIG_END, PENDING, REPO, SOXS, SOXX, Research, choose, stamp
from gbrc import manifest

JAN = stamp("2026-01-02")
JUL = stamp("2026-07-01")
OCT = stamp("2026-10-01")
TRAIN_END = stamp("2026-09-30")
MONTH = [f"2026-{m:02d}" for m in range(7, 13)]


def et(ts):
    return pd.Timestamp(int(ts), tz="UTC").tz_convert(ET).isoformat()


def mdd(equity):
    return float(np.min(equity / np.maximum.accumulate(equity) - 1.))


def compounded(r):
    return float(np.prod(1. + r) - 1.)


def completed(trades):
    return trades.loc[trades.exit != PENDING]


def metrics(trades):
    tr = completed(trades)
    r = tr.ret.to_numpy()
    eq = np.r_[1., np.cumprod(1. + r)]
    worst = None
    if len(r):
        row = tr.iloc[int(r.argmin())]
        worst = dict(entry=et(row.entry), exit=et(row.exit), ret=float(row.ret))
    return dict(n=len(r), cum=float(eq[-1] - 1.), mdd=mdd(eq), win=float((r > 0).mean()) if len(r) else None,
                mean=float(r.mean()) if len(r) else None, sd=float(r.std(ddof=1)) if len(r) > 1 else None,
                worst_trade=worst, cum_without_top3=compounded(np.sort(r)[:max(len(r)-3, 0)]),
                pending=len(trades) - len(tr), costs={str(c): compounded(r - 2*c) for c in (.001, .0025)})


def daily_mdd(trades, closes, prices):
    tr = completed(trades)
    eq = np.r_[1., np.cumprod(1. + tr.ret)]
    liquid = eq[np.searchsorted(tr.exit.to_numpy(), closes, side="right")]
    for row in trades.itertuples():
        mask = (row.entry <= closes) & (closes < row.exit)
        liquid[mask] *= prices[mask] / row.entry_px
    return mdd(np.r_[1., liquid])


def rank(pairs, criterion):
    eligible = []
    for params, stats in pairs:
        if criterion == "cum":
            eligible.append((params, stats, stats["cum"]))
        elif stats["n"] >= 15 and stats["mdd"] < 0:
            eligible.append((params, stats, stats["cum"] / abs(stats["mdd"])))
    if not eligible:
        return None
    best = max(score for _, _, score in eligible)
    ties = [dict(config=p, metrics=s) for p, s, score in eligible if np.isclose(score, best, atol=1e-12, rtol=0)]
    return dict(score=best, ties=ties, tie_count=len(ties), cum_average=float(np.mean([t["metrics"]["cum"] for t in ties])),
                cum_worst=min(t["metrics"]["cum"] for t in ties), mdd_average=float(np.mean([t["metrics"]["mdd"] for t in ties])),
                mdd_worst=min(t["metrics"]["mdd"] for t in ties))


def forward(raw, start, flat, end, criterion):
    trained = rank([(p, metrics(choose(t, start, flat, flat_at=flat - 1))) for p, t in raw], criterion)
    if trained is None:
        return None
    tests = []
    for params, trades in raw:
        if any(t["config"] == params for t in trained["ties"]):
            tests.append(dict(config=params, metrics=metrics(choose(trades, end, END))))
    returns = [x["metrics"]["cum"] for x in tests]
    return dict(train=trained, test=tests, cum_average=float(np.mean(returns)), cum_worst=min(returns))


def rolling(raw):
    # 같은 달에 묶인 동률을 모두 따라가고, 전월 포지션으로 가려진 신호는 건너뛴다.
    paths = [([], -1)]
    for m in range(9, 13):
        prev = stamp(f"2026-{m-2:02d}-01")
        start = stamp(f"2026-{m:02d}-01")
        end = stamp(f"2026-{m+1:02d}-01") if m < 12 else END
        ranked = rank([(p, metrics(choose(t, prev, start, flat_at=start))) for p, t in raw], "cum")
        winners = [item["config"] for item in ranked["ties"]]
        next_paths = []
        for history, earliest in paths:
            for params, trades in raw:
                if params not in winners:
                    continue
                tr = choose(trades, start, end, earliest=earliest)
                ready = int(tr.ready.iloc[-1]) if len(tr) else earliest
                item = dict(month=f"2026-{m:02d}", config=params, metrics=metrics(tr))
                next_paths.append((history + [item], ready))
        paths = next_paths
    results = [history for history, _ in paths]
    returns = [compounded(np.array([item["metrics"]["cum"] for item in history])) for history in results]
    q4 = [compounded(np.array([item["metrics"]["cum"] for item in history[1:]])) for history in results]
    return dict(paths=results, cum_average=float(np.mean(returns)), cum_worst=min(returns),
                q4_average=float(np.mean(q4)), q4_worst=min(q4))


def sliced(tr, start, end):
    return tr.loc[(tr.entry >= start) & (tr.entry < end)]


def verify_inputs(folder, spec):
    inputs = [SOXS, DELTA]
    if spec["label"] in ("B2", "A100#8"):
        inputs.append(SOXX)
    path = folder / "inputs_manifest.json"
    if path.exists():
        data = manifest.verify(path)
        if {str(REPO / f["path"]) for f in data["files"]} != {str(f) for f in inputs}:
            raise ValueError(f"{folder.name}: 입력 목록 경로 불일치")
    else:
        data = manifest.write(path, inputs, "Alpaca SIP+BOATS, SOXS 1Min · SOXX 필터 적용 후보만 SOXX 1Min")
    return dict(manifest=path.relative_to(REPO).as_posix(), hash=manifest.sha12(data), files=data["files"])


def reproduce(study, spec):
    raw = study.run(spec, spec["base"], legacy=True)
    tr = choose(raw, JAN, ORIG_END)
    ranges = {"H1": (JAN, JUL), "H2": (JUL, ORIG_END), "Q3": (JUL, OCT), "Q4": (OCT, ORIG_END)}
    observed = {}
    precision = .00051 if spec["source"] == MINUTE else .000001
    for label, (n, r) in spec["published"].items():
        span = ranges[label]
        m = metrics(sliced(tr, *span))
        # 일부 원표가 순차를 기간 첫 신호부터 다시 시작한다.
        scope = "연초 연속"
        if m["n"] != n or abs(m["cum"] - r) > precision:
            fresh = metrics(choose(raw, *span))
            if fresh["n"] == n and abs(fresh["cum"] - r) <= precision:
                scope, m = "기간별 초기화", fresh
        observed[label] = dict(n=m["n"], cum=m["cum"], published_n=n, published_cum=r, method=scope,
                               matches=m["n"] == n and abs(m["cum"] - r) <= precision)
    return observed


def evaluate(study, name, spec, inputs):
    raw = [(p, study.run(spec, p)) for p in grid(spec)]
    full = [(p, metrics(choose(t, JUL, END))) for p, t in raw]
    baseline_raw = next(t for p, t in raw if p == spec["base"])
    tr = choose(baseline_raw, JUL, END)
    baseline = metrics(tr)
    baseline["q3"] = metrics(sliced(tr, JUL, OCT))
    baseline["q4"] = metrics(sliced(tr, OCT, END))
    baseline["h1"] = metrics(choose(baseline_raw, JAN, JUL, flat_at=JUL))
    baseline["daily_mdd"] = daily_mdd(tr, study.closes[study.closes >= JUL], study.marks[study.closes >= JUL])
    settled = completed(tr)
    kst_entry = pd.to_datetime(tr.entry, utc=True).dt.tz_convert(KST).dt.hour >= 8
    kst_exit_time = pd.to_datetime(settled.exit, utc=True).dt.tz_convert(KST)
    kst_exit = (kst_exit_time.dt.hour >= 8) | (kst_exit_time.dt.hour.eq(0) & kst_exit_time.dt.minute.eq(0))
    orders = dict(entries_in_kst_hours=int(kst_entry.sum()), total_entries=len(tr),
                  exits_outside_kst_hours=int((~kst_exit).sum()), scheduled_exits_outside_kst_hours=int((~kst_exit & settled.kind.eq(0)).sum()),
                  kst_only=metrics(choose(baseline_raw.loc[pd.to_datetime(baseline_raw.entry, utc=True).dt.tz_convert(KST).dt.hour >= 8], JUL, END)),
                  note="한국 08~24시 수동 진입. 세션 간 목표·손절 유지와 정규장 종가 LOC 지원은 미확인.")
    if spec["label"] == "U1":
        orders["note"] = "진입·자정 기한 청산이 한국 주문창 안에 있다. 자정 전 마지막 1분봉 종가 체결과 세션 간 지정가 유지는 미확인."
    if spec["source"] != MINUTE:
        orders["note"] = "정규장 원본은 한국 자정 이후 진입도 허용한다. 야간 신규 매수 스탑·정규장 종가 LOC 지원은 미확인."
    reproduction = reproduce(study, spec)
    pre_delta = completed(tr).loc[tr.exit < ORIG_END]
    before_data_end = metrics(pre_delta)
    before_data_end["q4"] = metrics(sliced(pre_delta, OCT, ORIG_END))
    after_data_end = metrics(completed(tr).loc[tr.exit >= ORIG_END])
    months = {m: metrics(sliced(tr, stamp(m + "-01"), stamp(MONTH[idx+1] + "-01") if idx < 5 else END))
              for idx, m in enumerate(MONTH)}
    fwd = forward(raw, JUL, TRAIN_END, OCT, "cum")
    fwd_vol = forward(raw, JUL, TRAIN_END, OCT, "vol")
    promising = (baseline["n"] >= 15 and baseline["cum"] > 0 and baseline["q3"]["cum"] > 0
                 and baseline["q4"]["cum"] > 0 and fwd["cum_worst"] > 0)
    result = dict(id=name, source_folder=(CANDS.parents[1] / spec["source"]).relative_to(REPO).as_posix(),
                rule=spec["rule"], window="2026-07-01 ~ 2026-12-10 20:00 ET", baseline_rule_metrics=baseline,
                max_point=rank(full, "cum"), vol_adjusted_best=rank(full, "vol"),
                forward={"fixed": fwd, "vol_adjusted": fwd_vol, "rolling_2mo": rolling(raw)}, monthly=months,
                configs_tested=len(raw), overfit_line=None, data_inputs=inputs, implementable_kst=orders, tradingview_ready=True,
                notes=["본값 비용 0%. 편도 0.1%·0.25%는 원본 방식대로 왕복 비용을 거래 수익에서 차감.",
                       "전체는 7/1 첫 신호부터 한 자리로 이어서 계산하고 분기·달은 진입 ET 날짜에 귀속. 말일 미청산은 수익에서 제외.",
                       "고정 전방 순위는 9/30 00:00 ET 전에 닫힌 7~9월 거래의 비용 0% 누적. 봉 안 청산은 다음 분부터 확인. 10월에는 빈 자리로 시작.",
                       "0 낙폭 설정은 조정 순위와 분리. 거래가 없는 설정은 따로 집계. 이동 전방은 월말 보유를 다음 달에도 유지.",
                       "TradingView 알림 계산은 구현 가능. 원본 SIP·BOATS 봉·경매 체결과 TradingView 간 일치는 검증하지 않음.",
                       "이번 계열 격자 78개는 원 연구에서 이미 살핀 2026년 구간에 겹친다. 전방은 같은 과거 자료에서의 순서 분리이며 종이 기록은 없다."],
                reproduction=reproduction, pre_delta_completed=before_data_end, after_original_cutoff=after_data_end, baseline_config=spec["base"],
                promising=promising, zero_drawdown=[dict(config=p, metrics=m) for p, m in full if m["n"] > 0 and m["mdd"] == 0],
                zero_trade_configs=[p for p, m in full if m["n"] == 0], grid=spec["axes"])
    if spec["label"] in ("B2", "A100#8"):
        result["notes"].append("SOXX는 12/9 종가까지 확인했다. 12/10 16:00 ET부터 새 SOXX 맥락을 확인할 자료가 없어 신규 신호를 계산 범위에서 제외했다.")
    if spec["base"]["deadline"] == "C1":
        result["notes"].append("C0·C1은 원본 정의에 따라 진입 뒤 첫째·둘째 정규장 종가다.")
    return result


def pct(value):
    return "—" if value is None else f"{value:+.2%}"


def cfg(params):
    return ", ".join(f"{key}={val:g}" if isinstance(val, float) else f"{key}={val}" for key, val in params.items())


def card(path, result):
    text = path.read_text(encoding="utf-8")
    text = text.split("\n<!-- 결과 -->\n", 1)[0].rstrip()
    text = text.split("\n\n", 1)[1] if text.startswith("# ") else text
    b = result["baseline_rule_metrics"]
    f = result["forward"]["fixed"]
    k = result["implementable_kst"]
    m = result["max_point"]
    v = result["vol_adjusted_best"]
    verdict = "충족" if result["promising"] else "미충족"
    checks = [f"{s} {m['n']}건 {pct(m['cum'])}" + (" 일치" if m["matches"] else f" ↔ 원표 {m['published_n']}건 {pct(m['published_cum'])}")
              for s, m in result["reproduction"].items()]
    checks = " · ".join(checks)
    pre = result["pre_delta_completed"]
    post = result["after_original_cutoff"]
    diff = "재시험은 7/1부터 순차 시작하고 청산 완료 기준 및 12/10 SOXS 세션을 적용했다."
    if any(not m["matches"] for m in result["reproduction"].values()):
        diff = result.get("reproduction_note", diff)
    rows = [
        f"| 원규칙 7월 이후 | {b['n']}건 | {pct(b['cum'])} | {pct(b['mdd'])} |",
        f"| 7~9월 | {b['q3']['n']}건 | {pct(b['q3']['cum'])} | {pct(b['q3']['mdd'])} |",
        f"| 10~12월 | {b['q4']['n']}건 | {pct(b['q4']['cum'])} | {pct(b['q4']['mdd'])} |",
        f"| 상반기 보조 | {b['h1']['n']}건 | {pct(b['h1']['cum'])} | {pct(b['h1']['mdd'])} |",
        f"| 앞→뒤 누적 1위 | {f['test'][0]['metrics']['n']}건 | {pct(f['cum_average'])} | {pct(f['test'][0]['metrics']['mdd'])} |",
    ]
    for label, rank_result in (("격자 수익 최대", m), ("격자 변동성 조정 1위", v)):
        if rank_result:
            first = rank_result["ties"][0]
            ranks = f"{pct(rank_result['cum_average'])} 평균 / {pct(rank_result['cum_worst'])} 최악" if rank_result["tie_count"] > 1 else pct(first["metrics"]["cum"])
            rows.append(f"| {label} · {cfg(first['config'])} | {first['metrics']['n']}건 | {ranks} | {pct(rank_result['mdd_worst'])} |")
    for month, stat in result["monthly"].items():
        rows.append(f"| {month} | {stat['n']}건 | {pct(stat['cum'])} | {pct(stat['mdd'])} |")
    worst = b["worst_trade"]
    roll = result["forward"]["rolling_2mo"]
    undefeated = ", ".join(f"`{cfg(item['config'])}` {item['metrics']['n']}건"
                           for item in result["zero_drawdown"]) or "없음"
    qt = pre["q4"]
    kst_only = "" if k["entries_in_kst_hours"] == k["total_entries"] else f" 한국 시간 안 진입만 적용하면 {k['kst_only']['n']}건 {pct(k['kst_only']['cum'])}."
    rule = result["rule"]
    if result["baseline_config"]["deadline"] == "C1":
        rule += " C1은 진입 뒤 둘째 정규장 종가다."
    if CANDIDATES[result["id"]]["label"] in ("B2", "A100#8"):
        rule += " SOXX 자료가 12/9 종가까지 있어 12/10 16:00 ET부터 신규 신호를 계산하지 않았다."
    out = [
        f"입력 해시 `{result['data_inputs']['hash']}` · {result['window']}",
        rule,
        "| 구간·설정 | 완료 거래 | 복리 누적 | 최대 낙폭 |",
        "|---|---:|---:|---:|",
        *rows,
        "",
        f"- 원자료 종료일 재현은 {checks}. {diff} 12/9 자료 끝 전 청산은 {pre['n']}건 {pct(pre['cum'])}(4분기 {qt['n']}건 {pct(qt['cum'])}), 이후 청산은 {post['n']}건 {pct(post['cum'])}.",
        f"- 승률 {b['win']:.2%} · 거래당 평균 {pct(b['mean'])} · 표준편차 {b['sd']:.2%} · 최악 {pct(worst['ret'])}({worst['entry'][:10]} ET) · 최고 수익 3건 제외 {pct(b['cum_without_top3'])} · 정규장 종가 평가 낙폭 {pct(b['daily_mdd'])}.",
        f"- 편도 0.1%에서 {pct(b['costs']['0.001'])}, 0.25%에서 {pct(b['costs']['0.0025'])}. 자료 끝 미청산 {b['pending']}건.",
        f"- 9/30 00:00 ET 전에 청산된 거래의 누적 1위 `{cfg(f['test'][0]['config'])}`. 1위 {len(f['test'])}개, 10~12월 평균 {pct(f['cum_average'])}·최악 {pct(f['cum_worst'])}. 직전 두 달로 고른 이동 전방 9~12월 평균 {pct(roll['cum_average'])}·최악 {pct(roll['cum_worst'])}. 한 번도 안 진 설정 {undefeated}.",
        f"- 한국 주문창 안 진입 {k['entries_in_kst_hours']}/{k['total_entries']}건, 창 밖 기한 청산 {k['scheduled_exits_outside_kst_hours']}건.{kst_only} {k['note']} TradingView에서 신호 계산 가능.",
    ]
    label = CANDIDATES[result["id"]]["label"]
    head = f"# {label} · 기준 {verdict} · 한 자리 {pct(b['cum'])} · 10~12월 {pct(b['q4']['cum'])} · 앞→뒤 {pct(f['cum_average'])}"
    path.write_text(head + "\n\n" + text + "\n<!-- 결과 -->\n\n" + "\n\n".join(out[:2]) + "\n\n" + "\n".join(out[2:]) + "\n", encoding="utf-8")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(only=None):
    names = [only] if only else list(CANDIDATES)
    manifest.verify(SOXS.parents[1] / "inputs_manifest.json")
    manifest.verify(DELTA.parents[1] / "inputs_manifest.json")
    inputs_by_name = {name: verify_inputs(CANDS / name, CANDIDATES[name]) for name in names}
    study = Research()
    summary = []
    for name in names:
        folder = CANDS / name
        result = evaluate(study, name, CANDIDATES[name], inputs_by_name[name])
        (folder / "results").mkdir(exist_ok=True)
        write_json(folder / "results/result.json", result)
        card(folder / "card.md", result)
        b, f = result["baseline_rule_metrics"], result["forward"]["fixed"]
        summary.append(dict(id=name, n=b["n"], cum=b["cum"], mdd=b["mdd"], q3=b["q3"]["cum"],
                            q4=b["q4"]["cum"], forward_q4=f["cum_average"], forward_q4_worst=f["cum_worst"],
                            promising=result["promising"], configs_tested=result["configs_tested"]))
        print(json.dumps(summary[-1]), flush=True)
        print(json.dumps(result["reproduction"], ensure_ascii=False), flush=True)
    if not only:
        write_json(CANDS / "p2_soxs_min_summary.json", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("candidate", choices=CANDIDATES, nargs="?")
    main(cli.parse_args().candidate)

