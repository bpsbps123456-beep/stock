
"""Render the preregistered shock and EMA candidate cards."""
import argparse
import json

from account import pack_summary
from download import CANDS
from gbrc import manifest

GRIDS = {
    "opening-shock-0940-tp2": "09:35·09:40·09:45 ET × 전일 대비 −6·−7·−8% × 익절 +1.5·+2·+2.5%, 27개. 정규장 5분봉, 비용 0%, 동시 신호는 티커 순서. 별도 확인은 기준 한 개의 1분봉과 다음 봉 시가 진입.",
    "opening-shock-six-supports": "붕괴 5·6·7개 × 신호 마감 상한 10:30·11:00 ET(미포함) × 익절 +2·+3·+4%, 18개. 정규장 5분봉, 비용 0%, −7%·좌우 15분·당일 저가 −1% 손절 고정. 별도 확인은 기준 한 개의 3분봉과 다음 봉 시가 진입.",
    "ema60-equity-3pct-deviation": "EMA60 이격 2.5·3·3.5% × RSI14 문턱 65·70·75, 9개. 3분봉, 비용 0%, 정규장 전일 +7% 제외와 첫 한국 08시 이후 청산 고정. 한국 08~24시 실행판은 기준 규칙에서 별도 확인.",
    "ema60-rth-second-support": "EMA60 이격 1.5·2·2.5% × 지지 구역 순서 1·2·3 × 주문 수명 Lr·L1, 18개. 3분봉, 비용 0%, RSI14>70·첫 한국 08시 이후 청산, 정규장 전일 +7% 제외. 한국 08~24시 실행판은 기준 규칙에서 별도 확인.",
}


def percent(x):
    return "—" if x is None else f"{x:+.2%}"


def detail(c):
    out = []
    for k, v in c.items():
        if k in ("tp", "crash_threshold", "gap", "stop_below_low"):
            out.append(f"{dict(tp='익절', crash_threshold='급락', gap='이격', stop_below_low='저가 밑 손절')[k]} {v:.1%}")
        else:
            label = dict(entry_time_et="ET", entry_end_et_exclusive="종료 상한 ET", lines="붕괴",
                         rsi="RSI>", support_rank="구역", order_life="수명")[k]
            out.append(f"{label} {v}")
    return " · ".join(out)


def metric_row(label, m):
    return f"| {label} | {m['trades']} | {percent(m['cum'])} | {percent(m['mdd'])} |"


def ranked_rows(label, rank):
    if rank is None:
        return [f"| {label} | — | — | — |"]
    out = [metric_row(f"{label} · {detail(s['config'])}", s["metrics"]) for s in rank["settings"]]
    if rank["count"] > 1:
        out.append(f"| {label} 동률 {rank['count']}개 평균 / 최악 | — | {percent(rank['cum_mean'])} / {percent(rank['cum_worst'])} | {percent(rank['mdd_worst'])} |")
    return out


def card(r):
    id_ = r["id"]
    b = r["baseline_rule_metrics"]
    n, c, dd = b["trades"], b["cum"], b["mdd"]
    fwd = r["forward"]
    forward_test = fwd["test_raw_winners"]
    fwd_val = forward_test["cum_mean"] if forward_test else None
    q4 = r["period_metrics"]["oct_dec"]["cum"]
    status = "충족" if r["promising"] else "미충족"
    out = [f"**재검토 기준 {status}.** 기준 규칙 {n}건, 한 자리 복리 {percent(c)}, 10~12월 {percent(q4)}, 앞→뒤 {percent(fwd_val)}.",
           "", f"입력 해시 `{r['data_inputs']['sha12']}`. 2026-07-01~{r['window']['data_end']} ET. 사전 등록 격자 {GRIDS[id_]}",
           "", r["rule"], "",
           "| 평가 | 거래 | 누적 | 최대 낙폭 |", "|---|---:|---:|---:|",
           metric_row("기준", b), metric_row("7~9월", r["period_metrics"]["jul_sep"]),
           metric_row("10~12월", r["period_metrics"]["oct_dec"])]
    out.extend(metric_row(k, m) for k, m in r["monthly"].items())
    out.extend(ranked_rows("원래 수익 최대", r["max_point"]))
    out.extend(ranked_rows("변동성 조정 1위", r["vol_adjusted_best"]))
    out.extend(ranked_rows("앞 기간 원래 수익 1위 → 10~12월", forward_test))
    out.extend(ranked_rows("앞 기간 변동성 조정 1위 → 10~12월", fwd["test_vol_winners"]))
    kr = r["implementable_kst"]["restricted_metrics"]
    if kr is not None:
        label = "한국 08~24시·다음 봉 시가 진입" if id_.startswith("opening") else "한국 08~24시 실행판"
        out.append(metric_row(label, kr))
    for k, m in r["confirmation"].items():
        if k in ("fixed_1m", "support_3m", "support_delayed"):
            label = dict(fixed_1m="기준 1분 교차", support_3m="기준 3분 교차",
                         support_delayed="09:45~11:00 ET·다음 봉 시가 진입")[k]
            out.append(metric_row(label, m))
    out.append("")
    worst = b["worst_trade"]
    worst_text = f"{worst['symbol']} {worst['entry'][:10]} {percent(worst['return_'])}" if worst else "—"
    costs = b["cost_sensitivity"]
    out.append(f"- 기준 승률 {percent(b['win'])}, 거래당 평균 {percent(b['mean'])}, 표준편차 {percent(b['std'])}, 최악 {worst_text}. 최고 수익 3건 제외 {percent(b['cum_without_top_3'])}. 정규장 종가 평가 포함 낙폭 {percent(b['mdd_marked_rth_close_and_exits'])}. 편도 비용 0.1% / 0.25%에서 {percent(costs['0.001'])} / {percent(costs['0.0025'])}.")
    rank = r["vol_adjusted_best"]
    score = f"{rank['score']:.2f}" if rank else "산정 불가"
    zero = r["zero_drawdown_settings"]
    roll = ", ".join(f"{f['test'][0][:7]} {percent(f['test_raw_winners']['cum_mean']) if f['test_raw_winners'] else '—'}"
                     for f in fwd["rolling_two_month"])
    out.append(f"- 누적 ÷ |최대 낙폭| 1위 {score}. 한 번도 안 진 설정 {len(zero)}개. 직전 2개월 원래 수익 1위 이동 전방 {roll}. 분기·월은 본구간 청산일 기준이며 전방은 빈 계좌에서 다시 시작한다. 격자 {r['configs_tested']}개는 같은 자료 안의 탐색이다.")
    orig = r["confirmation"].get("original_yahoo")
    half = r["half_year_reference"]
    if orig:
        raw = " / ".join(f"{k} {v['original_rows']}건 {percent(v['original_mean'])}" for k, v in orig.items())
        strict = ("후보의 11:00 미포함 뒤5 원행은 "
                  f"{orig['뒤5']['original_strict_before_1100_rows']}건 "
                  f"{percent(orig['뒤5']['original_strict_before_1100_mean'])}." if "six-supports" in id_ else "")
        out.append(f"- 원 Yahoo 종목별 행 {raw}. 창·공급원·한 자리 회계가 달라진다. {strict} 1~6월 참고는 기존 SIP와 겹치는 {half['symbols']}종목으로 {percent(half['metrics']['cum'])}.")
        audit = r["auxiliary"]
        out.append(f"- 일봉 예비 선별 {audit['screened_events']:,}건 중 당일·전일 분봉 짝 누락 {audit['missing_minute_pair']:,}건. 분봉 전일 종가와 SIP 일봉 종가 차이 1% 초과 {audit['official_vs_minute_prevclose_above_1pct']:,}건. 10월 종목·주식 수 스냅샷을 소급 적용해 생존편향과 시총 추정 오차가 남는다.")
    elif id_.endswith("3pct-deviation"):
        rebuilt = r["confirmation"]["saved_yahoo"]["trend_late"]
        matching = r["confirmation"]["matching_sip_window"]
        out.append(f"- 원 뒤 창 종목별 평균 +2.06%. 저장 Yahoo 재현 {rebuilt['individual_trades']}건 {percent(rebuilt['individual_mean'])}. 같은 기간 SIP 한 자리 {matching['trades']}건 {percent(matching['cum'])}. 1~6월 참고는 기존 SIP {half['symbols']}종목으로 {percent(half['metrics']['cum'])}.")
    else:
        rebuilt = r["confirmation"]["saved_yahoo"]["hybrid_late"]
        matching = r["confirmation"]["matching_sip_window"]
        out.append(f"- 원 뒤 창 묶음 K2는 95건·단순합 +75.2%. 복원 137종목과 남아 있는 Yahoo 패널에서 무작위 50회 평균 {rebuilt['k2_mean_trades']:.1f}건·{percent(rebuilt['k2_simple_cum'])}. 같은 기간 SIP 한 자리 {matching['trades']}건 {percent(matching['cum'])}. 1~6월 참고는 기존 SIP {half['symbols']}종목으로 {percent(half['metrics']['cum'])}.")
    detail_kst = r["implementable_kst"]["detail"]
    out.append(f"- {detail_kst} TradingView 신호는 종목별 구현이 가능하다. 여러 종목에 걸친 한 자리 선택은 계좌 수준에서 처리해야 한다.")
    (CANDS / id_ / "card.md").write_text("\n".join(out) + "\n", encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=["opening", "ema", "all", "cards"], default="all", nargs="?")
    args = p.parse_args(argv)
    family = args.family
    expected = list(GRIDS)
    for id_ in expected:
        path = CANDS / id_ / "inputs_manifest.json"
        if path.exists() and family != "cards":
            manifest.verify(path)
    if family in ("opening", "all"):
        import opening
        opening.run()
    if family in ("ema", "all"):
        import ema
        ema.run()
    results = []
    for id_ in expected:
        path = CANDS / id_ / "results" / "result.json"
        if path.is_file():
            r = json.loads(path.read_text(encoding="utf-8"))
            card(r)
            results.append(r)
    if len(results) == len(expected):
        pack_summary(results)


if __name__ == "__main__":
    main()
