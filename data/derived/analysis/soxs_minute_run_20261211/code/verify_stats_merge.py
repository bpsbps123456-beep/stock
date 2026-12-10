"""통계 반박 검증 결과 합치기 → ../verify/stats_summary.json (verify_stats_1·2·3 출력 + 요약 판정)."""
import json

import engine as E

VER = E.ROOT / "verify"
p1 = json.load(open(VER / "stats_part1.json", encoding="utf-8"))
p2 = json.load(open(VER / "stats_part2.json", encoding="utf-8"))
p3 = json.load(open(VER / "stats_part3.json", encoding="utf-8"))
b = p1["bootstrap"]
ph = b["POSTHOC1"]
nl = p1["null"]
d0, d1 = p2["posthoc_delay0"], p2["posthoc_delay1"]
fmt = lambda x: round(x * 100, 3)
summary = {
    "verdict": "problems_found",
    "scripts": ["code/verify_stats_lib.py", "code/verify_stats_1.py", "code/verify_stats_2.py", "code/verify_stats_3.py", "code/verify_stats_merge.py"],
    "cost_basis": "비용 0%(본값). 손익분기 편도 비용 = 거래당 평균/2",
    "key_findings": [
        f"재현: 단일 청산 시뮬레이터가 POSTHOC1 2026 거래 2808건 진입을 그대로 냄(수익 차 최대 {p1['reproduce_POSTHOC1']['max_abs_ret_diff']:.1e}), 2025 1608건도 엔진 sim과 같음",
        f"(1) 날짜 묶음 부트스트랩 거래당 평균 95%: B2 Q4 {fmt(b['B2']['mean'])}% [{fmt(b['B2']['mean_ci95'][0])}, {fmt(b['B2']['mean_ci95'][1])}] (n {b['B2']['n']}, {b['B2']['days']}일, 0 포함); "
        f"B17 Q4 {fmt(b['B17']['mean'])}% [{fmt(b['B17']['mean_ci95'][0])}, {fmt(b['B17']['mean_ci95'][1])}] (n {b['B17']['n']}, 15건 중 14건 목표 5% 체결, 상한이 목표 상한, 봉 경계 최악 G9 실패); "
        f"A13 H2 {fmt(b['A13']['mean'])}% [{fmt(b['A13']['mean_ci95'][0])}, {fmt(b['A13']['mean_ci95'][1])}] (n {b['A13']['n']}, 0 포함)",
        f"POSTHOC1 거래당 평균 95%: H1 {fmt(ph['H1']['mean'])}% [{fmt(ph['H1']['mean_ci95'][0])}, {fmt(ph['H1']['mean_ci95'][1])}], H2 {fmt(ph['H2']['mean'])}% [{fmt(ph['H2']['mean_ci95'][0])}, {fmt(ph['H2']['mean_ci95'][1])}], "
        f"Q4 {fmt(ph['Q4']['mean'])}% [{fmt(ph['Q4']['mean_ci95'][0])}, {fmt(ph['Q4']['mean_ci95'][1])}], 2025 {fmt(ph['Y25']['mean'])}% [{fmt(ph['Y25']['mean_ci95'][0])}, {fmt(ph['Y25']['mean_ci95'][1])}]. "
        f"단 같은 청산 아무 분 진입 평균이 Q4 0.127%로 POSTHOC1(0.121%)보다 높다 — 0과 비교한 구간은 신호 효과가 아니다",
        "(2) rand_null 공정성: (달×한국 시) 칸·같은 청산·순차 모두 맞고, 원사건 수만큼 복원 추출이라 순차 뒤 거래 수도 비슷(POSTHOC1 2026 2808 vs 무작위 중앙 2862). "
        "약점: 변동성을 맞추지 않음(평온한 분이 대부분), 누적(복리) 백분위라 C0·C1처럼 무작위 누적이 크게 음수인 청산에서는 손실 규칙도 90백분위를 넘음(본안 90+ 43줄 중 16줄이 2026 누적 ≤ 0), 빈 칸 몫은 조용히 버림(이번 검사에서는 0건)",
        f"엄격한 대조 백분위(누적/평균): 아무 분 {nl['Y']['any_minute(원본 rand_null 재현)']['pct_cum']}/{nl['Y']['any_minute(원본 rand_null 재현)']['pct_mean']}(2026), "
        f"양방향 0.5% 5봉 움직임 뒤 2026 {nl['Y']['after_any_0.5%_5bar_move(양방향)']['pct_cum']}/{nl['Y']['after_any_0.5%_5bar_move(양방향)']['pct_mean']}, H1 {nl['H1']['after_any_0.5%_5bar_move(양방향)']['pct_cum']}, H2 {nl['H2']['after_any_0.5%_5bar_move(양방향)']['pct_cum']}, "
        f"Q4 {nl['Q4']['after_any_0.5%_5bar_move(양방향)']['pct_cum']}/{nl['Q4']['after_any_0.5%_5bar_move(양방향)']['pct_mean']}, 2025 {nl['Y25']['after_any_0.5%_5bar_move(양방향)']['pct_cum']}/{nl['Y25']['after_any_0.5%_5bar_move(양방향)']['pct_mean']}. "
        f"상승 사건 뒤 같은 매수는 2026 거래당 {fmt(nl['Y']['rise_events_direct']['mean'])}%(t {nl['Y']['rise_events_direct']['t']:.2f}) → 변동성 시점만이 아니라 '하락 뒤'가 2026 Q3까지는 의미가 있었다. "
        f"그러나 가장 최근 Q4에서는 아무 분 진입 대비 {nl['Q4']['any_minute(원본 rand_null 재현)']['pct_cum']}백분위(구분 불가)",
        f"반응 지연 +1분: 2026 거래당 {fmt(d0['Y']['mean'])}% → {fmt(d1['Y']['mean'])}%, 아무 분 대비 초과 {fmt(d0['Y']['excess'])}% → {fmt(d1['Y']['excess'])}%, 누적 {d0['Y']['cum']:.2f} → {d1['Y']['cum']:.2f}; "
        f"Q4 초과 {fmt(d0['Q4']['excess'])}% → {fmt(d1['Q4']['excess'])}%, 2025 평균 {fmt(d1['Y25']['mean'])}%. 첫 1분에 몫이 크게 몰림 = 호가 반등(bid-ask bounce) 의심",
        f"세션: 2026 프리장 거래당 {fmt(p1['POSTHOC1_by_session']['Y']['pre']['mean'])}%(n {p1['POSTHOC1_by_session']['Y']['pre']['n']}), 야간 {fmt(p1['POSTHOC1_by_session']['Y']['overnight']['mean'])}%(n {p1['POSTHOC1_by_session']['Y']['overnight']['n']}), "
        f"정규장 {fmt(p1['POSTHOC1_by_session']['Y']['regular']['mean'])}%(n {p1['POSTHOC1_by_session']['Y']['regular']['n']}), 애프터 {fmt(p1['POSTHOC1_by_session']['Y']['after']['mean'])}%. 호가가 넓은 시간대에 몫이 몰림. "
        f"손익분기 편도 비용 ≈ {fmt(d0['Y']['mean'] / 2)}%(지연 0) / {fmt(d1['Y']['mean'] / 2)}%(지연 1) — 실제 야간·프리장 호가 폭은 이 자료(체결 봉만)로 확인 못 함",
        f"(3) 이웃 {p2['variants_signal_and_exit']}변형(+아무 분 비교 {p2['any_minute_comparators']}): 2026 지연 0에서 평균 > 0 {p2['delay0']['Y']['share_mean_pos']:.0%}, 아무 분 대비 초과 > 0 {p2['delay0']['Y']['share_excess_pos']:.0%} — 1분봉·짧은 창(N 3~5)에서 매끈한 고원, 분봉·N이 커질수록 약해짐(봉우리 한 점 아님). "
        f"그러나 Q4 초과 > 0 {p2['delay0']['Q4']['share_excess_pos']:.0%}(지연 1: {p2['delay1']['Q4']['share_excess_pos']:.0%}), 2025 t ≥ 2 {p2['delay0']['Y25']['share_t_ge2']:.0%}. 한국 24시 기한은 2025 평균이 모두 음수",
        f"(4) 선택: POSTHOC1은 1억 9,526만 설정에서 2026 누적 1위로 사후 선택(top_cumY). t {p3['POSTHOC1']['t']:.2f}. 필터 없는 전수 지형 37,632설정 중 거래 1000+ {p3['land']['n_ge_1000']['configs']}개에서 1위(최댓값 자체), z {p3['land']['n_ge_1000']['z_of_posthoc']:.2f}. "
        f"표본(sample) 거래 30+ {p3['sample']['n_ge_30']['configs']}개 중 t ≥ 그 값 {p3['sample']['n_ge_30']['count_t_ge_posthoc']}개 → 전체 추정 약 {p3['sample']['n_ge_30']['est_full_count_t_ge_posthoc']:,.0f}개(거래 100+: 약 {p3['sample']['n_ge_100']['est_full_count_t_ge_posthoc']:,.0f}개). "
        "표본은 균등하지 않다(해시가 청산 112개 중 일부를 0% 뽑음, 표본률 약 1/263) — 비율은 참고치",
        f"(5) 본안 360줄: 무작위 90백분위 이상 {p3['user_table']['ge90']}줄(우연 기대 36, 독립 가정 이항 p {p3['user_table']['binom_p_ge90_if_independent']:.2f}), 10백분위 이하 {p3['user_table']['le10']}줄(독립 가정 p {p3['user_table']['binom_p_le10_if_independent']:.1e}, 줄끼리 강하게 겹쳐 실제 p는 더 큼). "
        f"방향은 '무작위보다 나쁨' 쪽. 양봉→SOXS 매수(추세 추종) 120줄 중 10 이하 {p3['user_table']['by_group']['g->S']['le10']}줄, 1분봉 120줄 중 {p3['user_table']['by_tf']['1m']['le10']}줄. 2026 누적 플러스는 {p3['user_table']['Y_cum_pos']}/360",
    ],
    "posthoc1_bottom_line": "2026 전체·H1·H2에서는 무작위·양방향 변동성 대조를 넘지만(하락 뒤 SOXS 되돌림), 가장 최근 Q4에는 아무 분 진입과 구분되지 않고(46~48백분위), 2025 평균 0.028%(0 포함), 지연 1분에 초과 몫이 절반 이하로 줄며, 호가가 넓은 프리장·야간에 몰린다. 사후 선택이라 관문 판정 대상도 아니다. 관찰 후보로 올릴 근거 부족.",
    "bootstrap": b,
    "null": nl,
    "posthoc1_by_session": p1["POSTHOC1_by_session"],
    "reproduce": {"POSTHOC1_2026": p1["reproduce_POSTHOC1"], "POSTHOC1_2025": p1["reproduce_POSTHOC1_2025"]},
    "neighborhood": p2,
    "selection": {k: p3[k] for k in ("POSTHOC1", "sample", "land", "land_same_exit_S_top15_by_t", "land_same_exit_S_share_Ymean_pos",
                                     "land_same_exit_S_configs", "any_minute_same_exit_S")},
    "user_table": p3["user_table"],
    "not_checked": ["야간(BOATS)·프리장 실제 호가 폭(자료에 호가 없음)", "B2·B17·A13의 2025 적용(이번 과제 범위 밖, 거래 목록만 2026)",
                    "원본 finalists.rand_null 자체 재실행(메모리 문제로 같은 방식 재구현으로 대신, 칸·청산·순차 동일)"],
}
json.dump(summary, open(VER / "stats_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
for k in summary["key_findings"]:
    print("-", k)
