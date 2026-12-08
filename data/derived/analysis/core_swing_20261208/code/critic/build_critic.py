"""Stream V2 critic: assemble results/verify/critic.json from the check outputs + stream summaries."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import common as C  # noqa: E402

R = C.RESULTS
V = os.path.join(R, "verify")
J = lambda p: json.load(open(os.path.join(R, p), encoding="utf-8"))  # noqa: E731
tp = J("verify/critic_topn_checks.json")
em = J("verify/critic_ema_checks.json")
a1 = J("core_topn/summary.json")
sw = J("core_topn/switch_summary.json")
cb = J("combo/summary.json")
pc = lambda x: round(100 * x, 1)  # noqa: E731

plc = tp["random_subset_placebo"]["results"]
slot = tp["rank_slot_alone_100pct"]
drop = tp["drop_best_weeks_and_control_diff"]
ur = em["user_rule_trade_stats"]
regX0 = ur["reg_L60_F10S25_B_d0.005_sNone_mhNone_X0"]
extX0 = ur["ext_L60_F10S25_B_d0.005_sNone_mhNone_X0"]
regX1 = ur["reg_L60_F10S25_B_d0.005_sNone_mhNone_X1"]
mt = em["grid_multiple_testing_U_T_SEL"]
sl = em["combo_sleeve_trades"]["N4R_S2reg"]
fix = tp["combo_rolling_baseline_fix"]
v = a1["variants"]

issues = [
 {"rank": 1, "severity": "high", "stream": "A1/A2/A5", "topic": "실제 주문 경로와 평가 대상 불일치",
  "claim": "주간 7종목 규칙 기준으로 상위 N·추세 필터·단타의 CONF·Q 성적을 판정",
  "evidence": {"switch_gate_off_sessions_Q": sw["gate_off_sessions_Q"], "switch_gate_off_sessions_Y26": sw["gate_off_sessions"],
               "switch_BASE_0bp_Y26_CONF_Q": [pc(sw["variants"]["BASE"]["0bp"][w]["ret"]) for w in ("Y26", "CONF", "Q")],
               "weekly_BASE_0bp_Y26_CONF_Q": [pc(v["BASE"]["0bp"][w]["ret"]) for w in ("Y26", "CONF", "Q")]},
  "corrected": "사용자 주문 초안은 §3.1 전환 경로다. 최근 분기 Q의 대부분(49세션)이 FINVIZ 상태여서 주간 규칙은 약 14~15세션만 쓰였다. 따라서 상위 N·추세 필터·단타의 CONF·Q 판정은 실제 계좌의 최근 분기에 거의 해당하지 않는다. 전환 경로 기준 Q는 +7.0%(0bp)이고 상위 N 변형과의 차이는 ±2%p 안이다. 최근 분기 근거는 '주간 모드 약 3주'뿐이라고 적어야 한다."},
 {"rank": 2, "severity": "high", "stream": "A5 combo", "topic": "이동 전방 검증의 기준 수치 버그",
  "claim": "이동 검증 4~12월 +45.7% 대 '기준 7종목은 같은 기간 +156.4%'",
  "evidence": {"reported_baseline_Apr_Dec_pct": pc(fix["reported_baseline_Apr_Dec"]["ret"]),
               "correct_baseline_Apr_Dec_10bp_pct": pc(fix["correct_baseline_Apr_Dec_10bp"]), "cause": fix["cause"],
               "combo_trail3m_CONF_Q_pct": [pc(cb["rolling"]["trail3m"]["CONF"]["ret"]), pc(cb["rolling"]["trail3m"]["Q"]["ret"])],
               "baseline_CONF_Q_10bp_pct": [pc(v["BASE"]["10bp"]["CONF"]["ret"]), pc(v["BASE"]["10bp"]["Q"]["ret"])]},
  "corrected": "같은 기간(4/1~12/7, 10bp) 기준은 +81.8%다. 3개월 이동 검증은 +45.7%로 기준보다 36%p 낮다. 다만 CONF −10.2%와 Q −11.3%는 기준 −15.0%·−16.7%보다 덜 빠졌다. 이 차이는 N3 핵심을 고른 달(9~12월)의 낮은 투자 비중과 3순위 자리의 운에서 나왔다(이슈 4). 또 A5 이동 검증은 교체 비용을 넣지 않았고 A1은 넣었다."},
 {"rank": 3, "severity": "med", "stream": "A3/A4 ema40", "topic": "'9~12월 손실'은 사실상 10/5~11/20 하락 구간 하나",
  "claim": "40분봉 EMA 가족은 1~8월에만 통했고 9~12월에는 거의 모든 설정이 손실(사전 합격선 ②③ CONF 평균>0 미달)",
  "evidence": {"reg_X0_CONF": regX0["CONF"], "reg_X0_OCTNOV": regX0["OCTNOV"], "reg_X0_CONF_ex_OCTNOV": regX0["CONF_ex_OCTNOV"],
               "reg_X0_SEL": regX0["SEL"], "ext_X0_CONF_ex_OCTNOV": extX0["CONF_ex_OCTNOV"], "ext_X0_CONF_sep_to_oct04": extX0["CONF_sep_to_oct04"]},
  "corrected": "사용자 규칙 정규장 X0의 CONF 손실(−2.2%, n101)은 OCTNOV 55건(평균 −5.8%, 주 단위 군집 t −3.7)에서 나왔다. OCTNOV를 빼면 CONF 46건은 평균 +2.0%다. 연장 봉 X0도 OCTNOV를 빼면 93건 평균 +3.2%다. CONF 전체 손실도 군집 t −1.29로 유의하지 않다. 사전 합격선 ②③(CONF 평균>0)은 롱 전용 규칙의 장세 방향을 잰 것에 가깝다. '우위 없음' 판정은 무작위 진입 대조(정규장 CONF 1.5백분위, SEL 95백분위 경계)와 다중검정(이슈 5)으로 유지된다. 표현은 '9~12월 손실'이 아니라 '하락 구간에서 크게 잃고, 그 밖 구간에서는 무작위 진입과 같은 수준'으로 고친다."},
 {"rank": 4, "severity": "med", "stream": "A1 core_topn", "topic": "A1 표에서 빠진 '대조를 이긴' 변형(S N2, N3 순위형)",
  "claim": "같은 비중 대조 대비 고르기 이득 없음",
  "evidence": {"S_b5_N2_0bp_CONF_Q_OCTNOV": [pc(v["S_b5_N2"]["0bp"][w]["ret"]) for w in ("CONF", "Q", "OCTNOV")],
               "S_b5_N2_control_CONF_Q_OCTNOV": [pc(v["S_b5_N2"]["0bp_control"][w]["ret"]) for w in ("CONF", "Q", "OCTNOV")],
               "S_b5_N2_weekly_t_vs_control_CONF": drop["S_b5_N2"]["CONF"]["weekly_diff_vs_control_t"],
               "S_b5_N2_CONF_drop_own_best3_pct": pc(drop["S_b5_N2"]["CONF"]["drop_own_best3"]),
               "S_b5_N2_CONF_top_contrib": tp["conf_symbol_contrib_open_to_open"]["S_b5_N2"]["top_abs"][:2],
               "neighbours_S_b5_N1_N3_S_bs_N2_CONF_vs_control": {n: [pc(v[n]["0bp"]["CONF"]["ret"]), pc(v[n]["0bp_control"]["CONF"]["ret"])] for n in ("S_b5_N1", "S_b5_N3", "S_bs_N2")},
               "N3R_random_subset_pct_CONF_Q": {n: [plc[g][n]["CONF"]["pct_below_actual"], plc[g][n]["Q"]["pct_below_actual"]] for g, n in (("slot_N3", "K_slot_R_N3"), ("orig_N3", "K_orig_R_N3"), ("full_N3", "K_full_R_N3"))},
               "rank_slot_alone_CONF_pct": {k: pc(x["CONF"]) for k, x in slot.items()},
               "rank_slot_alone_SEL_pct": {k: pc(x["SEL"]) for k, x in slot.items()}},
  "corrected": "결론은 그대로다. 다만 반례를 숨기지 말고 적는다. S N2(버퍼 5)는 CONF +2.1%, Q +1.5%로 대조 −7.8%·−8.7%를 10%p 앞섰다. 그러나 주간 차이 t는 0.98이고, 자기 최고 3주를 빼면 −8.4%다. OKTA 한 종목이 CONF 시작값의 +6.0%를 벌었고, 이웃 설정 중 N1·N3는 대조에 졌고, 버퍼 1(S bs N2)은 대조를 CONF 1.1%p, Q 1.4%p만 앞섰다. 63개 중 1개로 보아야 한다. N3 순위형(K slot·orig·full, E)도 CONF에서 대조를 4~10%p 앞섰다. 하지만 '7개 중 무작위 3개' 대조에서는 CONF 65~76, Q 71~80백분위였다. 이 이득은 3순위 자리 하나(CONF +12.5%)에서 나왔고 4순위 자리는 −46.6%였다. CONF에서 순위 자리별 수익은 순위와 무관하게 오르내린다(1위 −15.3, 2위 −23.4, 3위 +12.5, 4위 −46.6, 5위 −11.2, 6위 −25.0, 7위 +1.9). '상위 N'이라는 구분 자체에 근거가 없다."},
 {"rank": 5, "severity": "med", "stream": "A3/A4 ema40", "topic": "SEL 우위도 다중검정을 통과하지 못함",
  "claim": "1~8월(SEL)에는 벌었다 / SEL 1위 t 2.94, 대조 p 0.004",
  "evidence": {**mt, "user_reg_X0_SEL_t_naive": regX0["SEL"]["t_naive"], "user_reg_X0_SEL_t_week_clustered": regX0["SEL"]["t_week_clustered"]},
  "corrected": "U_T 종목군에서 SEL 거래 60건 이상인 서로 다른 설정은 6,087개다. 본페로니 문턱 t는 4.31인데 SEL 최대 t는 2.94이고, 통과한 설정은 0개다. SEL t≥2인 435개 가운데 CONF 평균이 양수인 것은 5.5%다. 사용자 규칙 정규장 X0의 SEL t는 1.97이지만, 같은 주 거래를 묶으면 1.13이다. A4의 무작위 대조 p값(0.004 등)도 12,800개에서 고른 25개에 대한 것이라 보정되지 않았다. 따라서 'SEL에서는 벌었다'를 'SEL에서도 우위가 입증되지 않았다(평균은 소수 큰 거래에 기댐)'로 고친다."},
 {"rank": 6, "severity": "med", "stream": "all", "topic": "CONF와 Q는 사실상 같은 구간이고 검정력이 낮다",
  "claim": "'CONF와 Q 모두에서' 나빴다/나았다를 두 개의 확인으로 서술",
  "evidence": {"window_sessions": tp["window_sessions"], "Q_share_of_CONF": tp["Q_share_of_CONF"],
               "K_slot_R_N4_weekly_diff_vs_control_t_CONF": drop["K_slot_R_N4"]["CONF"]["weekly_diff_vs_control_t"],
               "K_slot_R_N4_weeks_in_CONF": drop["K_slot_R_N4"]["CONF"]["n_weeks"]},
  "corrected": "Q 64세션은 CONF 68세션의 94%다. 주간 리밸런스로 보면 둘 다 같은 14주다. 그래서 CONF와 Q는 독립된 두 번의 확인이 아니라 한 번의 확인이다. 14주로는 상위 4개와 대조의 차이(t 0.08)처럼 몇 %p 수준의 차이를 가를 수 없다. 앞으로는 'CONF(=Q 거의 같음)'로 한 번만 세고, 결론을 '차이 없음'이 아니라 '구분 불가'로 쓴다."},
 {"rank": 7, "severity": "med", "stream": "A1 core_topn", "topic": "비중 순서(W)로 남기기는 최근 하락에서 무작위보다 나빴다",
  "claim": "고르기 효과는 0에 가깝다",
  "evidence": {n: {w: plc[g][n][w]["pct_below_actual"] for w in ("SEL", "CONF", "Q", "OCTNOV")} for g, n in (("slot_N4", "K_slot_W_N4"), ("orig_N4", "K_orig_W_N4"), ("full_N4", "K_full_W_N4"), ("orig_N3", "K_orig_W_N3"))},
  "corrected": "순위 순서(R) 상위 4개는 무작위 4개와 같다(K slot R N4: CONF 34백분위, Q 44백분위). 반면 TIME 비중 순서(W)로 남기면 SEL에서는 무작위의 95~100백분위였다. 그런데 OCTNOV에서는 2~7백분위로 뒤집혔다. SEL로 고른 K full W N4가 확인 구간에서 무너진 것과 같은 현상이다. 'W 순서는 과거에 통했다가 최근 하락에서 오히려 해로웠다'로 적는다."},
 {"rank": 8, "severity": "med", "stream": "A5 combo", "topic": "단타 자리 '손실'은 0과 구분되지 않음",
  "claim": "단타 자리는 연간(−3.4%p)과 확인 구간(−2.2%p)에서 손실",
  "evidence": {"N4R_S2reg_trades": {w: sl[w] for w in ("SEL", "CONF", "Q", "Y26")}},
  "corrected": "단타 자리(N4R S2reg)의 CONF 거래는 39건(12주)이고 평균 −0.36%, 군집 t −0.17이다. 연간 112건도 평균 −0.21%, t −0.16이다. 따라서 '손실'이 아니라 '보탬 증거 없음, 0과 구분 안 됨'이 맞다. 다만 무작위 시점 대조 50~57백분위라 진입 시점의 우위는 없다. 노출을 늘린 만큼 변동성만 더한다는 판단은 유지한다."},
 {"rank": 9, "severity": "med", "stream": "A1 core_topn", "topic": "몇 종목·몇 주 의존은 기준 규칙도 같다",
  "claim": "상위 4개는 몇 종목에 기대는 구조다(DELL 제외 +74.0→+48.3%)",
  "evidence": {"BASE_drop_DELL_universe_Y26_pct": pc(a1["leave_one_out_K_slot_R_N4"]["drops"][0]["baseline_universe_drop"]["Y26"]["ret"]),
               "BASE_Y26_drop_best3_weeks_pct": pc(drop["BASE"]["Y26"]["drop_own_best3"]),
               "K_slot_R_N4_Y26_drop_best3_weeks_pct": pc(drop["K_slot_R_N4"]["Y26"]["drop_own_best3"]),
               "BASE_CONFweekly_drop_best3_pct": pc(drop["BASE"]["CONF"]["drop_own_best3"]),
               "K_slot_R_N4_CONFweekly_drop_best3_pct": pc(drop["K_slot_R_N4"]["CONF"]["drop_own_best3"])},
  "corrected": "DELL을 빼면 기준 7종목도 +160.9%에서 +118.1%로 떨어진다. 2026년 최고 3주를 빼면 기준은 +160.9%에서 +59.2%로, 상위 4개는 +74.0%에서 +24.4%로 줄어든다. 몇 종목과 몇 주에 기대는 것은 규칙 전체의 성질이지, 상위 4개만의 약점이 아니다. 상위 4개를 기각하는 근거는 '대조와 같음 + 연간 수익 절반'으로 충분하다."},
 {"rank": 10, "severity": "low", "stream": "A1/A5", "topic": "변형 수에 중복이 있음",
  "claim": "변형 63개, 현금 드는 52개 중 CONF 21개가 대조를 이김",
  "evidence": {"duplicates": "K_slot_R_N7≡K_slot_W_N7, E_N1≡K_full_R_N1, E_N2≈K_full_R_N2, N7 변형 6개≡BASE(K_orig·K_full·S)"},
  "corrected": "서로 다른 결과를 낸 변형은 63개보다 적다(최소 8개가 중복이거나 거의 같다). 변형끼리 같은 종목을 겹쳐 들어 서로 독립인 표가 아니다. 'x/52개가 이김'은 경향을 보여 줄 뿐 유의성 근거가 아니다."},
 {"rank": 11, "severity": "low", "stream": "A1/A5", "topic": "구간 길이와 기준 수치 표기",
  "claim": "A1 '235세션', 'Q 63세션'; BRIEF '데스크 2026 +167.5%, 최근 분기 −11.1%'",
  "evidence": {"A1_meta_days": a1["meta"]["days"], "window_sessions": tp["window_sessions"]},
  "corrected": "실제 평가일은 234세션(1/2~12/7)이고 Q(9/8~12/7)는 64세션이다. BRIEF의 데스크 수치는 11/18까지, 다른 정의로 잰 값이다. 이번 연구의 기준은 주간 규칙 0bp Y26 +160.9%, Q −16.3%(10bp +156.4%, −16.7%)이고 전환 경로는 +208.9%, Q +7.0%다. 보고서에 기준을 섞지 않는다."},
 {"rank": 12, "severity": "low", "stream": "A1", "topic": "K slot N≥4는 반도체 50% 상한을 넘을 수 있음",
  "claim": "사용자 안 '상위 4개, 나머지 현금'(K slot R N4)",
  "evidence": {"note": a1["meta"]["notes"][0]},
  "corrected": "K slot은 상한을 적용하지 않아 반도체 4/7=57%까지 갈 수 있다. §3 상한을 지킨 상위 4개 안은 K orig R N4다(Y26 +89.0%, CONF −10.1%, Q −9.7%; 대조 +77.3%, −9.6%, −10.4%). 결론은 같다."},
 {"rank": 13, "severity": "low", "stream": "A3/A5", "topic": "깨어 있는 시간 체결 현실성",
  "claim": "X1(한국 08~24시)로 현실 반영",
  "evidence": {"reg_X1_entry_signal_asleep_share": regX1["entry_signal_while_asleep_share"], "reg_X1_entry_fill_ext_share": regX1["entry_fill_ext_share"],
               "reg_X1_median_delay_hours": regX1.get("entry_lag_hours_median_when_delayed")},
  "corrected": "정규장 봉 신호의 90%가 자는 시간에 나왔다. 그래서 정규장 X1은 신호 뒤 평균 약 5시간 늦게, 90%를 정규장 밖(애프터·프리)에서 사는 전략이다. 정규장 밖 0.25% 비용은 소형주 호가 폭에 비해 낙관적일 수 있다. 다만 이것은 이미 기각된 결론을 더 강하게 만들 뿐이다."},
 {"rank": 14, "severity": "low", "stream": "A2 trend_carry", "topic": "T6 발동 3회 중 1회는 마지막 날",
  "claim": "T6 d30 발동 7/27, 11/23, 12/7",
  "evidence": {"note": "12/7은 평가 마지막 세션이라 효과가 하루뿐이다"},
  "corrected": "실질적으로 정보가 있는 발동은 2회다. '관찰 후보' 판정은 유지하되, 근거 표본이 2주라고 적는다."},
]

survive = {
 "A1_topN_no_selection_edge": {"verdict": "유지(강화)", "why": "무작위 하위집합 대조(1,000회)에서 K slot R N4 CONF 34·Q 44·SEL 82백분위, 같은 비중 대조와의 주간 차이 t 0.08",
                               "numbers": {w: plc["slot_N4"]["K_slot_R_N4"][w] for w in ("SEL", "CONF", "Q", "JUL", "OCTNOV")}},
 "A1_forward_tests": {"verdict": "유지", "why": "SEL 1위 K full W N4가 확인 구간 붕괴, W 순서 OCTNOV 2~7백분위로 일관"},
 "A1_user_top4": {"verdict": "유지(표현 수정)", "why": "덜 빠진 것은 현금 43% 효과. 단 '몇 종목 의존'은 기준도 같음"},
 "A2_trend_carry_reject": {"verdict": "유지", "why": "추가 반례 없음. T6 근거 표본은 실질 2주"},
 "A3_A4_no_edge": {"verdict": "유지(표현 수정)", "why": "무작위 대조·다중검정으로 유지. 다만 CONF 손실은 OCTNOV 하나에서 나왔고 SEL 우위도 미입증"},
 "A5_combo_reject": {"verdict": "유지(수치·표현 수정)", "why": "기준 4~12월 +156.4%→+81.8% 정정, 단타 손실은 0과 구분 안 됨"},
}

out = {"stream": "V2 critic", "inputs": ["results/core_topn", "results/trend_carry", "results/ema40", "results/ema40_validate", "results/combo"],
       "extra_code": ["code/critic/checks_topn.py", "code/critic/checks_ema.py", "code/critic/build_critic.py"],
       "extra_outputs": ["results/verify/critic_topn_checks.json", "results/verify/critic_ema_checks.json"],
       "extra_tests": {"random_subset_placebo": "N=2..5 x sizing slot/orig/full, 1,000 draws each = 12,000 sims (0bp)",
                       "rank_slot_alone": 7, "drop_best3_weeks_variants": 9, "ema_trade_splits": 4, "grid_multiple_testing_distinct_configs": mt["distinct_configs_n_ge_60"]},
       "issues": issues, "headline_survival": survive}
with open(os.path.join(V, "critic.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1, default=float)
print("ok", len(issues))
