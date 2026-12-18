"""diag.json의 숫자로 findings 문장을 만든다(diag.py가 부른다). 숫자는 전부 res에서 읽는다."""
from __future__ import annotations


def _p(x, d=2):
    return "NA" if x is None else f"{x * 100:+.{d}f}%"


def _f(x, d=3):
    return "NA" if x is None else f"{x:+.{d}f}"


def make_findings(res):
    q1, q2, q3, q4, q5, q6 = (res["Q1_beta"], res["Q2_conditional"]["ports"], res["Q3_drawdown_vs_rebound_posthoc"]["by_W"],
                              res["Q4_profiles"]["tickers"], res["Q5_case"], res["Q6_horizon"]["signals"])
    S = q1["signals"]

    def cb(sid, p):
        return S[sid]["corr_beta"][p]["mean"]

    def ic(sid, kind, p):
        v = S[sid][kind][p]
        return f"{_f(v['mean'])}(t {v['t']})"

    pb = q1["top3_pick_beta"]
    out = []
    out.append(
        "[베타] 상승 포착률 S3는 대부분 고베타다: 직전 20일 베타와의 단면 스피어먼 평균 S3 15분 W3 앞 "
        f"{_f(cb('S3|15m|W3', 'front'), 2)}/뒤 {_f(cb('S3|15m|W3', 'back'), 2)}, 60분 W5 {_f(cb('S3|60m|W5', 'front'), 2)}/{_f(cb('S3|60m|W5', 'back'), 2)}; "
        f"상위 3 평균 베타 {pb['S3|15m|W3']['front']['mean_beta_top3']:.2f}(단면 백분위 {pb['S3|15m|W3']['front']['mean_beta_pctile_top3']:.2f}). "
        f"반등 S5·S6는 절반쯤 베타(S6 60분 W5 {_f(cb('S6|60m|W5', 'front'), 2)}/{_f(cb('S6|60m|W5', 'back'), 2)}, 상위 3 베타 {pb['S6|60m|W5']['front']['mean_beta_top3']:.2f}), "
        f"S7 낙폭 회복률·S4 비대칭·S0은 베타와 거의 무관(S7 40분 W3 {_f(cb('S7|40m|W3', 'front'), 2)}/{_f(cb('S7|40m|W3', 'back'), 2)}, S0 W3 {_f(cb('S0|na|W3', 'front'), 2)}/{_f(cb('S0|na|W3', 'back'), 2)}).")
    out.append(
        f"[베타 중립 IC] 다음 날 IC 원값→베타 중립: S3 15분 W3 앞 {ic('S3|15m|W3', 'IC', 'front')}→{ic('S3|15m|W3', 'IC_beta_neutral', 'front')}, "
        f"뒤 {ic('S3|15m|W3', 'IC', 'back')}→{ic('S3|15m|W3', 'IC_beta_neutral', 'back')}; S6 60분 W5 앞 {ic('S6|60m|W5', 'IC', 'front')}→{ic('S6|60m|W5', 'IC_beta_neutral', 'front')}, "
        f"뒤 {ic('S6|60m|W5', 'IC', 'back')}→{ic('S6|60m|W5', 'IC_beta_neutral', 'back')}; S7 40분 W3 뒤 {ic('S7|40m|W3', 'IC', 'back')}→{ic('S7|40m|W3', 'IC_beta_neutral', 'back')}. "
        f"베타 자체 IC 앞 {_f(q1['IC_of_beta']['front']['mean'])}(t {q1['IC_of_beta']['front']['t']}), 뒤 {_f(q1['IC_of_beta']['back']['mean'])}(t {q1['IC_of_beta']['back']['t']}). "
        f"앞 구간 음의 IC 중 베타 몫: S3 15분 W3 {1 - S['S3|15m|W3']['IC_beta_neutral']['front']['mean'] / S['S3|15m|W3']['IC']['front']['mean']:.0%}, "
        f"S6 60분 W5 {1 - S['S6|60m|W5']['IC_beta_neutral']['front']['mean'] / S['S6|60m|W5']['IC']['front']['mean']:.0%}(B가 7~10월 {_p(q4['CRDO']['Jul-Oct']['B_cum'], 0)} 내린 구간에서 고베타 손해). "
        f"S7의 감소는 표본이 같아(IC_same_sample) 1.5 동점을 베타로 가른 효과다. 베타 중립 IC가 앞·뒤 모두 t≥2인 신호는 249개 중 {q1['neutral_IC_scan']['all_both_t_ge2_beta_neutral']}개"
        f"(원 IC도 {q1['neutral_IC_scan']['all_both_t_ge2_raw']}개); S0·S3~S7 {q1['neutral_IC_scan']['n_S0_S3to7']}개 중 앞 구간 최대 t {q1['neutral_IC_scan']['S0_S3to7_max_t_front_beta_neutral']:.2f}, "
        f"뒤 최대 {q1['neutral_IC_scan']['S0_S3to7_max_t_back_beta_neutral'][0]} t {q1['neutral_IC_scan']['S0_S3to7_max_t_back_beta_neutral'][1]:.2f}(그 신호의 앞 구간 베타 중립 IC는 음수이거나 0 근처).")
    s3, bt, s0, s7 = q2["S3|15m|W3|K3|TOP"], q2["beta|K3|TOP"], q2["S0|na|W3|K3|TOP"], q2["S7|40m|W3|K3|TOP"]
    out.append(
        f"[상승일·하락일] S3 15분 W3 상위 3의 EW 대비 초과: 상승일 앞 {_p(s3['front']['up']['mean'])}(n {s3['front']['n_up']})/뒤 {_p(s3['back']['up']['mean'])}(n {s3['back']['n_up']}), "
        f"하락일 앞 {_p(s3['front']['down']['mean'])}(n {s3['front']['n_down']})/뒤 {_p(s3['back']['down']['mean'])}(n {s3['back']['n_down']}); 포착 상승/하락 앞 {s3['front']['capture_up']:.2f}/{s3['front']['capture_down']:.2f}, 뒤 {s3['back']['capture_up']:.2f}/{s3['back']['capture_down']:.2f}. "
        f"베타 상위 3도 같은 모양(상승일 {_p(bt['front']['up']['mean'])}/{_p(bt['back']['up']['mean'])}, 하락일 {_p(bt['front']['down']['mean'])}/{_p(bt['back']['down']['mean'])}). "
        f"S0 W3·S7 40분 W3는 상승·하락일 차이가 작다(포착 ≈1; S7 상승 {_p(s7['back']['up']['mean'])}, 하락 {_p(s7['back']['down']['mean'])} 뒤). "
        f"뒤 구간 전체 평균 초과: S3 {_p(s3['back']['all']['mean'])}(t {s3['back']['all']['t']}), 베타 상위 {_p(bt['back']['all']['mean'])}, S0 W3 {_p(s0['back']['all']['mean'])}.")
    w5, w3 = q3["W5"], q3["W3"]
    ds = w5["2x2"]["deepDD_strongReb"]
    ot = w5["2x2"]["others_vs_deep_strong"]
    out.append(
        "[사후: 낙폭 대 반등 힘] 60분봉 고점 대비 낙폭 DD는 얕을수록 다음 날 약간 강했다(IC W3 앞/뒤 "
        f"{_f(w3['IC_DD']['front']['mean'])}/{_f(w3['IC_DD']['back']['mean'])}, W5 {_f(w5['IC_DD']['front']['mean'])}/{_f(w5['IC_DD']['back']['mean'])}, 모두 |t|<1.5). "
        f"같은 봉·창의 자기 저점 반등 S6는 W5 앞 {_f(w5['IC_S6']['front']['mean'])}(t {w5['IC_S6']['front']['t']})/뒤 {_f(w5['IC_S6']['back']['mean'])}로 낙폭보다 나빴다. "
        f"'깊게 빠졌지만 반등 센'(하위 1/3 DD × 상위 1/3 S6, W5) 다음 날 초과: 앞 {_p(ds['front']['pooled_mean_excess'])}({ds['front']['stock_days']}종목·일), 뒤 {_p(ds['back']['pooled_mean_excess'])}({ds['back']['stock_days']}), "
        f"최근 분기 일평균 {_p(ds['q4']['daily']['mean'])}(t {ds['q4']['daily']['t']}); 나머지 앞 {_p(ot['front']['pooled_mean_excess'])}/뒤 {_p(ot['back']['pooled_mean_excess'])}. "
        "다음 날 기준으로는 사용자 가설과 반대 방향(유의성은 최근 분기만 |t|>2). DD는 베타와 음의 상관(W5 "
        f"{_f(w5['corr_DD_beta']['front']['mean'], 2)}): 깊은 낙폭+강한 반등 = 고변동·고베타 종목.")
    c, a, g, nv = q4["CRDO"], q4["ALAB"], q4["GLW"], q4["NVDA"]
    out.append(
        f"[종목 프로필 7~10월/11~12월] CRDO 베타 {c['Jul-Oct']['beta']:.2f}/{c['Nov-Dec']['beta']:.2f}, 상승 포착 {c['Jul-Oct']['up_capture']:.2f}/{c['Nov-Dec']['up_capture']:.2f} < 하락 포착 {c['Jul-Oct']['down_capture']:.2f}/{c['Nov-Dec']['down_capture']:.2f}, "
        f"최대 낙폭 {_p(c['Jul-Oct']['max_dd'], 0)}/{_p(c['Nov-Dec']['max_dd'], 0)} — '많이 빠지고 세게 오르는' 성질은 반등 우위가 아니라 고베타(하락 쪽이 더 큼). "
        f"ALAB 베타 {a['Jul-Oct']['beta']:.2f}/{a['Nov-Dec']['beta']:.2f}, 상승/하락 포착 {a['Jul-Oct']['up_capture']:.2f}/{a['Jul-Oct']['down_capture']:.2f} → {a['Nov-Dec']['up_capture']:.2f}/{a['Nov-Dec']['down_capture']:.2f}; "
        f"GLW 베타 {g['Jul-Oct']['beta']:.2f}/{g['Nov-Dec']['beta']:.2f}; NVDA 베타 {nv['Jul-Oct']['beta']:.2f}/{nv['Nov-Dec']['beta']:.2f}(11~12월 하락 포착 {nv['Nov-Dec']['down_capture']:.2f} > 상승 {nv['Nov-Dec']['up_capture']:.2f}). "
        f"S3 15분 W3 평균 순위(51종목): ALAB {a['Jul-Oct']['avg_rank']['S3|15m|W3']:.1f}/{a['Nov-Dec']['avg_rank']['S3|15m|W3']:.1f}, CRDO {c['Jul-Oct']['avg_rank']['S3|15m|W3']:.1f}/{c['Nov-Dec']['avg_rank']['S3|15m|W3']:.1f}, "
        f"GLW {g['Jul-Oct']['avg_rank']['S3|15m|W3']:.1f}/{g['Nov-Dec']['avg_rank']['S3|15m|W3']:.1f}, NVDA {nv['Jul-Oct']['avg_rank']['S3|15m|W3']:.1f}/{nv['Nov-Dec']['avg_rank']['S3|15m|W3']:.1f}; "
        f"S0 W3 순위는 CRDO {c['Jul-Oct']['avg_rank']['S0|na|W3']:.1f}/{c['Nov-Dec']['avg_rank']['S0|na|W3']:.1f}로 중하위.")
    e1, e2 = q5["dec1216_entry1217_open_to_close"], q5["dec1215_entry1216_open_to_open"]
    sg = e1["signals"]
    out.append(
        f"[사례 12/16 결정→12/17 시가→종가] CRDO {_p(e1['returns']['CRDO'])}({e1['realized_return_rank']['CRDO']}위/51), ALAB {_p(e1['returns']['ALAB'])}({e1['realized_return_rank']['ALAB']}위), "
        f"GLW {_p(e1['returns']['GLW'])}({e1['realized_return_rank']['GLW']}위), NVDA {_p(e1['returns']['NVDA'])}({e1['realized_return_rank']['NVDA']}위), EW {_p(e1['EW'])} "
        f"(참고 12/16 종가→12/17 종가: CRDO {_p(e1['ref_close_to_close_entry_day']['CRDO'])}, ALAB {_p(e1['ref_close_to_close_entry_day']['ALAB'])}, GLW {_p(e1['ref_close_to_close_entry_day']['GLW'])}, B {_p(e1['ref_close_to_close_entry_day']['B'])}). "
        f"12/16 순위 ALAB/CRDO/GLW/NVDA: S3 15분 W3 {'/'.join(str(sg['S3|15m|W3']['ranks'][t]) for t in ['ALAB', 'CRDO', 'GLW', 'NVDA'])}, "
        f"S2 60분 W5 {'/'.join(str(sg['S2|60m|W5']['ranks'][t]) for t in ['ALAB', 'CRDO', 'GLW', 'NVDA'])}, S0 W1 {'/'.join(str(sg['S0|na|W1']['ranks'][t]) for t in ['ALAB', 'CRDO', 'GLW', 'NVDA'])}, "
        f"S0 W3 {'/'.join(str(sg['S0|na|W3']['ranks'][t]) for t in ['ALAB', 'CRDO', 'GLW', 'NVDA'])}, S7 40분 W3 {'/'.join(str(sg['S7|40m|W3']['ranks'][t]) for t in ['ALAB', 'CRDO', 'GLW', 'NVDA'])}. "
        f"상위 3 수익: S3 15분 W3 {_p(sg['S3|15m|W3']['top3_mean'])}, S2 60분 W5 {_p(sg['S2|60m|W5']['top3_mean'])}, S0 W3 {_p(sg['S0|na|W3']['top3_mean'])} vs EW {_p(e1['EW'])}. "
        f"12/15→12/16(시가→시가): S3 15분 W3 상위 3 {_p(e2['signals']['S3|15m|W3']['top3_mean'])}(ALAB 1위) vs EW {_p(e2['EW'])}. "
        "두 날 모두 B가 크게 오른 날이라 고베타 선택이 이긴 경우다(위 상승일 패턴). CBRS가 대부분 신호에서 1위였다.")
    ov = q1["signal_overlap_top3_vs_S0W3"]
    out.append(
        f"[신호 겹침] S7 40분 W3는 1.5 상한 동점이 하루 평균 앞 {ov['S7|40m|W3_cap1.5']['front']['mean_n_at_cap']:.1f}/뒤 {ov['S7|40m|W3_cap1.5']['back']['mean_n_at_cap']:.1f}종목이고 동점은 S0으로 갈라, "
        f"상위 3이 S0 W3 상위 3과 같은 날이 앞 {ov['S7|40m|W3']['front']['share_days_identical']:.0%}/뒤 {ov['S7|40m|W3']['back']['share_days_identical']:.0%}; "
        f"S4 15분 W3도 같은 날 {ov['S4|15m|W3']['front']['share_days_identical']:.0%}/{ov['S4|15m|W3']['back']['share_days_identical']:.0%}. S3 15분 W3는 평균 {ov['S3|15m|W3']['back']['mean_shared_of3']:.2f}/3만 겹친다. "
        "S7의 뒤 구간 양의 IC는 상당 부분 '의미 있는 하락 없음' 동점 묶음과 S0 순위에서 나온다.")
    h = q6
    out.append(
        f"[보유 기간] S3 15분 W3 IC h1 앞 {_f(h['S3|15m|W3']['h1']['front']['mean'])}/뒤 {_f(h['S3|15m|W3']['h1']['back']['mean'])} → h5 앞 {_f(h['S3|15m|W3']['h5']['front']['mean'])}(NW t {h['S3|15m|W3']['h5']['front']['t_nw']})/뒤 {_f(h['S3|15m|W3']['h5']['back']['mean'])}, "
        f"최근 분기 h5 {_f(h['S3|15m|W3']['h5']['q4']['mean'])}(NW t {h['S3|15m|W3']['h5']['q4']['t_nw']}). S6 60분 W5 h5 앞 {_f(h['S6|60m|W5']['h5']['front']['mean'])}/뒤 {_f(h['S6|60m|W5']['h5']['back']['mean'])}(NW t {h['S6|60m|W5']['h5']['back']['t_nw']}). "
        f"S7 40분 W3만 h1 뒤 {_f(h['S7|40m|W3']['h1']['back']['mean'])}(t {h['S7|40m|W3']['h1']['back']['t']})이고 h3·h5는 0 근처. S0 W3 h3 앞 {_f(h['S0|na|W3']['h3']['front']['mean'])}(NW t {h['S0|na|W3']['h3']['front']['t_nw']}) — 앞선 rs_pullback의 단기 반전과 같은 방향. "
        "반등·상승 포착 신호는 오래 들수록 더 나빠진다.")
    out.append(
        "[종합·진단] '상승 포착·반등 탄력'은 대부분 고베타의 다른 이름이다. 고베타 묶음은 B 상승일에 이기고 하락일에 져서 방향이 맞은 날(12/16·12/17)만 크게 보인다. "
        "베타를 뺀 다음 날 IC가 앞·뒤 모두 양수이면서 유의한 반등 신호는 없고, 사후 2×2에서도 '깊게 빠졌지만 반등 센' 종목은 다음 날 EW보다 약했다. "
        f"best-IC 계열 대표(앞 구간 1위, 사후 선택): {', '.join(q1['best_front_by_family'].values())}.")
    return out
