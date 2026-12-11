# 원래 수익 재발굴 — 단계 2 재시험 (p2_shock: 미국 급락주·AI 관심주 장중 반등)

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (4개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "opening-shock-0940-tp2",
  "date": "2026-10-08~10",
  "folder": "data/derived/analysis/premarket_shock",
  "report": "data/derived/analysis/premarket_shock/report.md",
  "instrument": "미국 전일 대비 −7% 급락 연구 우주",
  "timeframe": "정규장 5분, 확인 1분",
  "rule": "미국 급락 연구에서 09:40 ET 종료 5분봉 종가가 전일 종가 대비 −7% 이하인 종목을 그 봉 종가에 한 번 매수한다. +2% 지정가로 팔고 미체결이면 다음 정규장 시가에 청산한다. 같은 날 복수 종목 신호는 원본 행 별도이며 다음 단계 한 자리 회계에서 걸러야 한다.",
  "orig_verdict": "기각",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "고정시각 뒤 평균 +0.33~+0.55%, 두 급반등 날 제거 시 −0.2~−0.8%; 6개 지지선+3% 및 장종일 저점−1% 손절 평균 +0.44/+0.44/+0.31%(75~83행). 장초 체결 가능성 별도.",
  "raw_evidence": {
   "window": "2026년 뒤 창(9~10월), 09:40 ET 5분봉",
   "trades": 180,
   "cum": null,
   "mean": 0.00546046,
   "win": null,
   "mdd": null,
   "q4": null,
   "source": "data/derived/analysis/premarket_shock/results/timeslot.csv#win=뒤,bar=5,t=580,+2%, data/derived/analysis/premarket_shock/report.md:299-326"
  },
  "data_available": "연구 우주와 SIP 1·5분봉, results/timeslot.csv",
  "kst_executable": "신호 22:40/23:40 KST. +2% 지정가 유지, 미체결은 다음 깨어 있는 시가 대응. 신호 봉 종가 체결 지연 점검.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "앞 133행 +0.1797%, 뒤 180행 +0.5460%. 여러 종목 같은 날에 집중하고 급반등 이틀 제외 시 손실.",
  "index_line": 95,
  "found_in": "d2"
 },
 {
  "id": "opening-shock-six-supports",
  "date": "2026-10-08~10",
  "folder": "data/derived/analysis/premarket_shock",
  "report": "data/derived/analysis/premarket_shock/report.md",
  "instrument": "미국 급락주 연구 우주",
  "timeframe": "정규장 5분, 교차 3분",
  "rule": "정규장 5분봉에서 좌우 15분 피벗을 확인하고 0.5% 폭으로 합친다. 당일 피벗은 오른쪽 15분이 지나야 반영한다. 확인된 선이 그 봉까지의 당일 최고가 이하고 종가보다 0.2% 넘게 위일 때 붕괴로 세어, 09:45 이상 11:00 ET 미만 전일 대비 −7% 이하이며 처음 6개가 무너진 봉 종가에 매수한다. +3% 지정가와 진입까지의 당일 저가 −1% 손절을 정규장 내내 적용하며 나머지는 원연구처럼 다음 정규장 시가에 청산한다.",
  "orig_verdict": "기각",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "고정시각 뒤 평균 +0.33~+0.55%, 두 급반등 날 제거 시 −0.2~−0.8%; 6개 지지선+3% 및 장종일 저점−1% 손절 평균 +0.44/+0.44/+0.31%(75~83행). 장초 체결 가능성 별도.",
  "raw_evidence": {
   "window": "2026년 앞5/뒤5/뒤3; 뒤 5분 평균",
   "trades": 83,
   "cum": null,
   "mean": 0.0044,
   "win": 0.42,
   "mdd": null,
   "q4": null,
   "source": "data/derived/analysis/premarket_shock/results/supports.txt:440-443"
  },
  "data_available": "SIP 1·3·5분, code/supports.py와 원 연구 우주",
  "kst_executable": "11 ET 전 주문은 여름까지만 전부 해당, 겨울은 10 ET 이전만. 미리 걸고 유지하는 손절 지원 확인 필요.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "뒤 두 봉 창 +0.44/+0.31%, 75~83행. 장시간 손절과 매도 미끄러짐, 120칸 선택 의존.",
  "index_line": 95,
  "found_in": "d2"
 },
 {
  "id": "ema60-equity-3pct-deviation",
  "date": "2026-10-11",
  "folder": "data/derived/analysis/trend_zones",
  "report": "data/derived/analysis/trend_zones/report.md:103",
  "instrument": "136개 미국 AI 관심주(ETF 제외)",
  "timeframe": "3분",
  "rule": "136개 미국 관심종목, 3분 확정봉 EMA60의 직전 값보다 3% 낮은 가격에 닿으면 min(시가, 지정가)에 매수. RSI14 70 초과 또는 한국 08시 첫 봉 청산. 전일 상승 ≥7%면 정규장 매수를 건너뜀. 후반 9/9~10/9은 정확 3분봉; 앞 창 5분 근사.",
  "orig_verdict": "기본 2% 유지",
  "dismiss_class": "regime",
  "dismiss_reason": "깊게 매수하면 평균은 늘지만 신호 감소로 합이 줄고 애프터 중심. 3배 ETF 3%는 별도 채택판.",
  "raw_evidence": {
   "window": "2026-09-09~10-09 정확판",
   "trades": null,
   "cum": null,
   "mean": 0.0206,
   "win": null,
   "mdd": null,
   "q4": null,
   "source": "data/derived/analysis/trend_zones/report.md:90-145; data/derived/analysis/trend_zones/results/dip_gap_risk.txt; data/derived/analysis/trend_zones/results/dip_zone_gap.txt",
   "rth_avg": 0.0072,
   "early_5m_avg": 0.0147,
   "portfolio_cum_no_after_k5": 0.407
  },
  "data_available": "data/derived/analysis/trend_zones/../dip_reason/code 및 Alpaca SIP RTH/프리장",
  "kst_executable": "순수 프리장·자정 전 RTH 및 08시 청산 신호만 직접 적용. 24시간 원형 매도 일부 불가.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "애프터 제외한 바구니에서도 플러스이나 한 자리 및 정확한 08~24 KST 제한을 검증해야 함.",
  "found_in": "d4"
 },
 {
  "id": "ema60-rth-second-support",
  "date": "2026-10-10",
  "folder": "data/derived/analysis/dip_reason",
  "report": "data/derived/analysis/dip_reason/report.md",
  "instrument": "미국 AI 관심주 137종목",
  "timeframe": "3분·앞 창 5분",
  "rule": "기존 EMA60−2% 이격과 RSI14>70 다음 봉 시가 또는 한국 08시 청산을 재사용. 정규장 매수 신호만 당시 P 아래 두 번째 확정 지지 구역 하단 지정가로 미루고 장 종료에 취소(Lr). 프리·애프터는 P 지정가. 2자리·대기 주문도 자리 차지한 원 결과.",
  "orig_verdict": "미채택",
  "dismiss_class": "regime",
  "dismiss_reason": "정규장 미루기와 칸 재배치가 같이 작용. 깊이가 같은 지정가 대조도 비슷하고 장외 이상 체결 영향이 남았다.",
  "raw_evidence": {
   "window": "2026 9월~10월 확인 창, 전체137·묶음 K2",
   "trades": 95,
   "cum": null,
   "mean": null,
   "win": null,
   "mdd": -0.058,
   "q4": null,
   "source": "data/derived/analysis/dip_reason/results/support/defer_zone_hybrid_port.txt:394,1612",
   "portfolio_simple_return": 0.752,
   "earlier_simple_return": 1.615,
   "portfolio_compound_if_only_exits": 1.111
  },
  "data_available": "data/derived/analysis/dip_reason/results/support/defer_zone_hybrid_port.txt와 1분/5분 Alpaca SIP 및 원 재현 코드",
  "kst_executable": "프리장과 자정 전 동적 지정가는 가능. 정규장 자정 후 신규 신호 및 대부분 애프터 원형은 불가.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "포트폴리오 단순합 큰 플러스. 얇은 세션과 자정 제한을 빼면 규모를 새로 확인해야 함.",
  "found_in": "d4"
 }
]
```

## 해야 할 일

1. 후보마다 원래 연구 폴더의 보고서·코드를 읽고 규칙을 그대로 재현한다.
   - 본 구간은 2026-07-01~자료 끝이다.
   - 원 보고서 숫자와 다르면 이유를 적는다(구간·비용·회계 차이 등).
2. PROTOCOL §3의 원래 수익 지표를 낸다. 한 자리 회계, 비용 0%, 7~9월·10~12월, 달별, 최악 거래, 큰 거래 3번 뺀 누적을 포함한다.
3. 작은 격자로 **원래 수익 최대 지점**과 **변동성 조정 1위**(누적 ÷ |최대 낙폭|, 거래 15번 이상)를 찾는다.
   - 격자는 계산 전에 card.md 맨 위에 적는다.
   - 낙폭이 0인 설정은 '한 번도 안 진 설정'으로 따로 표시한다.
   - 1위가 동률이면 동률 설정들의 평균과 최악을 같이 적는다.
4. 앞→뒤 확인: 7~9월(청산이 9/30 전에 끝난 거래만)로 고른 1위의 10~12월 성적. 가능하면 매달 직전 2개월 1위 이동 전방도 낸다.
5. 같은 계열 후보끼리 자료·코드가 겹치면 공통 코드 하나로 묶어도 된다. 결과 폴더는 후보마다 따로 둔다.
6. 결과물:
   - 후보마다 `data/derived/analysis/raw_rescan_20261211/cands/<후보 id>/`에 `code/`, `results/result.json`(PROTOCOL §4 키), `card.md`(한국어)
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_shock_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
