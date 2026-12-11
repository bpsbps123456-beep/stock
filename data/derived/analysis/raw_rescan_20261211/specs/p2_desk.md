# 원래 수익 재발굴 — 단계 2 재시험 (p2_desk: 데스크 7종목 야간 지정가·칼만)

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (2개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "desk-seven-overnight-limit2-tp1",
  "date": "2026-09-29",
  "folder": "data/derived/analysis/kalman_zones",
  "report": "data/derived/analysis/kalman_zones/report.md:180",
  "instrument": "당시 데스크 7종목(AMD ARM DELL INTC SNDK STX WDC)",
  "timeframe": "60분·최근 5분 체결",
  "rule": "야간 데스크 7종목, 정규·프리장 60분 및 최근 5분. 추가 필터 없음. 직전 정규장 종가 −2% 지정가를 정규장에 매수. 체결이 깨어 있는 시간 중이면 +1% 매도를 즉시 활성화, 이후면 처음 깨어 난 봉부터 활성화. 매도 체결은 깨어 있는 프리장과 모든 정규장. 미체결은 진입 세션에서 두 세션 뒤 정규장 시가에 정리.",
  "orig_verdict": "옛 가상 표시 후 삭제",
  "dismiss_class": "regime",
  "dismiss_reason": "추세 지표나 보유보다 수익이 작았고, 낮은 체결 현실성과 자금 분할. 이격 전용 파인 변경 시 해당 매매 표시 삭제.",
  "raw_evidence": {
   "window": "2026-01~09, 최근 7~09 5분판",
   "trades": 798,
   "cum": 1.31264,
   "mean": 0.008027,
   "win": 0.857143,
   "mdd": -0.179773,
   "q4": null,
   "source": "data/derived/analysis/kalman_zones/results/run_on_zero.parquet:entry=종가-2%,filter=없음,tgt=.01,hold=2; data/derived/analysis/kalman_zones/results/run_on2_strict.parquet",
   "recent_cum": 0.186051,
   "recent_n": 301,
   "recent_win": 0.910299,
   "recent_mean": 0.004329,
   "strict_cum": 1.085852,
   "fills_per_day_all_symbols": 4.336957
  },
  "data_available": "data/derived/analysis/kalman_zones/results/run_on_zero.parquet, code/run_on.py·sim_on.py 및 60분·5분 Alpaca SIP",
  "kst_executable": "진입은 자정 전 사전 지정가, 익절은 깨어 있는 프리장부터 지정가, 둘째 미국 시가(22:30/23:30) 정리.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "연중과 최근 창의 계좌 원수익이 뚜렷하고 관측 빈도상 한 자리 15회 재시험 가능. 원 표는 7자리이므로 한 자리 결과는 아직 없다.",
  "found_in": "d4"
 },
 {
  "id": "desk-seven-kalman-240m",
  "date": "2026-09-28",
  "folder": "data/derived/analysis/kalman_zones",
  "report": "data/derived/analysis/kalman_zones/report.md:3",
  "instrument": "당시 야간 데스크 7종목",
  "timeframe": "240분",
  "rule": "AMD ARM DELL INTC SNDK STX WDC, 미국 RTH 240분. 칼만 process .02727·measurement 3.0·평활 21봉, 잔차 RMS 50봉, a=.75 b=1.75. 알려진 신호로 매수·패닉 구간 매수, 과매수 절반 익절, 평범 보유, 매도 구간 손절. 패닉 매수분은 평범 회복 전 손절 보류. 보통 주문 다음 정규장 시가, 룰에 정한 야간 예약 지정가 허용.",
  "orig_verdict": "칼만 기준선은 표시·운용 배분 미채택",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "앞 학습 최적 설정(19,600칸)과 7종목 동일비중이며 27 이웃 검증 중앙 +17.5%에 그쳤다.",
  "raw_evidence": {
   "window": "2026-01~09-25, 6~9월 검증",
   "trades": null,
   "cum": 2.326,
   "mean": null,
   "win": null,
   "mdd": -0.178,
   "q4": null,
   "source": "data/derived/analysis/kalman_zones/report.md:218-241",
   "h2_proxy_cum": 0.334,
   "recent_5m_account_cum": 0.314,
   "costs_per_side": 0.0005
  },
  "data_available": "data/derived/analysis/kalman_zones/code/ 및 60분 yfinance/Alpaca SIP 정규장",
  "kst_executable": "전일 확정 정규장 데이터로 다음 시가가 가능. 원 규칙 절반 익절과 종목 동시 보유를 단계 2에 맞춰 조정해야 함.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "최근 플러스도 크지만 원형과 한 자리 무분할 회계 차이가 큼.",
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_desk_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
