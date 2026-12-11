# 원래 수익 재발굴 — 단계 2 재시험 (p2_soxs_red: SOXL 음봉 연속·이평 뒤집힘 → SOXS(40분·30분))

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (5개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "soxs-r1-red-run",
  "date": "2026-12-09",
  "folder": "data/derived/analysis/red_run_short_20261207",
  "report": "data/derived/analysis/red_run_short_20261207/r1_soxs.pine",
  "instrument": "SOXS (SOXL·SOXX 신호)",
  "timeframe": "40분·5분·일봉",
  "rule": "23시간 차트 5분봉을 뉴욕 00:00 기준 40분 격자로 묶는다. SOXL 종가<시가 정확히 2번째 음봉 마감, 당시 확인된 SOXX 일봉 종가<EMA20이면 KST 08~24시의 유효한 다음 실행 5분 시가에 SOXS 매수. 목표·손절 ±5%(동시 충족 시 손절 우선), 미충족은 다음 날 정규장 종가. 청산 봉에는 재진입 금지.",
  "orig_verdict": "관찰 지표(R1 판정은 관찰 후보 그대로)",
  "dismiss_class": "stats",
  "dismiss_reason": "가짜 전제 탐색 폭 보정 불통과, 봉 시각과 밤중 손절·지연에 민감. 사용자용 Pine은 관찰용으로 유지.",
  "raw_evidence": {
   "window": "2026년~12/7 완료 거래, 0% 23시간 Pine 대조",
   "trades": 172,
   "cum": 3.5316,
   "mean": 0.0100321,
   "win": 0.604651,
   "mdd": -0.310348,
   "q4": 1.94,
   "source": "report.md:93; results/verify5_reimpl.json worlds.24h.stats; regime/verify2_indep_report.json R1",
   "h2_cum": 2.52,
   "q4_mdd": -0.149,
   "q4_metric": "cum"
  },
  "data_available": "red_run_short_20261207 24시간 Alpaca 5분봉 캐시 및 code/live_check.py, SIP·BOATS",
  "kst_executable": "진입 KST 08~24시, 목표·손절 예약 가능. 야간 손절·다음 날 LOC는 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "충분한 수익과 거래, Pine 있음. 172건의 청산 중 1건 LOC였고 야간 스탑 재현이 중요.",
  "found_in": "d1"
 },
 {
  "id": "soxs-u4-red-run",
  "date": "2026-12-07",
  "folder": "data/derived/analysis/red_run_short_20261207",
  "report": "data/derived/analysis/red_run_short_20261207/h2/report.md",
  "instrument": "SOXL 신호·SOXS 매수",
  "timeframe": "40분 신호·5분 체결",
  "rule": "SOXL 24시간 40분봉에서 종가<시가인 음봉이 처음 4개 연속 확정되면 다음 SOXS 5분봉 가능 시가에 매수. KST 진입창, 같은 미국 정규 세션 종가 C0, 한 포지션만 유지.",
  "orig_verdict": "기각",
  "dismiss_class": "stats",
  "dismiss_reason": "3억 이상 격자 탐색의 전방·다중검정 관문 기각.",
  "raw_evidence": {
   "window": "2026-07-01~12-04",
   "trades": 61,
   "cum": 1.7822893630695078,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.5664934708143272,
   "source": "h2/verify3_repro.json:U4.h2,s2",
   "q4_metric": "cum",
   "q4_trades": 25,
   "jul_sep_cum": 0.7761257323486712,
   "as_reported_spread": true
  },
  "data_available": "red_run_short_20261207 24시간 Alpaca 5분봉 캐시 및 code/live_check.py, SIP·BOATS",
  "kst_executable": "정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "하반기와 Q4 원수익 및 표본은 크지만 LOC 자격과 재현 체결을 확인해야 한다.",
  "found_in": "d1"
 },
 {
  "id": "soxs-j1-ema-flip",
  "date": "2026-12-07",
  "folder": "data/derived/analysis/red_run_short_20261207",
  "report": "data/derived/analysis/red_run_short_20261207/h2/report.md",
  "instrument": "SOXX 신호·SOXS 매수",
  "timeframe": "30분 신호·5분 체결",
  "rule": "24시간 SOXX에서 전 30분봉이 음봉이고 진행 중 두 번째 음봉이 전봉 저가를 이탈. 신호시점에 EMA60 기울기가 최근 6봉 안에 양→음 전환(EMA60의 3봉 차가 현재 음수, 직전 최대 6봉 중 양수)한 플래그 필요. KST 가능 다음 5분 시가에 SOXS 매수, +8% 지정가 또는 두 번째 뒤 정규장 종가(C2), 고정 손절 없음.",
  "orig_verdict": "기각",
  "dismiss_class": "stats",
  "dismiss_reason": "상반기 16건 −5.6%, 사후 격자 및 하반기 선택 표본이 얇음.",
  "raw_evidence": {
   "window": "2026-07-01~12-04",
   "trades": 22,
   "cum": 2.9123597000509167,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.8131332200396191,
   "source": "h2/verify3_repro.json:J1.h2,s2; code/bear25.py:97; code/atoms_ma.py:91–100",
   "q4_metric": "cum",
   "as_reported_spread": true,
   "q4_trades": 11,
   "jul_sep_cum": 1.1577894314712451
  },
  "data_available": "red_run_short_20261207 24시간 Alpaca 5분봉 캐시 및 code/live_check.py, SIP·BOATS",
  "kst_executable": "정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "확인 창이 양수이지만 5분 진행봉·종가 체결 확인이 필요.",
  "found_in": "d1"
 },
 {
  "id": "soxs-ema60flip-four-red",
  "date": "2026-12-07",
  "folder": "data/derived/analysis/red_run_short_20261207",
  "report": "data/derived/analysis/red_run_short_20261207/report.md",
  "instrument": "SOXL 신호·SOXS 매수",
  "timeframe": "40분 신호·5분 체결",
  "rule": "24시간 SOXL 40분봉 종가<시가 4개 연속 확정의 첫 신호. EMA60 기울기의 최근 6봉 양→음 전환(EMA60의 3봉 차가 현재 음수, 직전 최대 6봉 중 양수) 필터, 다음 SOXS 5분 시가에 1포지션 매수, 해당 정규장 종가 C0.",
  "orig_verdict": "기각(관찰 지표)",
  "dismiss_class": "stats",
  "dismiss_reason": "사후 4.69억 격자 후보. 시간창 없는 자유 체결 수익이다.",
  "raw_evidence": {
   "window": "2026 전체 시험창",
   "trades": 43,
   "cum": 1.457,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": null,
   "source": "report.md; results/report_tables.json; code/bear25.py:101",
   "h2": 1.101,
   "sep_dec": 0.553,
   "as_reported_spread": true
  },
  "data_available": "red_run_short_20261207 24시간 Alpaca 5분봉 캐시 및 code/live_check.py, SIP·BOATS",
  "kst_executable": "자유 진입 규칙의 일부와 C0는 08~24시 밖. 시간창 재시험 필요.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "전체와 하반기 수익은 크지만 KST 제약이 원시험과 다르다.",
  "found_in": "d1"
 },
 {
  "id": "soxs-ema-deadcross-four",
  "date": "2026-12-07",
  "folder": "data/derived/analysis/red_run_short_20261207",
  "report": "data/derived/analysis/red_run_short_20261207/report.md",
  "instrument": "SOXL 신호·SOXS 매수",
  "timeframe": "40분 신호·5분 체결",
  "rule": "24시간 SOXL 40분 음봉 3개 마감 후 4번째 진행봉이 직전 저가를 하향 돌파하고 EMA20이 EMA60을 지난 20봉 안에 아래로 돌파한 경우. 다음 SOXS 5분 시가 매수, 같은 미국 정규장 종가 C0.",
  "orig_verdict": "기각(관찰 지표)",
  "dismiss_class": "stats",
  "dismiss_reason": "다수 사후 조합 중 하나이고 시간 제약 전 수익이다.",
  "raw_evidence": {
   "window": "2026 전체 시험창",
   "trades": 42,
   "cum": 1.996,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": null,
   "source": "report.md; results/report_tables.json; code/bear25.py:102",
   "h2": 1.827,
   "sep_dec": 1.1,
   "as_reported_spread": true
  },
  "data_available": "red_run_short_20261207 24시간 Alpaca 5분봉 캐시 및 code/live_check.py, SIP·BOATS",
  "kst_executable": "자유 진입의 일부와 C0는 08~24시 밖. 시간창 재시험 필요.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "연간과 후반기 수익은 크지만 원시험을 그대로 주문하기 어렵다.",
  "found_in": "d1"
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_soxs_red_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
