# 원래 수익 재발굴 — 단계 2 재시험 (p2_soxs_day: SOXS 시가 전 날 고르기(시가 매수 → 종가))

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (3개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "soxs-prev-sma5-open",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_breakout_accel_20261211",
  "report": "data/derived/analysis/soxs_breakout_accel_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "일봉·1분",
  "rule": "전 정규장 종가가 그날을 포함한 직전 5개 정규장 종가 단순평균 위이면 당일 정규장 시가 매수, 그날 정규장 종가 매도.",
  "orig_verdict": "연구 기록(가속 선 못 찾음)",
  "dismiss_class": "regime",
  "dismiss_reason": "같은 주 안 부호 뒤집기 p 0.82, 오름이 이어진 기간에 몰림.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 58,
   "cum": 2.553602,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 1.292466,
   "source": "BRIEF.md:58–71; results/main.json part2.rules sma5_above",
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/m1_SOXS.parquet, 같은 폴더 inputs_manifest.json 및 code/fetch.py",
  "kst_executable": "미국 다음 정규장 개장 22:30/23:30 KST에 체결 가능. 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "충분한 거래와 양의 원래 수익. 정확한 종가 청산에는 확인되지 않은 LOC가 필요.",
  "found_in": "d1"
 },
 {
  "id": "soxs-prev3-intraday-up",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_breakout_accel_20261211",
  "report": "data/derived/analysis/soxs_breakout_accel_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "일봉·1분",
  "rule": "직전 3개 정규장일 시가→종가 단순수익률 합이 양수이면 당일 정규장 시가 매수, 그날 정규장 종가 매도.",
  "orig_verdict": "연구 기록(가속 선 못 찾음)",
  "dismiss_class": "stats",
  "dismiss_reason": "20개 보정 후 p 0.50.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 61,
   "cum": 0.9805,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.4471,
   "source": "BRIEF.md:58–71; results/main.json part2.rules prev3_up",
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/m1_SOXS.parquet, 같은 폴더 inputs_manifest.json 및 code/fetch.py",
  "kst_executable": "미국 다음 정규장 개장 22:30/23:30 KST에 체결 가능. 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "충분한 거래와 양의 원래 수익. 정확한 종가 청산에는 확인되지 않은 LOC가 필요.",
  "found_in": "d1"
 },
 {
  "id": "soxs-premarket-negative-gap",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_breakout_accel_20261211",
  "report": "data/derived/analysis/soxs_breakout_accel_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "일봉·1분",
  "rule": "09:29 ET 프리장 마지막 1분 종가가 전 정규장 종가 아래(갭 < 0%)이면 당일 정규장 시가 매수, 그날 정규장 종가 매도.",
  "orig_verdict": "연구 기록(가속 선 못 찾음)",
  "dismiss_class": "regime",
  "dismiss_reason": "7~9월 1위였으나 10~12월 매일 시가→종가 보유 +51.8%에 못 미침.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 54,
   "cum": 0.934974,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.0685531,
   "source": "BRIEF.md:58–71; results/main.json part2.rules gap_dn0",
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/m1_SOXS.parquet, 같은 폴더 inputs_manifest.json 및 code/fetch.py",
  "kst_executable": "미국 다음 정규장 개장 22:30/23:30 KST에 체결 가능. 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "충분한 거래와 양의 원래 수익. 정확한 종가 청산에는 확인되지 않은 LOC가 필요.",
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_soxs_day_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
