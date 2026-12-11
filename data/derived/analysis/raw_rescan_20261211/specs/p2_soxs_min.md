# 원래 수익 재발굴 — 단계 2 재시험 (p2_soxs_min: SOXS 1·2·3분봉 패턴)

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (7개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "soxs-three-red-kst-close",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_minute_run_20261211",
  "report": "data/derived/analysis/soxs_minute_run_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "1분",
  "rule": "SOXS 1분 정확히 세 번째 연속 음봉 뒤 다음 1분 시가 매수. KST 08~24시 진입, +3% 지정가 또는 한국 자정 마지막 실행 봉에 청산, 손절 없음. 한 자리.",
  "orig_verdict": "기각(사후 단서 1계열, 종이 기록 없음)",
  "dismiss_class": "regime",
  "dismiss_reason": "하반기 수익을 2026 상반기 반대 장세에서 잃었고, 같은 시간 대조보다 뚜렷하지 않음.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 330,
   "cum": 0.673,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.159,
   "source": "report.md:11,51–62; results/key_rules.csv U1; verify/reimpl_trades_U1.csv",
   "year_cum": -0.488,
   "year_trades": 592,
   "q4_trades": 149,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/ 1분봉, code/fetch.py 및 inputs_manifest.json",
  "kst_executable": "진입과 시간 청산 모두 KST 08~24시 규칙, 목표 지정가는 미리 걸 수 있음.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "하반기 330건 +67.3%, Q4 149건 +15.9%. 익절 주문 또는 KST 자정 종료. 연간은 −48.8%라 장세 위험이 있다.",
  "found_in": "d1"
 },
 {
  "id": "soxs-three-green-next-close",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_minute_run_20261211",
  "report": "data/derived/analysis/soxs_minute_run_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "2분 신호·1분 체결",
  "rule": "SOXS 24시간 2분봉 종가>시가가 첫 3연속 확인된 뒤 KST 주문창의 다음 1분 시가에 SOXS 매수. 1포지션, +3% 지정가·−3% 손절 또는 다음 미국 정규장 종가.",
  "orig_verdict": "기각(사후 단서 1계열, 종이 기록 없음)",
  "dismiss_class": "regime",
  "dismiss_reason": "연간 −49.3%, H2 수익은 반도체 하락 장세에 집중. 야간 손절·C1 체결 가정.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 642,
   "cum": 0.629,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.729,
   "source": "results/key_rules.csv:U2; report.md:9–12,51–62",
   "q4_trades": 312,
   "full_trades": 1143,
   "full_cum": -0.493,
   "cost": 0,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/ 1분봉, code/fetch.py 및 inputs_manifest.json",
  "kst_executable": "KST 진입, 야간 손절과 다음 정규장 LOC 확인 필요.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "H2와 최근 312건 누적 플러스지만 연간 음수 및 KST 밖 청산 가능성.",
  "found_in": "d1"
 },
 {
  "id": "soxs-open-reclaim",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_breakout_accel_20261211",
  "report": "data/derived/analysis/soxs_breakout_accel_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "1분",
  "rule": "정규장 SOXS 1분 저가가 그 시점까지의 정규장 고가 대비 5% 이상 하락한 뒤, 1분 종가가 시가선 아래에서 처음 위로 올라설 때 다음 1분 시가 매수. 하루 한 번, 당일 종가 경매 청산.",
  "orig_verdict": "연구 기록(가속 선 못 찾음)",
  "dismiss_class": "regime",
  "dismiss_reason": "같은 분 대조보다 10~12월 0.49%p 낮고 실제 시가선과 인접 가짜선 사이 계단이 없었음.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 37,
   "cum": null,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.0807718,
   "source": "report.md:82–85,122–125; results/main.json trading.fwd",
   "july_sep_cum": 0.8020358,
   "q4_trades": 20,
   "q4_mean": 0.00662829,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/m1_SOXS.parquet, 같은 폴더 inputs_manifest.json 및 code/fetch.py",
  "kst_executable": "신호 중앙 시각이 자정 경계나 그 이후. 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "두 구간 원래 수익 플러스. 자정 내 신호만 제한하면 표본과 수익이 달라짐.",
  "found_in": "d1"
 },
 {
  "id": "soxs-drop5-rebound4-bracket",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_rebound_accel_20261211",
  "report": "data/derived/analysis/soxs_rebound_accel_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "1분",
  "rule": "정규장 진행 고점 대비 1분 저가 −5%가 처음 발생하면 그 봉부터의 진행 최저가를 추적. 종가가 저점 대비 +4%에 처음 닫힌 다음 1분 시가 매수(하루 1회). +5% 목표/−3% 스탑, 미도달 시 당일 정규장 종가.",
  "orig_verdict": "연구 기록(문턱 못 찾음)",
  "dismiss_class": "regime",
  "dismiss_reason": "Q4 거래당 +0.55%와 같은 분 대조 +0.46%, p 0.92.",
  "raw_evidence": {
   "window": "2026-07-01~12-09",
   "trades": 58,
   "cum": null,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.160992,
   "source": "report.md:74–88,124–127; results/main.json wf.fwd_A_to_B",
   "july_sep_cum": 0.327114,
   "q4_trades": 31,
   "q4_mean": 0.00546904,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/m1_SOXS.parquet, 같은 폴더 inputs_manifest.json 및 code/fetch.py",
  "kst_executable": "반등 신호 대부분은 자정 뒤. 예약 지정가·손절 지원, 추적 매수 스탑 및 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "두 구간 플러스, 자정 제약과 작은 대조 차이.",
  "found_in": "d1"
 },
 {
  "id": "soxs-minute-b2",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_minute_run_20261211",
  "report": "data/derived/analysis/soxs_minute_run_20261211/report.md",
  "instrument": "SOXS (SOXX 필터)",
  "timeframe": "1·2·3분·일봉",
  "rule": "SOXS 3분 20봉 수익 −1% 이하가 방아쇠, 당시 1분 5봉 중 양봉 3개 이상 및 2분 20봉 수익 −1% 이하, 마지막 확인 SOXX 일봉 종가 < EMA20일 때 다음 실행 1분 시가 매수. +5% 목표, 손절 없음, 다음 정규장 종가까지.",
  "orig_verdict": "기각(사후 단서 1계열, 종이 기록 없음)",
  "dismiss_class": "regime",
  "dismiss_reason": "같은 시각 무작위 60백분위로 G4 탈락. 일봉 맥락 경계가 중요.",
  "raw_evidence": {
   "window": "2026-01-02~12-09",
   "trades": 62,
   "cum": 2.579,
   "mean": 0.0234,
   "win": null,
   "mdd": null,
   "q4": 0.615,
   "source": "report.md:41,84; results/key_rules.csv B2",
   "h2_cum": 3.244,
   "q4_trades": 28,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/ 1분봉, code/fetch.py 및 inputs_manifest.json",
  "kst_executable": "KST 08~24시 진입. 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "하반기 49건 +324.4%이나 동일 시간 대조와 청산 제약.",
  "found_in": "d1"
 },
 {
  "id": "soxs-minute-a100",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_minute_run_20261211",
  "report": "data/derived/analysis/soxs_minute_run_20261211/report.md",
  "instrument": "SOXS (SOXX 필터)",
  "timeframe": "1·2·3분·일봉",
  "rule": "SOXS 2분 정확히 두 번째 음봉 종료 및 당시 1분 음봉 2연속·3분 10봉 수익 +1% 이상, 확인된 SOXX 종가 ≥ EMA20이면 다음 실행 1분 시가에 SOXS 매수. KST 08~24시 진입. +1% 목표, 정지 손절 없음, 다음 정규장 종가 종료.",
  "orig_verdict": "기각(사후 단서 1계열, 종이 기록 없음)",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "사후 100건 최소 표본 점수로 8위가 통과했지만 종이 기록 없음.",
  "raw_evidence": {
   "window": "2026-01-02~12-09",
   "trades": 163,
   "cum": 2.41,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 0.068,
   "source": "report.md:94–105; results/sens_allpass.csv A100#8",
   "july_sep_cum": 0.245,
   "q4_trades": 19,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/ 1분봉, code/fetch.py 및 inputs_manifest.json",
  "kst_executable": "진입은 실행 시간 안. 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "2026·Q3·Q4 각각 플러스, Q4는 19건으로 최근 효과가 작음.",
  "found_in": "d1"
 },
 {
  "id": "soxs-minute-pullback-b50",
  "date": "2026-12-11",
  "folder": "data/derived/analysis/soxs_minute_run_20261211",
  "report": "data/derived/analysis/soxs_minute_run_20261211/report.md",
  "instrument": "SOXS",
  "timeframe": "1·2·3분",
  "rule": "SOXS 1분 정확히 2번째 연속 음봉 종료, 당시 완성된 2분봉 5봉 수익 +0.5% 이상 및 완성된 3분봉 5연속 양봉이면 다음 1분 시가 매수. KST 08~24시 진입. +2% 지정가, 손절 없음, 늦어도 다음 정규장 종가. 한 자리.",
  "orig_verdict": "기각(사후 단서 1계열, 종이 기록 없음)",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "사후 변경한 선택 점수의 계열. 앞 분기 쌍에서 반복되지 않고 같은 추세 분 보유와 결과 유사.",
  "raw_evidence": {
   "window": "2026-01-02~12-09",
   "trades": 170,
   "cum": 1.224,
   "mean": null,
   "win": null,
   "mdd": null,
   "q4": 2.073,
   "source": "report.md:18,99–105; results/sens_allpass.csv B50#3",
   "july_sep_cum": 1.832,
   "q4_trades": 66,
   "q4_metric": "cum"
  },
  "data_available": "soxs_minute_run_20261211/cache/ 1분봉, code/fetch.py 및 inputs_manifest.json",
  "kst_executable": "진입 가능. 목표 지정가 지원, 차선 정규장 종가 05:00~06:00 KST 청산은 LOC 가정. 이용 여부 미확인.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "Q4 66건, 호가 검증 +202.9%. 야간 청산과 상반기 −74.4% 제약.",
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_soxs_min_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
