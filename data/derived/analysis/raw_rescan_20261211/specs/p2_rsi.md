# 원래 수익 재발굴 — 단계 2 재시험 (p2_rsi: SOXL·SOXS RSI 과열 되돌림·급락 반등(1·5분))

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (4개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "soxl-day-rsi80-rebound",
  "date": "2026-12-04",
  "folder": "data/derived/analysis/rsi80_resilience_20261204",
  "report": "data/derived/analysis/rsi80_resilience_20261204/report.md",
  "instrument": "SOXL",
  "timeframe": "1분",
  "rule": "24시간 SOXL Wilder RSI14, ET 20:00~04:00에서 RSI<80→≥80 횟수가 직전 20거래일 동시간대 중앙값을 초과한 날. 04:00 ET~KST 23:45의 해당 창 누적 최고 1분 종가 대비 최초 −3% 종가 후 2분 이내 다음 1분 시가에 SOXL 매수. KST 23:55 이후 2분 내 첫 1분 시가 청산.",
  "orig_verdict": "기각(통과 0/21)",
  "dismiss_class": "stats",
  "dismiss_reason": "63건 거래 편차 5.45%, t 0.57, 같은 급락일 무작위 표지 대비 구별 안 됨.",
  "raw_evidence": {
   "window": "2026-07-01~12-02",
   "trades": 37,
   "cum": 0.3305178237678599,
   "mean": 0.00907310231853437,
   "win": 0.6216216216216216,
   "mdd": -0.18725570838986605,
   "q4": 0.11056426476248338,
   "source": "results/trades_1분봉_데이장.csv:label=1, soxl 무비용 실거래 모형 원장 집계; results/long_leg_close.json:0.03|kst2355",
   "q4_metric": "cum",
   "q4_trades": 19,
   "confirm_mean": 0.00664803745,
   "cost_round_trip": 0,
   "q4_mean": 0.007280943797782512,
   "full_trades": 63,
   "full_mean": 0.004946967015274916,
   "full_cum": 0.24473403914106306,
   "q4_net_mean_at_10bp": 0.0062809438
  },
  "data_available": "Alpaca SIP/BOATS 분할조정 SOXL 1분(2025-12-15 준비), PREREG 및 코드",
  "kst_executable": "프리 시작 KST 17/18시, 청산 23:55~23:57. 원시험 그대로 주문창에 들어온다.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "H2 37건 복리 +33.05%, 최근 19건 복리 +11.06%, KST 내 체결 가능한 한 자리 규칙.",
  "found_in": "d1"
 },
 {
  "id": "sox-rsi70-fade-1m",
  "date": "2026-10-29",
  "folder": "data/derived/analysis/soxl_rsi_fade",
  "report": "data/derived/analysis/soxl_rsi_fade/report.md",
  "instrument": "SOXL·SOXS 각각 상대 역ETF",
  "timeframe": "1분",
  "rule": "SOXL·SOXS 정규장 RSI14가 70 아래에서 위로 올라온 09:30~10:29 ET 신호. 봉 닫힌 뒤 1분을 더 기다린 시가(09:30 신호→09:32)에 반대 ETF 매수, +1% 지정가 또는 30분째 종가 청산. 하루 같은 방향 연속 신호는 원 연구 겹침 처리.",
  "orig_verdict": "채택 안 함",
  "dismiss_class": "regime",
  "dismiss_reason": "같은 분 무작위 수익과 차이가 작고, 진입 지연 및 호가 민감도가 높았다.",
  "raw_evidence": {
   "window": "2026-10-02~10-29",
   "trades": 30,
   "cum": null,
   "mean": 0.00234,
   "win": 0.7,
   "mdd": null,
   "q4": null,
   "source": "data/derived/analysis/soxl_rsi_fade/results/events_a.csv:pnl_pct (편도 $0.01)"
  },
  "data_available": "기존 종목 분봉 캐시 또는 data/derived/analysis/alpaca_sip/fetch_alpaca.py의 Alpaca SIP 1분봉으로 재구성. 과거 yfinance 1분 원장 events_a.csv·events_b.csv 보존.",
  "kst_executable": "여름 30분 시간청산 대체로 가능, 겨울에는 대부분 24:00 KST를 넘는다. +1% 지정가는 미리 걸 수 있음.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "10월 30건이지만 겨울 시간청산이 어렵다.",
  "notes": "임의 누적에 동시 보유가 들어갈 수 있어 cum과 q4를 비움. T1F 창 첫 돌파만 22건 +0.12%, T1 09:30 첫 봉 +0.17%, 이후 +0.31% 사후 소표본.",
  "found_in": "d3"
 },
 {
  "id": "sox-rsi70-fade-5m",
  "date": "2026-10-29",
  "folder": "data/derived/analysis/soxl_rsi_fade",
  "report": "data/derived/analysis/soxl_rsi_fade/report.md",
  "instrument": "SOXL·SOXS 각각 상대 역ETF",
  "timeframe": "5분",
  "rule": "정규장 5분 RSI14 70 상향 교차가 09:30~10:25 ET이면 다음 5분봉 시가에 반대 ETF 매수. +1% 도달 또는 6봉째 종가 청산.",
  "orig_verdict": "채택 안 함",
  "dismiss_class": "regime",
  "dismiss_reason": "앞·뒤 모두 원래 수익 양수이나 다수가 개장 갭 첫 봉이고 통계 관문을 넘지 못했다.",
  "raw_evidence": {
   "window": "2026-09-30~10-28",
   "trades": 21,
   "cum": null,
   "mean": 0.0031,
   "win": null,
   "mdd": null,
   "q4": null,
   "source": "data/derived/analysis/soxl_rsi_fade/results/aux5m_events.csv:5분 보조 원거래, report.md 67–75"
  },
  "data_available": "기존 종목 분봉 캐시 또는 data/derived/analysis/alpaca_sip/fetch_alpaca.py의 Alpaca SIP 1분봉으로 재구성. 5분으로 재집계, aux5m_events.csv.",
  "kst_executable": "여름 ET 11:00까지 가능, 겨울 10:00 이후 시간청산 불가.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "뒤 21건 +0.31%지만 겨울 시간청산 불가.",
  "notes": "8/31~9/29 23건 평균 +0.10%. 원본 편도 $0.01.",
  "found_in": "d3"
 },
 {
  "id": "soxl-soxs-rsi70-fade",
  "date": "2026-10-29",
  "folder": "data/derived/analysis/soxl_rsi_fade",
  "report": "data/derived/analysis/soxl_rsi_fade/report.md",
  "instrument": "SOXL·SOXS 반대 매수",
  "timeframe": "정규장 1분",
  "rule": "SOXL/SOXS 정규장 1분 RSI14 70 상향 교차 때 반대 ETF, 신호 종료 1분 뒤 시가, +1% 지정가 또는 30분 시간 청산.",
  "orig_verdict": "기각",
  "dismiss_class": "stats",
  "dismiss_reason": "9/30~10/28 30행 평균 +0.233643% 편도 $0.01, 목표 20/30, 군집 95% 구간 −0.173~+0.631%, 같은 분 무작위 0.657.",
  "raw_evidence": {
   "window": "2026-10-02~10-28 실제 신호일, 편도 $0.01",
   "trades": 30,
   "cum": null,
   "mean": 0.00233643,
   "win": 0.7,
   "mdd": null,
   "q4": 0.00233643,
   "source": "data/derived/analysis/soxl_rsi_fade/results/events_a.csv#pnl_pct, results/stats.json#criteria.c1_detail"
  },
  "data_available": "Alpaca SIP 1분봉 및 code/impl_a.py, 거래 원장 보존",
  "kst_executable": "서머타임 22:32~24:00 KST 가능. 표준시에는 목표 미도달 뒤 30분 시장 청산이 자정 이후.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "거래당 이익 확인, 겹치는 30행과 겨울 시간 청산 제약. q4는 거래당 평균.",
  "index_line": 78,
  "found_in": "d2"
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_rsi_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
