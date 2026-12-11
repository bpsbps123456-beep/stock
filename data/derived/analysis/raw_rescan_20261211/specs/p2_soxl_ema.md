# 원래 수익 재발굴 — 단계 2 재시험 (p2_soxl_ema: SOXL·SOXX 이평선 닿음·추세(40분·일봉·5분))

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (5개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "soxl-rth40-ema100-touch",
  "date": "2026-11-22",
  "folder": "data/derived/analysis/exit40_20261122",
  "report": "data/derived/analysis/exit40_20261122/report.md",
  "instrument": "SOXL",
  "timeframe": "정규장 40분·1분 손절",
  "rule": "9종목 RTH 40분 EMA100. 직전 마지막 봉의 EMA를 당일 고정해 저가 접촉 시 손절, 직전 마지막 종가가 선 위면 다음 RTH 시가 재진입.",
  "orig_verdict": "관찰용 지표(기본값 느린 선으로 되돌림)",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "SOXL +296.8% 비용10bp, 한국 실행 8/20~11/20 +17.83%, 10/15~11/20 +0.41%. 9종목 중앙 최근 −3.7%, MU −21.0%. 대피 기능을 경고 표시에만 사용.",
  "raw_evidence": {
   "window": "2026-01-02~11-20, 원연구 편도 10bp",
   "trades": null,
   "cum": 2.9676,
   "mean": null,
   "win": null,
   "mdd": -0.4462,
   "q4": null,
   "source": "data/derived/analysis/exit40_20261122/results/grid40.csv#sym=SOXL,i=113,Y26,Q,CONF, data/derived/analysis/mu_40m_market_exit_20261122/report.md"
  },
  "data_available": "SOXL Alpaca SIP 1분봉, exit40/code/grid40.py, 교차 연구 KST 모형",
  "kst_executable": "다음 정규장 시가 22:30/23:30 KST. 손절선 전날 확정, 수면 중 미리 건 손절만 인정.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "56 상태 전환, 8/20 이후 +17.83%와 10/15 이후 +0.41%. 9종목 중앙 손실을 이유로 트레이딩 신호에서 제외됨.",
  "index_line": 90,
  "found_in": "d2"
 },
 {
  "id": "soxx-rth40-ema100-touch",
  "date": "2026-11-23",
  "folder": "data/derived/analysis/exit_broad_20261123",
  "report": "data/derived/analysis/exit_broad_20261123/report.md",
  "instrument": "SOXX",
  "timeframe": "정규장 40분·1분 손절",
  "rule": "SOXX 정규장 40분봉 EMA100의 전날 마지막 완성값을 당일 고정한다. 전일 마지막 40분봉 종가가 EMA 위면 다음 정규장 시가 진입하고, 보유 중 당일 가격이 정적 하단선에 닿으면 손절한다. 갭 통과는 시가로 체결한다.",
  "orig_verdict": "연구 기록(지표 기본값 유지)",
  "dismiss_class": "regime",
  "dismiss_reason": "기본 SOXX 2026 +47.79%, MDD −18.56%, 8/20~11/20 −2.34%. SOXX 비운영 40분 EMA100 +63.13%, 뒤 3개월 +4.34%, 50 상태 전환. 129개 기본 중앙 최근 −7.9%.",
  "raw_evidence": {
   "window": "2026-01-02~11-20, 편도 10bp",
   "trades": null,
   "cum": 0.63130625,
   "mean": null,
   "win": null,
   "mdd": -0.15163309,
   "q4": null,
   "source": "data/derived/analysis/exit_broad_20261123/results/broad_per_symbol.csv:1393#Y26,Q,CONF"
  },
  "data_available": "SIP 분할 조정 1분봉, exit40 원진입 및 이 연구 광역 결과",
  "kst_executable": "전일 확정 40분선으로 개장 전 손절을 걸고, 다음 RTH 시가 22:30/23:30 KST에 진입.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "상태 전환 50회와 연중 +63.13%, 8/20 이후 +4.34%. 10/15~11/20 단독 확인은 −1.79%. 40분 경고만 남은 기본 지표와 다른 거래.",
  "index_line": 89,
  "found_in": "d2"
 },
 {
  "id": "soxl-ema3-15-touch",
  "date": "2026-11-20",
  "folder": "data/derived/analysis/soxl_escape_20261120/lines",
  "report": "data/derived/analysis/soxl_escape_20261120/lines/report.md",
  "instrument": "SOXL",
  "timeframe": "정규장 일봉·1분 손절",
  "rule": "SOXL 정규장 일봉 종가가 EMA3·15의 위쪽 선보다 높으면 다음 정규장 시가 진입한다. 보유 중 전날 두 EMA의 낮은 쪽 확정값에 정규장 가격이 닿으면 손절한다. 갭이 경계를 건너면 첫 시가, 신규 체결과 청산 순서는 원 엔진과 동일하게 처리한다.",
  "orig_verdict": "관찰용 지표",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "일봉 +265.9%, 8/20~11/19 +20.17%, EQ MDD −40.88%, 77 전환은 Pine 패리티 수. 5분 깨어 있는 시간 선정 +199.5%, 10/15~11/19 −9.8%. 9종목 확인에서 두 선 모두 강등.",
  "raw_evidence": {
   "window": "2026-01-02~11-19, 원연구 편도 10bp",
   "trades": null,
   "cum": 2.659,
   "mean": null,
   "win": null,
   "mdd": -0.4088,
   "q4": null,
   "source": "data/derived/analysis/soxl_escape_20261120/lines/results/responsive.json#ranking.0, data/derived/analysis/soxl_escape_20261120/lines/report.md:30-38, data/derived/analysis/exit_broad_20261123/results/broad_per_symbol.csv:1535"
  },
  "data_available": "기존 SIP 1분봉, code/fetch.py·responsive.py 및 responsive.json",
  "kst_executable": "확정 종가 다음 진입은 22:30/23:30 KST. 전일 하단선을 개장 전에 손절, 장중 신규 수동 주문 가정 없음.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "2026 +265.9%, 최근 8/20~11/19 +20.17%. 별도 광역 교차에서 36 상태 전환으로도 15왕복 이상 가능. 원 77개는 Pine 전환으로 거래 수가 아님.",
  "index_line": 88,
  "found_in": "d2"
 },
 {
  "id": "soxl-ema10-20-close",
  "date": "2026-11-20",
  "folder": "data/derived/analysis/soxl_escape_20261120",
  "report": "data/derived/analysis/soxl_escape_20261120/lines/report.md",
  "instrument": "SOXL LONG ↔ 현금",
  "timeframe": "일봉",
  "rule": "정규 일봉 종가가 EMA10·EMA20 중 낮은 선보다 낮으면 다음 정규장 시가 SOXL 청산. 높은 선 위에서 닫히면 다음 시가 SOXL 매수. 두 선 사이 기존 상태 유지.",
  "orig_verdict": "관찰 지표 기본값",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "후속 지표에 관찰용으로 유지. 2026 대피 11회 중 6회 헛대피, 7월·10월 두 번이 성과 대부분.",
  "raw_evidence": {
   "window": "2026-08-20~11-19",
   "trades": null,
   "cum": 0.144,
   "mean": null,
   "win": null,
   "mdd": -0.194,
   "q4": null,
   "source": "data/derived/analysis/soxl_escape_20261120/lines/report.md:29–48, 느린 선 고정"
  },
  "data_available": "기존 분봉 캐시와 data/derived/analysis/alpaca_sip/fetch_alpaca.py로 SOXL/SOXS 분봉 재구성. lines/code/engine.py 정규장 일봉.",
  "kst_executable": "전일 종가 신호, 다음 정규장 시가 KST 22:30/23:30으로 진입과 청산 가능. 경고 터치는 전날 선으로 주간 지정 손절 가능, 새벽 직접 대응 불가.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "8/20 이후 +14.4%, 시가 체결 가능하지만 연간 청산 11회.",
  "notes": "편도 0.1% 비용. 연 +230.6%, MDD −43.0%. 10/15~11/19 현금 0%; 10/1부터 원장 수익은 따로 확인하지 못함. 11/22 후속 재검증 후에도 관찰 지표 기본값으로 남았다.",
  "found_in": "d3"
 },
 {
  "id": "soxl-ext5-ema200-band2",
  "date": "2026-11-20",
  "folder": "data/derived/analysis/soxl_escape_20261120/lines",
  "report": "data/derived/analysis/soxl_escape_20261120/lines/report.md",
  "instrument": "SOXL",
  "timeframe": "연장 포함 5분 신호·다음 1분",
  "rule": "SOXL 연장 포함 5분봉 종가가 EMA200의 0.98배 미만이면 대피, 1.02배 초과면 재매수, 중간은 보유 상태를 유지한다. 다음 1분 시가에 체결하고 표에 쓴 KST 변형은 뉴욕 07시 이후 및 한국 08~24시에 체결할 수 있는 시간만 쓴다.",
  "orig_verdict": "관찰용 지표",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "일봉 +265.9%, 8/20~11/19 +20.17%, EQ MDD −40.88%, 77 전환은 Pine 패리티 수. 5분 깨어 있는 시간 선정 +199.5%, 10/15~11/19 −9.8%. 9종목 확인에서 두 선 모두 강등.",
  "raw_evidence": {
   "window": "2026-01-02~10-14, 자료 중 한국 시간 제한 성적; 10/15~11/19 −9.8%",
   "trades": null,
   "cum": 1.995,
   "mean": null,
   "win": null,
   "mdd": -0.515,
   "q4": null,
   "source": "data/derived/analysis/soxl_escape_20261120/lines/results/fast_check.json#variants, data/derived/analysis/soxl_escape_20261120/lines/report.md:13-21"
  },
  "data_available": "SOXL Alpaca SIP 연장 1분봉 및 code/fetch.py로 재수집",
  "kst_executable": "07:00 ET 이후·08~24 KST 체결 가능 시간에만 실행. 정규장으로 미룬 성적은 별도.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "선정 구간은 큰 이익, 후반 절대손실. 제한 없는 168회 상태 전환을 제한 버전 거래 수로 옮기지 않음.",
  "index_line": 88,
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_soxl_ema_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
