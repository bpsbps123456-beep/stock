# 원래 수익 재발굴 — 단계 2 재시험 (p2_kospi: 코스피 외국인·기관 수급 전환 → KODEX 코스피 226490)

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (3개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "kospi-foreign-switch",
  "date": "2026-12-04",
  "folder": "data/derived/analysis/kospi_investor_flow_20261204",
  "report": "data/derived/analysis/kospi_investor_flow_20261204/report.md",
  "instrument": "KOSPI 수급·KODEX 코스피 226490",
  "timeframe": "일봉",
  "rule": "완료된 KOSPI 외국인 당일 순매수 양수면 다음 거래일 226490 시가 매수/보유, 음수면 다음 시가 전량 청산하고 현금. 0은 유지. 한 자리, 분배금 배당락일 시가 재투자.",
  "orig_verdict": "연구 기록 · [전환 관찰](desk_system.md#18-코스피-외국인-순매수-전환-관찰-2026-12-04)",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "최근 구간 8개 전환 표본과 국면 의존성 때문에 관찰로 남음. 운영 탭은 수급 관찰만 제공.",
  "raw_evidence": {
   "window": "2026-07-01~12-03 하반기",
   "trades": 16,
   "cum": 0.25938727,
   "mean": null,
   "win": null,
   "mdd": -0.10803712,
   "q4": null,
   "source": "results/position_summary.csv:43; report.md:39–51",
   "full_cum": 0.62029842,
   "full_entries": 34,
   "last63": 0.18124915,
   "last63_entries": 8,
   "cost": 0
  },
  "data_available": "results/daily.csv 및 KRX/Npay 투자자 지수 수급, 226490 Yahoo 조정 일봉·운용사 분배금",
  "kst_executable": "거래 신호 장 마감 후 확인하고 다음 KRX 09:00 시가로 양쪽 주문.",
  "tradingview_feasible": false,
  "priority": "A",
  "priority_reason": "연간 34·H2 16진입, 최신 63일도 +18.12%. 국내 개장 시가 실행 가능.",
  "found_in": "d1"
 },
 {
  "id": "kospi-dual-flow-switch",
  "date": "2026-12-04",
  "folder": "data/derived/analysis/kospi_investor_flow_20261204",
  "report": "data/derived/analysis/kospi_investor_flow_20261204/report.md",
  "instrument": "KOSPI 외국인·기관 수급·226490",
  "timeframe": "일봉",
  "rule": "KOSPI 일별 외국인·기관 완료 수급이 둘 다 양수면 다음 226490 시가 매수/보유, 둘 다 음수면 다음 시가 전량 청산. 혼조·0은 기존 상태 유지. ETF 세전 분배금 배당락 시가 재투자.",
  "orig_verdict": "연구 기록 · [전환 관찰](desk_system.md#18-코스피-외국인-순매수-전환-관찰-2026-12-04)",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "최근 플러스가 11/24 이후에 집중, 전방 신규 거래가 적다.",
  "raw_evidence": {
   "window": "2026 전체~12-03, H2 12건",
   "trades": 23,
   "cum": 0.60833233,
   "mean": null,
   "win": null,
   "mdd": -0.23894192,
   "q4": null,
   "source": "results/position_summary.csv:34,44,49; report.md:41–51",
   "h2": 0.04099252,
   "h2_entries": 12,
   "last63": 0.15188382,
   "cost": 0
  },
  "data_available": "results/daily.csv, KRX/Npay 수급 및 226490 일봉·분배금",
  "kst_executable": "다음 KRX 09:00 시가에 매수·매도.",
  "tradingview_feasible": false,
  "priority": "B",
  "priority_reason": "연간 플러스이나 11/24 절단 최근 +0.70%, H2 +4.10%.",
  "found_in": "d1"
 },
 {
  "id": "kospi-dd8-foreign-switch",
  "date": "2026-12-04",
  "folder": "data/derived/analysis/kospi_investor_flow_20261204",
  "report": "data/derived/analysis/kospi_investor_flow_20261204/report.md",
  "instrument": "KOSPI 외국인 수급·226490",
  "timeframe": "일봉",
  "rule": "KOSPI가 20일 고점에서 8% 이상 하락 상태이고 외국인 순매수일 때만 다음 226490 시가 신규 매수. 보유 중 외국인 순매도 다음 시가 청산, 그 전에는 보유. 세전 분배금 재투자.",
  "orig_verdict": "연구 기록 · [전환 관찰](desk_system.md#18-코스피-외국인-순매수-전환-관찰-2026-12-04)",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "하반기 12진입, 장세 전환 횟수와 최신 구간 표본이 작아 관찰.",
  "raw_evidence": {
   "window": "2026 전체~12-03, H2 12건",
   "trades": 15,
   "cum": 0.15788482,
   "mean": null,
   "win": null,
   "mdd": -0.12453746,
   "q4": null,
   "source": "results/position_summary.csv:35,45,50; report.md:39–51",
   "h2": 0.1696269,
   "h2_entries": 12,
   "last63": 0.0897234,
   "cost": 0
  },
  "data_available": "results/daily.csv, KRX/Npay 수급 및 226490 일봉·분배금",
  "kst_executable": "다음 KRX 09:00 시가 진입·청산.",
  "tradingview_feasible": false,
  "priority": "B",
  "priority_reason": "H2 +16.96%, 최근 63일 +8.97%, 거래 15회는 연간에서만 충족.",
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_kospi_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
