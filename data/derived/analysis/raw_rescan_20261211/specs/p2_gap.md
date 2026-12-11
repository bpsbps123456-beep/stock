# 원래 수익 재발굴 — 단계 2 재시험 (p2_gap: SOXL·SOXS 프리장 갭 되돌림)

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (5개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "soxs-premarket-gap-fade",
  "date": "2026-10-30~11-05",
  "folder": "data/derived/analysis/sox_open_switch",
  "report": "data/derived/analysis/sox_open_switch/report8.md",
  "instrument": "SOXS, SOXL 신호",
  "timeframe": "연장 포함 1분",
  "rule": "SOXL 08:59 ET 1분봉 종가가 전일 RTH 종가 대비 +5% 이상이면 09:01 SOXS 매수, 09:59 전량 매도.",
  "orig_verdict": "기각(8차 관찰 후보)",
  "dismiss_class": "stats",
  "dismiss_reason": "2026/11/3까지 50회 +44.44%·평균 +0.87%; 7/1 이후 21회 +24.88%·+1.16%; 10/1 이후 4회 +4.22%. 실측 호가. 뒤쪽 평균의 구간이 0 포함.",
  "raw_evidence": {
   "window": "2026-07-01~11-03 실측 호가 ask→bid",
   "trades": 21,
   "cum": 0.24883282,
   "mean": 0.01158312,
   "win": 0.61904762,
   "mdd": -0.10541539,
   "q4": 0.04221039,
   "source": "data/derived/analysis/sox_open_switch/results/premarket_quote_trades.csv#strategy_id=g5_exit0959,quote_valid=True,quote_return_pct; report8.md:29-33"
  },
  "data_available": "기존 Alpaca SIP 1분봉·호가 원장, 해당 코드 또는 공용 Alpaca fetch 사용",
  "kst_executable": "서머타임 22:01~22:59 KST, 표준시 23:01~23:59 KST. 매일 한 번 시간 주문, 전 구간 깨어 있는 시간.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "실측 뒤 구간 21회와 양수 복리, 다만 10월 이후는 4회뿐. 원래 관측 전체 50회 +44.44%, MDD −12.27%.",
  "index_line": 79,
  "found_in": "d2"
 },
 {
  "id": "soxl-pre-gap3-soxs-0959",
  "date": "2026-11-05",
  "folder": "data/derived/analysis/sox_open_switch",
  "report": "data/derived/analysis/sox_open_switch/report8.md",
  "instrument": "SOXL 신호 → SOXS LONG",
  "timeframe": "1분",
  "rule": "SOXL 08:59 ET 1분봉 종가가 전일 정규장 마지막 1분 종가 대비 3% 이상이면 09:01 ET SOXS를 매수, 09:59 ET 전량 청산. 일 1회, 별도 손절·익절 없음.",
  "orig_verdict": "관찰 후보",
  "dismiss_class": "stats",
  "dismiss_reason": "월내 무작위보다 우월하다고 확인하기 어렵고 사전 주 기준보다 넓은 문턱이다.",
  "raw_evidence": {
   "window": "2026-07-01~11-03",
   "trades": 34,
   "cum": 0.62263,
   "mean": 0.01529,
   "win": 0.64706,
   "mdd": -0.13063,
   "q4": 0.19925,
   "source": "data/derived/analysis/sox_open_switch/results/premarket_quote_trades.csv:threshold_pct=3,exit_actual_et=09:59,exit_bar_close/entry_bar_close−1"
  },
  "data_available": "sox_open_switch/code/fetch.py·fetch_quotes.py와 Alpaca SIP SOXL/SOXS 1분봉 및 기존 실측 호가 원장.",
  "kst_executable": "09:01 ET 진입과 09:45/09:59 ET 청산이 여름 22시대·겨울 23시대. SOXS 진입은 프리장, 청산은 정규장.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "하반기 34건·+62.26% 비용 전, 10월 이후 +19.93%, 양쪽 수동 주문 가능.",
  "notes": "실측 매도호가 매수·매수호가 청산으로 하반기 +58.01%, 평균 +1.45%, 10월 이후 +19.55%.",
  "found_in": "d3"
 },
 {
  "id": "soxl-pre-gap5-soxs-0959",
  "date": "2026-11-05",
  "folder": "data/derived/analysis/sox_open_switch",
  "report": "data/derived/analysis/sox_open_switch/report8.md",
  "instrument": "SOXL 신호 → SOXS LONG",
  "timeframe": "1분",
  "rule": "SOXL 08:59 ET 1분봉 종가가 전일 정규장 마지막 1분 종가 대비 5% 이상이면 09:01 ET SOXS를 매수, 09:59 ET 전량 청산. 일 1회, 별도 손절·익절 없음.",
  "orig_verdict": "관찰 후보",
  "dismiss_class": "stats",
  "dismiss_reason": "2026 거래일 기준 95% 구간에 0이 포함되고 앞 수익은 큰 이틀에 의존. 월별 무작위 p=0.177.",
  "raw_evidence": {
   "window": "2026-07-01~11-03",
   "trades": 21,
   "cum": 0.27121,
   "mean": 0.01245,
   "win": 0.61905,
   "mdd": -0.10493,
   "q4": 0.04414,
   "source": "data/derived/analysis/sox_open_switch/results/premarket_quote_trades.csv:threshold_pct=5,exit_actual_et=09:59,exit_bar_close/entry_bar_close−1"
  },
  "data_available": "sox_open_switch/code/fetch.py·fetch_quotes.py와 Alpaca SIP SOXL/SOXS 1분봉 및 기존 실측 호가 원장.",
  "kst_executable": "09:01 ET 진입과 09:45/09:59 ET 청산이 여름 22시대·겨울 23시대. SOXS 진입은 프리장, 청산은 정규장.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "하반기 21건·+27.12% 비용 전, 10월 이후 양수, 양쪽 수동 주문 가능.",
  "notes": "실측 호가로 하반기 +24.88%, 평균 +1.16%, 10월 이후 +4.22%. 연간 50건 실제 호가 평균 +0.87%. +8%/09:59 감도는 하반기 13건 비용 전 +5.77%, 10월 이후 +5.10%.",
  "found_in": "d3"
 },
 {
  "id": "soxl-pre-gap3-soxs-0945",
  "date": "2026-11-05",
  "folder": "data/derived/analysis/sox_open_switch",
  "report": "data/derived/analysis/sox_open_switch/report8.md",
  "instrument": "SOXL 신호 → SOXS LONG",
  "timeframe": "1분",
  "rule": "SOXL 08:59 ET 1분봉 종가가 전일 정규장 마지막 1분 종가 대비 3% 이상이면 09:01 ET SOXS를 매수, 09:45 ET 전량 청산. 일 1회, 별도 손절·익절 없음.",
  "orig_verdict": "관찰 후보 변형",
  "dismiss_class": "sample_posthoc",
  "dismiss_reason": "09:59와 동시에 검토한 민감도여서 독립 증거가 적다.",
  "raw_evidence": {
   "window": "2026-07-01~11-03",
   "trades": 34,
   "cum": 0.44197,
   "mean": 0.01133,
   "win": 0.61765,
   "mdd": -0.05206,
   "q4": 0.1126,
   "source": "data/derived/analysis/sox_open_switch/results/premarket_quote_trades.csv:threshold_pct=3,exit_actual_et=09:45,exit_bar_close/entry_bar_close−1"
  },
  "data_available": "sox_open_switch/code/fetch.py·fetch_quotes.py와 Alpaca SIP SOXL/SOXS 1분봉 및 기존 실측 호가 원장.",
  "kst_executable": "09:01 ET 진입과 09:45/09:59 ET 청산이 여름 22시대·겨울 23시대. SOXS 진입은 프리장, 청산은 정규장.",
  "tradingview_feasible": true,
  "priority": "A",
  "priority_reason": "하반기 34건 비용 전 +44.20%, 10월 이후 +11.26%, KST 08~24시 체결.",
  "notes": "상위 변형들이 같은 신호군이다. +5%/09:45는 하반기 21건 +11.76%, 10월 이후 −1.86%, +8%/09:45는 13건 +2.36%, 10월 이후 +0.16%.",
  "found_in": "d3"
 },
 {
  "id": "sox-premarket-gap-sign-fade",
  "date": "2026-10-30",
  "folder": "data/derived/analysis/sox_open_switch",
  "report": "data/derived/analysis/sox_open_switch/report.md",
  "instrument": "SOXL·SOXS",
  "timeframe": "1분",
  "rule": "SOXL 전일 정규장 종가 대비 09:00 ET에 알 수 있는 완료 프리장 갭의 부호를 구한다. 양수면 SOXS, 음수면 SOXL을 다음 1분봉 종가 진입, 09:45 ET 지정 청산.",
  "orig_verdict": "채택 안 함",
  "dismiss_class": "stats",
  "dismiss_reason": "사전 선택 9칸 검증에서 수익 하한과 최근 검증을 넘지 못했다.",
  "raw_evidence": {
   "window": "2026-07~10",
   "trades": 83,
   "cum": 0.14515,
   "mean": 0.00214068,
   "win": 0.4698795,
   "mdd": -0.098753,
   "q4": -0.00311,
   "source": "data/derived/analysis/sox_open_switch/results/confirm_daily_F3C_decide-09_00_exit-09_45_mode-fade_sig-gap_std.csv:conf 원 일손익 복리"
  },
  "data_available": "기존 분봉 캐시와 data/derived/analysis/alpaca_sip/fetch_alpaca.py로 SOXL/SOXS 분봉 재구성.",
  "kst_executable": "09:00~09:45 ET는 양 계절 가능. 정규장 전략의 원 여름 11:00 ET 시간청산은 겨울 제외, 10:00 민감도 존재.",
  "tradingview_feasible": true,
  "priority": "B",
  "priority_reason": "하반기 83회로 충분하고 시간창은 적용 가능하나 Q4 정체.",
  "notes": "무신호일 포함 원 평균 약 +0.212%/일. 원본 비용 모형. 8차의 +3% 이상 SOXS 한 방향 전략과 별개.",
  "found_in": "d3"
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_gap_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
