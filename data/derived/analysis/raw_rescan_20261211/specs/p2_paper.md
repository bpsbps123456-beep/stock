# 원래 수익 재발굴 — 단계 2 재시험 (p2_paper: 논문 전략(VIX 되돌림·복권·쌍둥이))

먼저 `data/derived/analysis/raw_rescan_20261211/PROTOCOL.md`를 끝까지 읽고 §3 재시험 규칙·§4 결과 형식·§5 작업자 규칙을 그대로 따른다. AGENTS.md도 따른다.

## 맡은 후보 (4개, 단계 1 발굴 기록 그대로)

```json
[
 {
  "id": "paper-kim-vix-rsi-reversion",
  "date": "2026-12-01",
  "folder": "data/paperlab",
  "report": "data/paperlab/reports/2026-12-10.md",
  "instrument": "2026-12-04 스냅샷의 S&P 500 구성주",
  "timeframe": "일봉, 신호일 다음 미국 거래일 시가 체결",
  "rule": "2026-12-04 스냅샷의 S&P 500 구성주. 일봉, 신호일 다음 미국 거래일 시가 체결. 진입 위기에서 RSI가 30 미만인 종목을 매수한다.. 청산 RSI가 50 이상이거나 위기 종료·자료 결측이면 청산한다.. 위기=V(t) >= q_0.80(t) / RSI=d=C(t)-C(t-1). 최초 L=14개의 양·음 변화량 평균 G,D로 시작하고 이후 G=[(L-1)G+max(d,0)]/L, D=[(L-1)D+max(-d,0)]/L. RSI=100G/(G+D), 양쪽 0이면 50. / 보유=위기이고 RSI<30이면 매수 상태. RSI>=50 또는 위기 종료 시 해제. 활성 종목에 각각 1/N. 설계도 구현 조건 저자는 과거 성과를 사후 국면별로 분해했다. 이를 당일 VIX로 거래 여부를 정하는 사전 규칙으로 바꾸었다. 초록에는 VIX 절단값과 거래 세부 설정이 없다. 직전 126거래일 내 상대적인 VIX 수준을 고정했고 수익률곡선·인플레이션 교차조건은 시험 대상에서 제외했다. 종목별 매수 상태에 같은 비중을 매일 주고 신호가 없으면 무이자 현금이다. 원 55개 대신 현재 S&P 500 구성 명단과 별도 미국 상장 AI 명단을 사용하므로 과거 편입·상장폐지 편향이 있다. Wilder 14일, 진입 30, 청산 50 및 VIX 상위 20%는 이 검증의 결정이다. 기본 설정 {\"entry\": 30, \"exit\": 50, \"period\": 14, \"quantile\": 0.8, \"vix_days\": 126}. 미국 정규장 종가까지 판단하고 다음 거래일 시가에 변경한다.",
  "orig_verdict": "FAILED",
  "dismiss_class": "stats",
  "dismiss_reason": "불통과: 상반기, 다른 종목, 우연 확률, 최고 3주 빼기",
  "raw_evidence": {
   "window": "2026 전체 / 7월 이후 / 10월 이후, 2026-12-10 보고서의 완료 구간",
   "trades": null,
   "cum": 0.27849175621325273,
   "mean": null,
   "win": null,
   "mdd": -0.11924354591011532,
   "q4": 0.13832420240996934,
   "source": "data/paperlab/results/kim_vix_rsi_reversion.json:base.full.strategy,base.h1.strategy,base.h2.strategy,base.q4.strategy,base.activity",
   "h1": 0.12313500275802891,
   "h2": 0.13832420240996934,
   "rebalance_days": 72,
   "spec": "data/paperlab/specs/kim_vix_rsi_reversion.yaml",
   "report": "data/paperlab/reports/2026-12-10.md",
   "prior_report": "data/paperlab/reports/2026-12-04.md"
  },
  "data_available": "data/paperlab/cache/panel_*_2026-12-10/ 및 paperlab/data.py yfinance 재수집. 업종·거래소·지역이 필요하면 원 설계도의 SEC 분류 캐시도 사용.",
  "kst_executable": "전일 확정 신호의 다음 시가 22:30/23:30 KST 주문 가능. 원형은 바구니이므로 한 자리 재시험의 고정 종목 선택 규칙은 별도로 필요.",
  "tradingview_feasible": false,
  "priority": "B",
  "priority_reason": "하반기 또는 4분기에 원래 누적 플러스가 확인된다. 리밸런싱 일수만 확인되며 원래 포트폴리오에는 동시 보유가 있어 한 자리 거래 횟수나 거래당 평균은 별도 집계가 필요하다.",
  "found_in": "d4"
 },
 {
  "id": "paper-kim-vix-bollinger-reversion",
  "date": "2026-12-01",
  "folder": "data/paperlab",
  "report": "data/paperlab/reports/2026-12-10.md",
  "instrument": "2026-12-04 스냅샷의 S&P 500 구성주",
  "timeframe": "일봉, 신호일 다음 미국 거래일 시가 체결",
  "rule": "2026-12-04 스냅샷의 S&P 500 구성주. 일봉, 신호일 다음 미국 거래일 시가 체결. 진입 위기에서 종가가 하단 밴드보다 낮으면 매수한다.. 청산 중심선까지 반등하거나 위기 종료·자료 결측이면 청산한다.. 위기=V(t) >= q_0.80(t) / 밴드=M=mean(C[t-19:t]), S=population_sd(C[t-19:t]), 하단=M-2S. / 보유=위기이고 C<하단이면 매수. C>=M 또는 위기 종료 시 해제. 활성 종목에 각각 1/N. 설계도 구현 조건 저자는 과거 성과를 사후 국면별로 분해했다. 이를 당일 VIX로 거래 여부를 정하는 사전 규칙으로 바꾸었다. 초록에는 VIX 절단값과 거래 세부 설정이 없다. 직전 126거래일 내 상대적인 VIX 수준을 고정했고 수익률곡선·인플레이션 교차조건은 시험 대상에서 제외했다. 종목별 매수 상태에 같은 비중을 매일 주고 신호가 없으면 무이자 현금이다. 원 55개 대신 현재 S&P 500 구성 명단과 별도 미국 상장 AI 명단을 사용하므로 과거 편입·상장폐지 편향이 있다. 20일, 모집단 표준편차 2배 하단, 중심선 청산 및 VIX 상위 20%는 이 검증의 결정이다. 기본 설정 {\"period\": 20, \"quantile\": 0.8, \"vix_days\": 126, \"width\": 2.0}. 미국 정규장 종가까지 판단하고 다음 거래일 시가에 변경한다.",
  "orig_verdict": "FAILED",
  "dismiss_class": "stats",
  "dismiss_reason": "불통과: 상반기, 급락 3건, 설정값 이웃, 다른 종목, 우연 확률, 하루 지연, 최고 3주 빼기",
  "raw_evidence": {
   "window": "2026 전체 / 7월 이후 / 10월 이후, 2026-12-10 보고서의 완료 구간",
   "trades": null,
   "cum": 0.17573813872128752,
   "mean": null,
   "win": null,
   "mdd": -0.09299153313266939,
   "q4": 0.08209167913610527,
   "source": "data/paperlab/results/kim_vix_bollinger_reversion.json:base.full.strategy,base.h1.strategy,base.h2.strategy,base.q4.strategy,base.activity",
   "h1": 0.08654207530728408,
   "h2": 0.08209167913610527,
   "rebalance_days": 77,
   "spec": "data/paperlab/specs/kim_vix_bollinger_reversion.yaml",
   "report": "data/paperlab/reports/2026-12-10.md",
   "prior_report": "data/paperlab/reports/2026-12-04.md"
  },
  "data_available": "data/paperlab/cache/panel_*_2026-12-10/ 및 paperlab/data.py yfinance 재수집. 업종·거래소·지역이 필요하면 원 설계도의 SEC 분류 캐시도 사용.",
  "kst_executable": "전일 확정 신호의 다음 시가 22:30/23:30 KST 주문 가능. 원형은 바구니이므로 한 자리 재시험의 고정 종목 선택 규칙은 별도로 필요.",
  "tradingview_feasible": false,
  "priority": "B",
  "priority_reason": "하반기 또는 4분기에 원래 누적 플러스가 확인된다. 리밸런싱 일수만 확인되며 원래 포트폴리오에는 동시 보유가 있어 한 자리 거래 횟수나 거래당 평균은 별도 집계가 필요하다.",
  "found_in": "d4"
 },
 {
  "id": "paper-lottery-low-max",
  "date": "2026-11-20",
  "folder": "data/paperlab",
  "report": "data/paperlab/reports/2026-12-10.md",
  "instrument": "2026-12-04 스냅샷의 S&P 500 구성주",
  "timeframe": "월간 결정, 조정 일봉",
  "rule": "2026-12-04 스냅샷의 S&P 500 구성주. 월간 결정, 조정 일봉. 진입 나스닥 종목 중 전월 MAX 하위 10% 매수. 청산 다음 달 재선정해 교체. MAX=MAX_i,m = max_d (P_i,d/P_i,d-1 − 1), 직전 달 유효 일수익 중 최댓값 / 매수=MAX가 낮은 10%를 동일 비중으로 매수, 올림 설계도 구현 조건 미국 종목의 주 표본은 현재 S&P 500, 대체 표본은 us_ai로 2026년 편출·상폐 생존편향이 있다. 달의 첫 거래일 종가에 판단하고 다음 시가에 집행한다. 순위 동점은 유니버스 열 순서, 비중은 엔진의 고정 목표 비중·한쪽 5bp다. 업종·거래소·본사 주소는 직전 연도 12월 20일까지의 SEC 10-K/Q 헤더 및 그날까지 공개된 SEC 티커 연결표를 연초 고정했다. 미확인 회사는 제외한다. 미국 기업 연차·분기 공시가 없는 해외 기업도 빠질 수 있다. Loughran–McDonald 10-X Header Data 1993–2025, jadchaar/sec-cik-mapper의 2024·2025년 12월 20일 이전 버전. 원문의 고−저 공매도 수익률과 매수 다리 성적은 별개다. CRSP 보통주 코드·전체 나스닥 대신 지정 표본 내 Nasdaq 등록 종목을 사용한다. 원문 §3·표 2에 따로 제시된 무조건부 MAX 대조 포트폴리오다. 기본 설정 {\"fraction\": 0.1}. 미국 정규장 종가까지 판단하고 다음 거래일 시가에 변경한다.",
  "orig_verdict": "FAILED",
  "dismiss_class": "stats",
  "dismiss_reason": "불통과: 2026 전체, 상반기, 급락 3건, 설정값 이웃, 우연 확률, 하루 지연, 최고 3주 빼기",
  "raw_evidence": {
   "window": "2026 전체 / 7월 이후 / 10월 이후, 2026-12-10 보고서의 완료 구간",
   "trades": null,
   "cum": 0.1084048458477711,
   "mean": null,
   "win": null,
   "mdd": -0.09277318785324329,
   "q4": 0.10459020090002746,
   "source": "data/paperlab/results/lottery_low_max.json:base.full.strategy,base.h1.strategy,base.h2.strategy,base.q4.strategy,base.activity",
   "h1": 0.03913221803554068,
   "h2": 0.06666392073107752,
   "rebalance_days": 12,
   "spec": "data/paperlab/specs/lottery_low_max.yaml",
   "report": "data/paperlab/reports/2026-12-10.md",
   "prior_report": "data/paperlab/reports/2026-12-04.md"
  },
  "data_available": "data/paperlab/cache/panel_*_2026-12-10/ 및 paperlab/data.py yfinance 재수집. 업종·거래소·지역이 필요하면 원 설계도의 SEC 분류 캐시도 사용.",
  "kst_executable": "전일 확정 신호의 다음 시가 22:30/23:30 KST 주문 가능. 원형은 바구니이므로 한 자리 재시험의 고정 종목 선택 규칙은 별도로 필요.",
  "tradingview_feasible": false,
  "priority": "B",
  "priority_reason": "하반기 또는 4분기에 원래 누적 플러스가 확인된다. 리밸런싱 일수만 확인되며 원래 포트폴리오에는 동시 보유가 있어 한 자리 거래 횟수나 거래당 평균은 별도 집계가 필요하다.",
  "found_in": "d4"
 },
 {
  "id": "paper-twin-low-ivol",
  "date": "2026-11-14",
  "folder": "data/paperlab",
  "report": "data/paperlab/reports/2026-12-10.md",
  "instrument": "2026-12-04 스냅샷의 S&P 500 구성주",
  "timeframe": "월간 결정, 조정 일봉",
  "rule": "2026-12-04 스냅샷의 S&P 500 구성주. 월간 결정, 조정 일봉. 진입 점수순 상위 10%를 같은 비중으로 매수. 청산 새 달에 순위를 갱신하여 교체. 잔차=직전 달 내 r_i,d = a_i+b_i r_SPY,d+e_i,d 를 OLS 추정. 유효 동시 일수익 15개 이상. / 점수=IVOL=표본표준편차(e); 낮은 순서 설계도 구현 조건 미국 종목의 주 표본은 현재 S&P 500, 대체 표본은 us_ai로 2026년 편출·상폐 생존편향이 있다. 달의 첫 거래일 종가에 판단하고 다음 시가에 집행한다. 순위 동점은 유니버스 열 순서, 비중은 엔진의 고정 목표 비중·한쪽 5bp다. 초록은 공통 가격결정 모형명을 제시하지 않아 절편과 SPY 한 요인으로 번역했다. 미국 표본만 검증하고 공매도를 제외했다. 15일 최소 자료, 하위/상위 10% 올림과 동점 12자리 반올림은 사전 선택이다. 기본 설정 {\"fraction\": 0.1, \"min_days\": 15}. 미국 정규장 종가까지 판단하고 다음 거래일 시가에 변경한다.",
  "orig_verdict": "FAILED",
  "dismiss_class": "stats",
  "dismiss_reason": "불통과: 2026 전체, 상반기, 하반기, 설정값 이웃, 다른 종목, 우연 확률, 하루 지연, 최고 3주 빼기",
  "raw_evidence": {
   "window": "2026 전체 / 7월 이후 / 10월 이후, 2026-12-10 보고서의 완료 구간",
   "trades": null,
   "cum": 0.12711992565728103,
   "mean": null,
   "win": null,
   "mdd": -0.0994505623855485,
   "q4": 0.0789218600087771,
   "source": "data/paperlab/results/twin_low_ivol.json:base.full.strategy,base.h1.strategy,base.h2.strategy,base.q4.strategy,base.activity",
   "h1": 0.11652682191328534,
   "h2": 0.009487549726609812,
   "rebalance_days": 12,
   "spec": "data/paperlab/specs/twin_low_ivol.yaml",
   "report": "data/paperlab/reports/2026-12-10.md",
   "prior_report": "data/paperlab/reports/2026-12-04.md"
  },
  "data_available": "data/paperlab/cache/panel_*_2026-12-10/ 및 paperlab/data.py yfinance 재수집. 업종·거래소·지역이 필요하면 원 설계도의 SEC 분류 캐시도 사용.",
  "kst_executable": "전일 확정 신호의 다음 시가 22:30/23:30 KST 주문 가능. 원형은 바구니이므로 한 자리 재시험의 고정 종목 선택 규칙은 별도로 필요.",
  "tradingview_feasible": false,
  "priority": "B",
  "priority_reason": "하반기 또는 4분기에 원래 누적 플러스가 확인된다. 리밸런싱 일수만 확인되며 원래 포트폴리오에는 동시 보유가 있어 한 자리 거래 횟수나 거래당 평균은 별도 집계가 필요하다.",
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
   - 계열 요약 `data/derived/analysis/raw_rescan_20261211/cands/p2_paper_summary.json`. 후보별 핵심 숫자와 함께 `promising` 표시를 넣는다. 기준은 본 구간 한 자리 누적 > 0, 7~9월·10~12월 모두 > 0, 앞→뒤 10~12월 > 0, 거래 15번 이상을 모두 만족하는 것이다(조정자가 최종 판정한다).
7. 자료:
- SOXS·SOXL·SOXX 1분봉(SIP+Blue Ocean, ~2026-12-09 20:00 ET): `data/derived/analysis/soxs_minute_run_20261211/cache/m1_{SOXS,SOXL,SOXX}.parquet`. SOXS 12/10 한 세션: `data/derived/analysis/soxs_early_low_hold_20261211/cache/m1_SOXS_delta.parquet`. 둘 다 inputs_manifest.json이 있다. 다시 받기보다 이 캐시를 먼저 쓴다.
- 원래 연구 폴더의 캐시가 없으면 그 폴더의 fetch 코드나 `data/derived/analysis/alpaca_sip/fetch_alpaca.py`로 받는다. 새로 받은 자료는 자기 후보 폴더 `cache/`(Git 제외)에 두고 `gbrc/manifest.py`로 목록을 남긴다.
8. 끝나면 한국어로 짧게 보고한다. 후보마다 한 줄로 거래 수·한 자리 누적·최대 낙폭·10~12월·promising 여부를 적는다. 커밋하지 않는다.
