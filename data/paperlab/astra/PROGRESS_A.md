# 배정 A · 2026년 논문 전략 검증

논문 11편. 현재 설계도 21개, 엔진 결과 21개. DECAYED 8개, FAILED 9개, NOT TESTABLE 4개.

| 논문 ID | 설계도 | 자료 | 시험 | 독립 수식 대조 · 미래 정보 | 엔진 판정 | 비고 |
|---|---|---|---|---|---|---|
| arxiv:2611.27020 | [lottery_low_max](../specs/lottery_low_max.yaml)<br>[lottery_trust_low_max](../specs/lottery_trust_low_max.yaml) | 전문 | 가능<br>가능 | 200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60 | [FAILED](../results/lottery_low_max.json)<br>[FAILED](../results/lottery_trust_low_max.json) | 전체/최근 초과 -7.78 / +5.21%p<br>전체/최근 초과 -9.07 / +1.01%p |
| ssrn:7676359 | [nominal_eps_anchor](../specs/nominal_eps_anchor.yaml) | 초록 | 불가 | — | [NOT TESTABLE](../results/nominal_eps_anchor.json) | 분할 전 단위의 발표 직전 컨센서스와 당시 EPS를 검증할 무료 시점별 자료가 없어 명목 효과를 분리할 수 없다. |
| ssrn:7683647 | [microcap_pead](../specs/microcap_pead.yaml) | 초록 | 불가 | — | [NOT TESTABLE](../results/microcap_pead.json) | 지정 S&P 500에는 원문의 초소형주 모집단이 없고 무료 시점별 규모·상폐·발표 시각이 결합된 종목 패널도 확보되지 않았다. |
| ssrn:7685359 | [seasonal_boost](../specs/seasonal_boost.yaml)<br>[seasonal_composite](../specs/seasonal_composite.yaml)<br>[seasonal_logistic](../specs/seasonal_logistic.yaml)<br>[seasonal_mean_rank](../specs/seasonal_mean_rank.yaml)<br>[seasonal_mlp](../specs/seasonal_mlp.yaml) | 초록 | 가능<br>가능<br>가능<br>가능<br>가능 | 200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60 | [DECAYED](../results/seasonal_boost.json)<br>[DECAYED](../results/seasonal_composite.json)<br>[DECAYED](../results/seasonal_logistic.json)<br>[DECAYED](../results/seasonal_mean_rank.json)<br>[DECAYED](../results/seasonal_mlp.json) | 전체/최근 초과 +11.87 / -1.44%p<br>전체/최근 초과 +2.19 / -2.74%p<br>전체/최근 초과 +7.60 / -5.99%p<br>전체/최근 초과 +5.82 / -6.35%p<br>전체/최근 초과 +5.01 / -7.07%p |
| ssrn:7689878 | [twin_low_ivol](../specs/twin_low_ivol.yaml)<br>[twin_residual_momentum](../specs/twin_residual_momentum.yaml) | 초록 | 가능<br>가능 | 200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60 | [FAILED](../results/twin_low_ivol.json)<br>[FAILED](../results/twin_residual_momentum.json) | 전체/최근 초과 -5.37 / +3.31%p<br>전체/최근 초과 -4.95 / +3.31%p |
| ssrn:7700338 | [coherent_wavelet_momentum](../specs/coherent_wavelet_momentum.yaml) | 초록 | 가능 | 200건 · 불일치 0 · 누수 0/60 | [DECAYED](../results/coherent_wavelet_momentum.json) | 전체/최근 초과 +0.44 / -11.50%p |
| ssrn:7714378 | [industry_neutral_vol_tilt](../specs/industry_neutral_vol_tilt.yaml) | 초록 | 가능 | 200건 · 불일치 0 · 누수 0/60 | [DECAYED](../results/industry_neutral_vol_tilt.json) | 전체/최근 초과 +21.86 / -25.88%p |
| ssrn:7714398 | [crisis_momentum_havens](../specs/crisis_momentum_havens.yaml) | 초록 | 가능 | 200건 · 불일치 0 · 누수 0/60 | [FAILED](../results/crisis_momentum_havens.json) | 전체/최근 초과 -15.27 / -10.49%p |
| ssrn:7731819 | [expected_ivol_mispricing](../specs/expected_ivol_mispricing.yaml)<br>[transitory_low_ivol](../specs/transitory_low_ivol.yaml) | 초록 | 불가<br>가능 | —<br>200건 · 불일치 0 · 누수 0/60 | [NOT TESTABLE](../results/expected_ivol_mispricing.json)<br>[DECAYED](../results/transitory_low_ivol.json) | 핵심인 저평가 집단을 구분할 발표 당시 복합 오가격 지표와 구성 자료가 확인되지 않아 매수 다리를 복원할 수 없다.<br>전체/최근 초과 -2.50 / -8.80%p |
| ssrn:7739258 | [global_factor_absorption](../specs/global_factor_absorption.yaml)<br>[industry_phase_overlay](../specs/industry_phase_overlay.yaml)<br>[size_value_correlation_overlay](../specs/size_value_correlation_overlay.yaml) | 초록 | 불가<br>가능<br>가능 | —<br>200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60 | [NOT TESTABLE](../results/global_factor_absorption.json)<br>[FAILED](../results/industry_phase_overlay.json)<br>[FAILED](../results/size_value_correlation_overlay.json) | 24개국 다섯 요인의 시점별 패널과 사전 고정한 검증국 분할을 확인할 수 없어 미국 ETF만으로 국가 외부 확인을 재현할 수 없다.<br>전체/최근 초과 -5.98 / +4.52%p<br>전체/최근 초과 -7.30 / +4.52%p |
| ssrn:7681385 | [momentum_dm_warning](../specs/momentum_dm_warning.yaml)<br>[momentum_vol_target](../specs/momentum_vol_target.yaml) | 초록 | 가능<br>가능 | 200건 · 불일치 0 · 누수 0/60<br>200건 · 불일치 0 · 누수 0/60 | [FAILED](../results/momentum_dm_warning.json)<br>[FAILED](../results/momentum_vol_target.json) | 전체/최근 초과 -0.82 / +4.52%p<br>전체/최근 초과 -0.82 / +4.52%p |

### 급락 세 구간과 가장 최근 분기

동일한 2026년 구간의 전략 순수익에서 각 전략의 기준 누적수익을 뺀 퍼센트포인트다. 매 급락 구간에는 엔진에 정의된 하락과 저점 뒤 관측된 최대 10거래일이 포함된다. 날짜는 시가→다음 시가의 시작일이다.

| 규칙 | 연중 | 상반기 | 하반기 | 10월 이후 | 3/30 저점 | 7/29 저점 | 11/20 저점 | 다른 종목 | 비용 2배 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lottery_low_max | -7.78 | -8.98 | +1.61 | +5.21 | -2.47 | -0.95 | +5.90 | -5.90 | -8.56 |
| lottery_trust_low_max | -9.07 | -6.91 | -1.71 | +1.01 | -2.11 | -1.48 | +1.39 | -23.77 | -9.86 |
| seasonal_boost | +11.87 | +10.76 | +0.45 | -1.44 | +7.17 | -0.40 | -1.14 | +13.59 | +10.67 |
| seasonal_composite | +2.19 | +2.14 | -0.05 | -2.74 | -0.67 | +0.86 | -3.11 | -22.20 | +1.05 |
| seasonal_logistic | +7.60 | +11.47 | -3.60 | -5.99 | +3.35 | -1.71 | -7.11 | -2.89 | +6.58 |
| seasonal_mean_rank | +5.82 | +6.76 | -1.08 | -6.35 | +2.09 | +1.21 | -7.00 | -60.34 | +4.74 |
| seasonal_mlp | +5.01 | +5.59 | -0.73 | -7.07 | +1.34 | -0.73 | -8.09 | +5.28 | +3.92 |
| twin_low_ivol | -5.37 | -1.50 | -3.42 | +3.31 | +0.63 | -5.37 | +4.21 | -12.96 | -6.23 |
| twin_residual_momentum | -4.95 | -1.14 | -3.37 | +3.31 | +0.68 | -5.33 | +4.21 | -12.98 | -5.81 |
| coherent_wavelet_momentum | +0.44 | +11.84 | -9.66 | -11.50 | +3.40 | -8.03 | -12.72 | +16.32 | +0.03 |
| industry_neutral_vol_tilt | +21.86 | +47.35 | -17.48 | -25.88 | +11.74 | -11.11 | -27.83 | +18.40 | +21.22 |
| crisis_momentum_havens | -15.27 | -4.48 | -9.79 | -10.49 | -5.57 | -6.75 | -13.39 | -11.67 | -15.95 |
| transitory_low_ivol | -2.50 | +3.44 | -5.28 | -8.80 | +3.77 | -1.44 | -8.10 | -8.01 | -3.43 |
| industry_phase_overlay | -5.98 | -19.99 | +8.77 | +4.52 | -4.13 | +3.23 | +5.07 | -6.40 | -6.11 |
| size_value_correlation_overlay | -7.30 | -21.94 | +9.14 | +4.52 | -4.13 | +3.20 | +5.07 | -10.98 | -7.39 |
| momentum_dm_warning | -0.82 | -14.12 | +8.77 | +4.52 | -4.13 | +3.23 | +5.07 | -3.85 | -0.92 |
| momentum_vol_target | -0.82 | -14.12 | +8.77 | +4.52 | -4.13 | +3.23 | +5.07 | -3.85 | -0.92 |

### 2026년 판정 해석

- 판정 단위는 논문에서 구분한 규칙이다. 11편 중 9편에서 17개를 실행했고, 나머지 두 편과 혼합 논문 두 편의 부분 가설을 포함한 4개는 시험 불가다. 아홉 관문을 모두 넘은 규칙은 0개다. 시험한 규칙 가운데 연중 기준을 앞선 것은 7개, 10월 이후 기준을 앞선 것은 8개다.
- 급락과 반등을 합쳐 3월·7월·11월에 각각 9개·6개·8개가 기준 이상이었다. 세 구간에서 모두 기준 이상인 규칙은 없었다. 앞의 두 반등은 10거래일, 11월 반등은 6거래일만 관측했다.
- 전 기간은 230개 시가 간격, 상반기 123개, 하반기 107개, 10월 이후 43개다. 마지막 수익 표시는 12월 1일이며 12월 2일 시가에 끝난다. 계절 부스팅은 연중 +11.87%p에서 최근 −1.44%p로, 산업 중립 모멘텀은 연중 +21.86%p에서 최근 −25.88%p로 낮아졌다. 후자는 최근 몇 달에 집중한 평가가 연중 누적 평가와 달라지는 사례다.
- 직전 분기에 기준을 앞선 **동일한 기본 규칙**을 다음 분기에도 유지했을 때, 1→2분기는 11개 중 4개가 다시 앞섰고 다음 분기 초과수익 중앙값은 −4.33%p였다. 2→3분기는 8개 중 8개와 +3.11%p, 3→4분기 현재는 13개 중 4개와 −5.99%p였다. 여러 규칙이 같은 종목과 특징을 공유한다. 사후 연구 비교이며 실제 당시 공개된 투자 기회가 아니다.
- 모든 실행에서 논문 공개 후 관측 20일 기준에 미달했다. 모멘텀 경고 논문은 원 표본과 2026년 1~4월이 겹친다. 다음 기간 검증과 구분해야 한다.

### 전문 접근과 판정에 영향을 줄 수 있는 설정

arXiv 1편은 87쪽 PDF에서 본문 §2~4, 표 1~3과 민감도 부록을 확인했다. SSRN 10편(표의 나머지 모든 ID)은 각각 ego-browser로 지정 주소를 열었으나 Cloudflare 보안 확인이 나타났다. 배정 초록의 성과는 YAML의 `claim`에, 직접 정한 값은 `adaptation`에 기록했다. [arXiv 원문](https://arxiv.org/pdf/2611.27020)

| 논문 | 실험으로 옮길 때 정한 값과 해석 범위 |
|---|---|
| 지역 신뢰와 MAX | 나스닥 내 전월 MAX 하위 10% 매수와 고신뢰 지역 내 하위 10% 매수를 분리했다. 2026년의 미래 조사값으로 신뢰를 보간할 수 없어 2017년 미국 WVS 수치를 동결하고 과거 조사 사이를 보간해 지역별 중앙값을 구했다. 2026년 주 표본에서 전년 공시·나스닥 요건 155개, 그중 고신뢰 86개다. 대체 표본은 66개·23개다. 상·하위 공매도 스프레드의 지역 상호작용과는 다른 질문이다. |
| 명목 EPS / 초소형주 PEAD | 전자는 분할 전 단위의 발표 직전 예상치가 필요하다. 후자는 그 시점의 초소형주·상폐주와 발표시각이 함께 있어야 한다. 초록의 3일 사건 반응이나 대형주 실적일만으로 대체할 수 없다. |
| 계절성 | 같은 역월의 평균·상승빈도·음의 표준편차, 최소 2회 관측, 상위 10%, 초과수익 이진 표적을 고정했다. 저자의 비공개 원 특징·손가중치·설정은 확인할 수 없다. 2022년부터 준비해 2026년에 종목당 같은 달이 최대 4개다. 매년 이전 연도 12월까지의 확정 라벨만 다시 학습했다. |
| 쌍둥이 이상현상 / 일시 IVOL | 가격결정 모형은 절편과 시장 ETF 한 요인, 전월 최소 15개 일수익, 상위 또는 하위 10%다. 일시 성분은 과거 여섯 달 평균으로 예측한 IVOL을 뺐다. 오가격에 조건을 건 기대 성분은 시험 불가다. |
| 일관된 모멘텀 | 저자는 웨이블릿 semblance를 명시했으나 비교 대상과 기저를 공개 초록에서 확인할 수 없다. 12−1 승자 중 126일 로그가격의 2·4·8·16일 Haar 계수를 자기 시차와 비교하고 상위 절반을 골랐다. 이 대용식의 DECAYED를 저자 고유 수식의 판정으로 일반화할 수 없다. |
| 산업 중립 모멘텀 | 실제 SEC 공시의 2자리 SIC를 썼다. 전년 말 분류가 있는 주식은 S&P 500에서 492/503개, AI에서 98/115개였다. 변동성 63일·상위 20% 감점과 평가용 종목군은 원문의 시총 상위 1,000개와 결과가 달라질 수 있다. |
| 위기 대응 모멘텀 | 4개 추세 창의 양수 개수, 단기 변동성 2배에서 절반 제동, 63일 주식·국채 상관, IEF·GLD와 상한 배분 순서를 정했다. 산업·종목 상한을 넘겨 재투자할 수 없는 주식 예산도 피난처로 간다. 동일가중 기준에는 거래 가능하도록 추가한 피난처 두 개도 들어간다. |
| 시장 동조 | 2024년 12월까지 공시된 분류로 49개 산업에서 2개사씩 확정했다. 20거래일 위상과 유한 표본 보정, 크기×스타일 ETF 6개의 63일 평균 상관을 각각 시험했다. 경보는 직전 12개월 중앙값 초과 시 절반 축소다. 저자의 전체 산업 포트폴리오, 해외 3개 확인 지역, 24개국 사전 등록 패널과 구별한다. FF49 정의 파일 수정일은 2020-01-08이다. |
| DM 경고와 변동성 목표 | 2016년에 공개된 Daniel–Moskowitz 표 5 열 (4)의 두 계수와 지난 24개월 약세·126거래일 분산을 사용했다. 예보 0 미만이면 절반 축소, 15% 위험 목표·1배 한도·현금 수익 0이다. Feng 외의 경고 문턱과 축소 폭은 초록에서 확인되지 않는다. 2026년에는 무경보와 DM 경보의 모의 보유 비중이 같아 **경보 자체의 효과는 미관측**이다. [DM 모형 원 출처](https://doi.org/10.1016/j.jfineco.2015.12.002) |

미국 주식 매수형의 가격 표본은 지정 S&P 500 503종목과 US AI 115종목이고, 64종목이 겹친다. 점검 당시의 명단이므로 2026년 초부터의 지수편출과 상폐가 온전히 반영되지 않는다. 업종·주소에는 전년 12월 20일까지 공개된 신고서의 사업장 주·SIC를 적용했다. 집계 분석은 광고·회사명에서 추정한 업종을 사용하지 않았다. [공시 헤더 자료](https://sraf.nd.edu/sec-edgar-data/10-x-header-data/) · [2024년 거래소 연결표](https://github.com/jadchaar/sec-cik-mapper/blob/245baeb8c869fb5539f147cf54fbb7044e464081/mappings/stocks/mappings.csv) · [2025년 거래소 연결표](https://github.com/jadchaar/sec-cik-mapper/blob/7883b83389836f9bba9bdfe53031467235746334/mappings/stocks/mappings.csv) · [FF49 분류](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes49.zip)

### 경보의 증분 효과

같은 패널·체결·비용으로 연 15% 변동성 목표만 적용한 MTUM과 각 경보를 짝지었다. 샤프는 무위험수익 0, 일별 순수익 표본표준편차와 연 252거래일로 계산했다. 신호일은 다음 시가 체결을 뜻해 12월 1일 결정의 후속 시가 간격은 이번 표본에 들어있지 않다.

| 경보 | 2026년에 기본형보다 비중을 줄인 결정일 | 무경보 대비 누적수익 차이 | 경보 샤프 / 무경보 샤프 |
|---|---|---:|---:|
| 49산업 위상 | 5/1, 12/1 | −5.16%p | 0.006 / 0.325 |
| 규모·스타일 상관 | 1/2, 5/1, 6/1, 12/1 | −6.47%p | −0.102 / 0.325 |
| DM 경고 | 없음 | 0.00%p | 0.325 / 0.325 |

### 검증 범위와 엔진 문제

- 21개 설계도 모두 `spec-check`가 통과했다. 시험 가능한 17개는 각각 독립 수식 대조 200건, 잘라 본 시점의 미래 정보 검사 60건을 통과하고 표준 `backtest`로 JSON을 생성했다. 총 3,400건·1,020건에서 불일치와 미래 정보 차이는 0건이었다. 추가로 실제 가격 전체를 주·대체 표본 34개 조합에서 독립 구현과 대조한 결과 2026년 최대 비중 차이는 2.78×10⁻¹⁶이었다. 저장된 모듈 해시 17개도 일치했다. 저장소 단위시험 709개 통과.
- 엔진 실행은 규칙당 기본·비용 2배·다른 표본·이웃 4개, 총 119개 설정이다. MAX·쌍둥이·계절성의 이웃 보유 비율은 5·8·12·15%, 웨이블릿 창은 84·100·151·168일, 산업 중립 보유수는 15·20·30·35, 위기 대응 보유수는 10·12·18·20이다. 일시 IVOL은 3·4·8·9개월, 동조의 경보 시 잔존비율은 25·35·65·75%, 변동성 목표는 10·12·18·20%다. 유사한 17개 규칙을 같은 해에 비교한 선택 편향이 있다. 결과를 본 뒤 규칙·기준·파라미터를 조정한 건은 0건이다.
- `engine.simulate`는 결정 사이 목표 비중을 고정하고 목표 비중 차이에만 비용을 붙인다. 가격이 변한 뒤 같은 비중으로 되돌리는 거래의 비용과 하룻밤 사이 실종된 상폐주의 손실은 이 산식에서 복원되지 않는다. `equal_weight`는 매일 같은 비중을 쓰고 비용을 차감하지 않는다.
- `missing_tickers`는 주 거래 종목의 결측만 집계한다. 산업 지표에 추가한 98개 중 AGFY·AIHS·ARCH·GTLS 4개는 야후 자료가 없었다. 해당 회사들은 사후에 다른 종목으로 교체하지 않았고 같은 업종에 남은 대표주와 완결된 관측만 사용했다. 보조 심볼의 결측과 신호별 발생 횟수도 결과에 남기는 편이 정확하다.
- `code_sha256`은 진입 모듈 한 파일만 해시한다. 공통 수식 모듈·도구·외부 분류자료·표본 스냅샷도 함께 잠그면 향후 재현성을 확인할 수 있다. `engine.windows`의 전체·하반기·최근 구간은 현재 시작 하한만 있어 미래의 2027년 재실행 시 종료 상한이 필요하다. 이번 결과는 실제 2026년 자료로 끝났다.
- 표준 CLI가 결과 저장과 함께 공유 `state.json`까지 동기화하기 때문에 작업자 A의 상태 저장 경로만 개인 캐시로 돌렸다. 결과 파일은 표준 엔진이 생성했다. 공유 상태 갱신·보고서 통합과 커밋·푸시는 조정자에게 남겼다.
