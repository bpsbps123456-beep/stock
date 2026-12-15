# 같은 시점의 예측과 손익 재현

[보고서](report.md) · [분봉 입력](inputs_manifest.json) · [평가 전 예측 묶음](forecast_inputs_manifest.json) · [별도 하루의 고정 계획](holdout_manifest.json)

## 준비

- 저장소 루트에서 실행한다. 검산 당시 Python 3.14.11, NumPy 2.4.2, pandas 3.0.2, PyArrow 25.0.0, requests 2.32.5 환경을 썼다. [앞선 실험의 점수·분봉 모듈](../astra_20261214/)과 [기존 SOXS 체결 연구](../soxs_execution_20261212/), [v3 신호 원장과 관련 모듈](../soxs_b50_july_20261214/)도 같은 버전으로 필요하다.
- 분봉 중 [SOXS·SOXL 기본 캐시](../soxs_minute_run_20261211/cache/)의 `m1_SOXS.parquet`, `m1_SOXL.parquet`와 [SOXS 추가 캐시](../soxs_early_low_hold_20261211/cache/)의 `m1_SOXS_delta.parquet`는 용량 때문에 Git에 없다. 해당 원본이 없으면 해시와 일치하는 자료가 있는 PC에서 실행해야 한다. [검산 결과](checks.json), CSV와 [복기 화면](review.html)은 이 파일 없이 읽을 수 있다.
- [쉬었다 간다 v3 대조](current_manifest.json)는 비교 당시의 Pine 원문을 사용한다. 화면 문구가 바뀐 PC에서는 [검증 코드](pinned.py)가 Git 커밋 `e7e398a9`에 저장된 해당 파일만 읽는다. 임시 폴더에서 원래 11개 해시를 전부 대조한다. Git 이력에 이 버전이 없거나 다른 입력이 바뀌면 중단한다. 작업 중인 Pine 파일에는 쓰지 않는다.
- 원자료와 기존 기록은 유지한다. 공통 `gbrc/manifest.py`가 파일별 크기와 SHA256을 검증한다. 원자료가 바뀌면 다른 실험이다. 저장한 전망과 질문은 고정 입력이다. 이번 대화에서 직접 남긴 익명 판단은 [날짜별](chat_daily.csv)·[경보별](warning_chat.csv) 파일에 있고 로컬 모델의 이름·체크섬·질문은 [일별](prompt.json)·[위험](warning_prompt.json)·[폭](risk_prompt.json) 파일에 있다. 답변을 다시 생성하거나 모델을 설치할 필요가 없다.
- 아래 순서에서는 저장한 예측과 가격을 읽는다. 12월 14일의 원본 시세는 별도 확정 뒤에만 재현한다. 시세 파일과 해시 목록을 지우지 않는다. 외부 가격 수집은 목록이 없을 때에만 최초 수행하도록 설계했다. Alpaca 계정의 주문 기능은 사용하지 않는다.

## 빠른 검산

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$d = 'data/derived/analysis/astra_daily_20261214'
py -B "$d/audit.py" --full
```

정답을 확인할 수 있었던 시각, 기존 15분 원장과 일별 평가액, 전방 선발, 계좌별 중복 보유 여부와 거래별 수익을 비교한다. 전체 검산은 489개 시각 직후의 데이터를 각각 잘라 지표를 다시 만든다. 158개 진입 각각에 손절 네 종류를 적용해 1분씩 순서대로 다시 계산한다. 새 하루는 17시 이후의 별도 계좌와 손절별 결과를 확인하고 개장 때의 값이 그대로인지 검증한다. 차트와 문서만 읽으려면 실행할 필요가 없다.

## 전체 결과 재생

위 환경변수와 경로를 그대로 두고 실행한다. 첫 단계에서 자료 검증에 실패하면 이후 결과를 쓰지 않는다. Windows의 임시 폴더에 `gbrc_astra_daily_dec14/grid.npy`가 만들어진다. 공용 폴더에는 이 중간 행렬을 저장하지 않는다.

```powershell
function Invoke-AstraStudy {
    param([string]$FileName, [string]$Mode)
    $params = @()
    if ($Mode) { $params += $Mode }
    py -B "$d/$FileName.py" @params
    if ($LASTEXITCODE -ne 0) { throw "$FileName 실행 실패" }
}
Invoke-AstraStudy market
Invoke-AstraStudy grid
Invoke-AstraStudy forecasts lock
foreach ($task in 'stops','grade','combined','placebo','stress','adapting','danger','sensitivity','learn') {
    Invoke-AstraStudy $task
}
Invoke-AstraStudy current
if (Test-Path -LiteralPath "$d/bid_manifest.json") { Invoke-AstraStudy bid_replay }
if (Test-Path -LiteralPath "$d/open_manifest.json") { Invoke-AstraStudy holdout open }
if (Test-Path -LiteralPath "$d/finish_manifest.json") { Invoke-AstraStudy holdout finish }
if (Test-Path -LiteralPath "$d/carry_manifest.json") { Invoke-AstraStudy carry_lock }
if (Test-Path -LiteralPath "$d/case_start_manifest.json") { Invoke-AstraStudy case_quotes start }
if (Test-Path -LiteralPath "$d/carry_12_manifest.json") { Invoke-AstraStudy carry }
if (Test-Path -LiteralPath "$d/case_end_manifest.json") { Invoke-AstraStudy case_quotes end }
Invoke-AstraStudy audit --full
Invoke-AstraStudy report_ui
py -m unittest
```

## 표를 읽는 방법

| 파일 묶음 | 용도 |
|---|---|
| [BRIEF](BRIEF.md) · [CHECKS](CHECKS.md) · [FOLLOWUP](FOLLOWUP.md) · [REVIEW](REVIEW.md) · [LEARN](LEARN.md) · [FILLS](FILLS.md) | 원 실험과 결과를 본 뒤 추가한 실험의 구별 |
| [grid](grid.csv) · [selection](selection.csv) · [forward](forward.csv) · [execution](execution.csv) | 6,126개 설정의 성과, 선발, 4분기 재생, 체결 지연 |
| [stop_decisions](stop_decisions.csv) · [stop_execution](stop_execution.csv) | 동일 진입의 가상 결과와 각각 재진입까지 허용한 계좌 |
| [daily_outcomes](daily_outcomes.csv) · [ai_accounts](ai_accounts.csv) · [review_open](review_open.csv) | 일별 전망과 결과, 시나리오별 계좌, 판단 시각에 실제 보유 중이던 경우 |
| [warning_outcomes](warning_outcomes.csv) · [learn_cases](learn_cases.csv) · [warning_reach](warning_reach.csv) | 경보에서 선택한 행동과 그 뒤 결과, 158개 각 진입에서 처음 개입할 수 있었는지 여부 |
| [adapt_selection](adapt_selection.csv) · [mean_lookback](mean_lookback.csv) · [lookback_timing](lookback_timing.csv) | 학습 종료 시각과 적용 시각, 동액 평균, 날짜 재배열 |
| [stress](stress.csv) · [overlap](overlap.csv) | 체결 조건 민감도, 같은 신호와 같은 자본을 구별한 결합 |
| [bias](bias.json) · [bias_extra](bias_extra.json) · [bias_followup](bias_followup.json) | 기간을 여덟 묶음으로 나눈 과적합 검산, 유효 시행 수와 DSR |
| [current](current.csv) · [current_ledger](current_ledger.csv) · [current_manifest](current_manifest.json) | 12월 14일 버전인 쉬었다 간다 v3와 결합한 별도 대조 |
| [holdout_plan](holdout_plan.json) · [extra_open](extra_open.csv) | 과거 검증과 섞지 않은 하루의 시작·종료, 계획 고정 이후의 개장 채점 |
| [extra_day](extra_day.csv) · [extra_pairs](extra_pairs.csv) · [extra_ledger](extra_ledger.csv) | 마감 때의 실현·평가수익, 같은 진입의 가상 손절 비교, 재진입 포함 19개 계좌 |
| [CARRY](CARRY.md) · [carry_prediction](carry_prediction.json) · [case_start](case_start.csv) | 이미 열려 있던 첫 거래의 추가 판단과 당시까지의 호가별 비교 |
| [carry_results](carry_results.json) · [case_end](case_end.csv) · [case_end_quotes](case_end_quotes.csv) | 열린 거래의 5개 비교 결과와 가격 수집 구간별 해시, 첫 본전 회복과 원본 청산을 구별한 기록 |

- `t`, `entry`, `exit`, `plan`, `cutoff`, `last_label`은 UTC 나노초다. `plan`은 신호가 알려진 시각, `entry`는 체결 가정 시각이다. 문자열 시각은 `_et`·`et` 또는 선발표의 `when`·`asof` 등을 제외하면 한국시간으로 기재했다. 일별 `up`과 모델별 예측값은 0~100점이다.
- `H2`는 7월 1일~12월 11일, `Q3`는 7~9월, `Q4`는 10월 1일 이후, `Nov+`는 11월 이후, `recent`는 동부 11월 20일 16시 이후, `M12`는 12월이다. `cum`과 `mdd`는 1이 100%인 수익률과 최대낙폭이다. `pending`은 기간 말 열린 거래 수다.
- 설정명은 다섯 배점, 통과 점수, 손절 배수, 목표 배수, 추가 필터 순으로 밑줄로 나뉜다. 손절 0은 해제다. `base`는 15분 70점·손절 1.5·목표 4.5, `wide`는 손절 3, `b50`은 이전 쉬었다 간다다. `small`은 손절 세 폭 중 선택, `small_b50`은 여기에 쉬었다 간다를 함께 쓰는 방식이다.
- `lag1`은 1분 지연, `regular`는 정규장 보호, `ask_tick`은 당시 첫 매도호가와 센트 단위 경계다. `confirmed`는 같은 분 매수호가로 목표와 손절을 대조했고, `next`는 저가에 손절 신호가 나면 다음 분 첫 매수호가로 종료한다. `*_ledger.csv`의 서로 다른 계좌 사이에는 같은 진입이 겹친다. 모든 행을 한 계좌로 합하면 안 된다.
- 추가 확인의 `carry_lock`은 10시 18분까지 고정한 판단을 검증한다. 인자 없이 실행하는 `carry`는 확정된 분봉의 연결 순서와 시각을 확인하고 같은 거래의 5개 경로만 다시 계산한다. 위 명령은 고정한 가격과 예측을 사용하며 새 모델 호출이나 새 거래를 시작하지 않는다.

- `warning_reach.csv`는 검산 때 기존 원장끼리 대조해 만든다. `used`는 더 이른 거래에 하루의 첫 경보를 쓴 경우, `no_close`는 원래 거래가 끝나기 전 경보 조건을 충족한 1분 종가가 없는 경우, `hours`는 가능한 시간 밖에서만 충족한 경우, `late`는 1분 뒤 변경할 수 없었던 경우, `ready`는 실제 대응 가능이다. `same_entry`는 진입을 고정해 대화 판단을 적용한 결과이며 `in_account`는 그 판단을 적용한 계좌에서도 해당 거래에 들어갔는지를 표시한다.
