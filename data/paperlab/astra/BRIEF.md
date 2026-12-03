# 논문 전략 검증기 — 아스트라 과제서 (2026-12-04, Claude + Codex gpt-6.2-astra)

사용자 요청: 새 금융 논문에서 매매 규칙을 뽑아 코드로 옮기고 2026년 자료로 검증해 WORKS / DECAYED / FAILED / NOT TESTABLE로 판정한다.
**검증은 2026년만** 한다. 특히 급락 3건(저점 2026-03-30, 07-29, 11-20)이 중요하다. Claude가 뼈대(수집·선별·엔진·판정)를 만들었고,
**너는 배정된 논문의 전문 읽기 → 설계도(YAML) → 전략 코드 → 검증 실행**을 맡는다.

## 먼저 읽을 것 (순서대로)
1. `paperlab/strategies/__init__.py` — 전략 코드 규격
2. `paperlab/strategies/dual_momentum_smh_xlu.py` + `data/paperlab/specs/dual_momentum_smh_xlu.yaml` — 완성 예시
3. `paperlab/engine.py`, `paperlab/evaluate.py`, `paperlab/verify.py`, `paperlab/tools.py`, `paperlab/config.py` — 체결·비용·관문·유니버스
4. 네 배정 목록: `data/paperlab/astra/batch_<A|B>.json` (id, 제목, 초록, 규칙 힌트, url, pdf_url)

## 논문 하나마다 할 일 (전부 필수, 순서대로)
1. **전문 읽기.** arXiv는 `pdf_url`을 받아 읽는다(`py`에 pypdf·fitz 있음, PDF는 `data/paperlab/cache/pdf/`에 둔다).
   SSRN은 스크립트 접근이 403이다. ego-browser 스킬로 `url`을 열어 본문 PDF를 읽어 본다. 권한 창·로그인 벽·봇 확인이 뜨면 우회하지 말고
   초록만으로 진행하고 설계도에 `source_depth: abstract`를 적는다(전문을 읽었으면 `source_depth: full`).
2. **설계도** `data/paperlab/specs/<slug>.yaml`을 예시와 같은 칸으로 쓴다: 수식, 변수, 진입, 청산, 필요 자료, 시간 단위,
   논문 표본 기간, 저자가 보고한 성과(`claim`, 논문에 없는 숫자는 쓰지 않는다), `adaptation`(논문과 다르게 한 점 전부, 특히 초록·본문에 없어 네가 정한 값).
   `extracted_by: codex-astra`. 논문 하나에 뚜렷이 다른 규칙이 둘이면 설계도를 둘로 나눈다(같은 `id`, 다른 `slug`).
3. **시험 가능 여부.** 아래면 `testable: false`와 `not_testable_reason`(한국어 한 줄)만 쓰고 끝낸다. 코드는 쓰지 않는다.
   - 무료 공개 자료로 재현 못 하는 입력(시점이 맞는 재무제표·애널리스트 추정치, 옵션 체인, 틱·호가, 유료 지수, 대차 비용)
   - 미국 밖 시장 전용이고 규칙을 미국 상장 종목·ETF로 옮기면 논문의 주장과 다른 것이 되는 경우
   - 수익이 전부 공매도에서 나오는 경우(사용자는 미국 주식 매수만 확인됨, 인버스 ETF는 가능)
   가격·거래량·ETF·VIX(`^VIX`)·금리 ETF 같은 일봉만으로 되면 시험 가능이다. 실적 발표일처럼 yfinance로 받을 수 있는 사건 자료는
   '그날 알 수 있었는지'를 설계도 변수 칸에 적고 써도 된다.
4. **전략 코드** `paperlab/strategies/<slug>.py`: `PARAMS`(논문 기본값), `NEIGHBORS`(설정값 이웃 4개 이상, 기본값의 ±20~50% 또는 논문의 민감도 값),
   `MIN_HISTORY`, `signal`, `reference_signal`.
   - `signal`은 그날 종가까지의 정보만 쓴다. 체결(다음 날 시가)·비용은 엔진이 한다. 월말 대신 `tools.month_start`(새 달 첫 거래일)를 쓴다.
   - `reference_signal`은 논문 수식을 날짜·종목 반복문으로 **한 줄씩 그대로** 옮긴다. `signal`을 부르거나 같은 벡터 코드를 복사하면 안 된다.
   - 롱숏 논문은 사용자가 살 수 있는 형태로 옮긴다: 매수 다리만 `long_only: true`로 두고 기준은 `equal_weight`(유니버스 같은 비중).
   - 유니버스: 미국 종목 횡단면 논문은 주 유니버스 `sp500`, 다른 종목 시험 `us_ai`(사용자 AI 233종목 중 미국 상장). ETF·지수 규칙은 논문의 ETF를 주로,
     성격이 비슷한 다른 ETF를 `alt_universe`로(`alt_params`·`alt_benchmark`로 역할을 바꾼다). 이름 목록은 `config.named_universe`.
   - 기준(`benchmark`): 종목 고르기는 `equal_weight`, 한 자산을 들고 나는 규칙은 그 자산 `ticker:<심볼>`.
5. **실행**(셋 다 통과해야 한다):
   `py -m paperlab spec-check <slug>` → `py -m paperlab verify <slug>`(수식=코드 200건 일치, 미래 정보 0건) → `py -m paperlab backtest <slug>`.
   verify가 실패하면 코드를 고친다. **백테스트 결과를 본 뒤에는 PARAMS·규칙·유니버스·기준을 바꾸지 않는다.** 버그 수정으로 바꿨으면
   `data/paperlab/astra/PROGRESS_<A|B>.md`에 무엇을 왜 바꿨는지 적는다. 판정(WORKS 등)은 엔진이 낸다. 손으로 고치지 않는다.

## 금지
- `paperlab/engine.py`, `evaluate.py`, `verify.py`, `config.py`의 기준값·판정 로직, `docs/`, `AGENTS.md`는 고치지 않는다.
  엔진에 버그나 꼭 필요한 기능이 있으면 고치지 말고 PROGRESS에 적고 worker_done에 보고한다. (`paperlab/tools.py`에 도구 함수 추가는 된다.)
- 다른 작업자의 설계도·전략 파일을 건드리지 않는다. git 커밋·푸시는 하지 않는다(Claude가 한다).
- 2025년 이전 성과로 전략을 고르거나 고치지 않는다. 가격 자료는 지표 준비용으로만 2022-01부터 받는다.
- 멈춤은 요청이 실제로 거부되는 사용량 한도 오류가 날 때만. 그 경우에도 그때까지의 논문별 상태를 PROGRESS에 적는다.

## 보고
`data/paperlab/astra/PROGRESS_<A|B>.md`에 논문별로 한 줄씩 계속 갱신한다: id · slug · 전문/초록 · 시험 가능 여부 · verify 결과 · 엔진 판정 · 비고.
끝나면 `worker_done`에 ① 논문별 표(위 칸) ② 전문을 못 읽은 논문과 이유 ③ 네가 정한 값이 판정을 좌우할 만한 논문 ④ 엔진 문제·제안을 적는다.
