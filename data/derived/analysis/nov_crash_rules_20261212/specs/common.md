# 작업자 공통 지시서 — 11월 폭락장·최근 구간 규칙 점검 (2026-12-12, 조정자 Claude)

## 먼저 읽을 것

1. `AGENTS.md`(연구 보고 규칙, 공동 작업 규칙)
2. `data/derived/analysis/nov_crash_rules_20261212/PROTOCOL.md`: 구간·지표·순위·재현 관문·결과 형식이 모두 여기 있다. 그대로 따른다.
3. 맡은 계열의 재시험 지시서와 코드
   - `data/derived/analysis/raw_rescan_20261211/specs/p2_<계열>.md`
   - `data/derived/analysis/raw_rescan_20261211/cands/p2_<계열>_code/` 또는 `cands/<id>/code/`
   - 결과는 `cands/<id>/results/result.json`
4. 원장 재현 예: `data/derived/analysis/raw_rescan_20261211/verify/three_rules.py`의 `ledger_sma5`·`ledger_gap3`·`ledger_b50`, 그리고 `pick`·`stamp`.

## 순서

1. 규칙마다 7/1~자료 끝 원장을 만든다. 기존 코드를 import해서 기본 설정으로 돌린다.
2. **재현 관문:** 거래 수와 누적이 `result.json` 기본값과 같은지 확인한다(누적 차이 1e-9 이하).
   - 다르면 원인을 찾는다. 끝내 못 맞추면 `baseline_check.match=false`와 차이를 적고 다음 규칙으로 간다.
3. 원장을 진입 시각(뉴욕) 기준으로 자른다.
   - 폭락 C: 2026-10-29 16:00 ~ 2026-11-20 16:00
   - 최근 R: 2026-11-20 16:00 ~ 자료 끝
   - 합 C+R
4. 구간마다 PROTOCOL §3 지표를 낸다.
   - 한 자리 복리, 비용 0%다.
   - 편도 0.1%·0.25%는 C+R만 낸다. 수익 r을 (1+r)×(1−c)/(1+c)−1로 바꿔 계산한다.
5. 자료 끝에 열린 거래는 `open_at_end`에 적는다. 누적에는 넣지 않는다.
6. `results/<id>.json`, `results/ledgers/<id>.csv`, `results/<작업자>_summary.json`을 쓴다.
   - 시각은 뉴욕과 한국 둘 다 적는다. 진입 시간대 구분은 다음과 같다(뉴욕 기준).
     - 주간거래: 20:00~04:00
     - 프리장: 04:00~09:30
     - 정규장: 09:30~16:00
     - 애프터: 16:00~20:00
7. 같은 입력으로 다시 돌려 숫자가 같은지 한 번 확인한다.

## 보고 (worker_done)

1. 규칙별 재현 결과: 맞음 또는 다름, 다르면 차이와 원인
2. 규칙별 표: C·R·C+R의 거래 수·누적, 최고 거래를 뺀 C+R 누적, 자격 여부
3. 묶음 안 1위와 근거 2~3줄
4. 못 한 것과 이유
5. 만든 파일 목록

## 하지 않는 것

- 새 설정 탐색(격자), 다른 연구 폴더·docs·gbrc·desk·AGENTS.md 수정, git add·commit·push
- 매수 추천·주문 계산
- 사용량 한도 오류로 요청이 실제로 거부될 때만 멈춘다. 그 밖에는 끝까지 한다.
