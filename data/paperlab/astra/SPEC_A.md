논문 전략 검증기 작업자 A다. 저장소 `C:/Users/geunt/OneDrive/Desktop/주식`에서 `data/paperlab/astra/BRIEF.md`를 끝까지 읽고 그대로 수행한다.
네 배정은 `data/paperlab/astra/batch_A.json`의 논문 11편이고, 진행 기록은 `data/paperlab/astra/PROGRESS_A.md`에 쓴다.
쓸 수 있는 곳: `data/paperlab/specs/<slug>.yaml`, `paperlab/strategies/<slug>.py`, `paperlab/tools.py`(도구 추가만), `data/paperlab/astra/PROGRESS_A.md`, `data/paperlab/cache/`.
`data/paperlab/results/`는 `py -m paperlab backtest <slug>`가 쓴다. 그 밖의 파일은 고치지 않고, git 커밋·푸시를 하지 않는다. 한국어로 기록한다.
완료 증거: 논문 11편 각각에 설계도가 있고, 시험 가능한 것은 spec-check·verify·backtest를 통과해 `data/paperlab/results/<slug>.json`이 있다.
Placement: this machine (local), the user named it.
