# 뉴스 충격 브리핑 자동화 지시문 (매일 07:20 KST)

이 작업은 Path-Q(`docs/desk_system.md` §13.8)다. 클라우드 세션이면 `py` 대신 `python3`를 쓴다. 다음 순서를 빠짐없이 수행한다.

1. `AGENTS.md`와 `docs/desk_system.md` §13.8을 읽는다. 사건 기준·테마 메뉴·잠금 규칙은 그 절과 `desk/shock.py`의 `THEMES`·`REQUIRED`·`OPTIONAL`을 따른다.
2. `AGENTS.md` 공동 작업 규칙대로 `git status --short`를 확인하고 `git pull --ff-only origin master`로 받는다.
3. 패키지가 없으면 `python3 -m pip install -q -e .`로 설치한다. 그다음 `python3 -m desk shock check`를 실행한다. 실패하면(Yahoo 차단) 뉴스 기록은 그대로 하되, 보고 첫 줄 아래에 "시세 차단: 조건·채점은 시세가 되는 세션의 `fill`·`report` 대기"라고 적는다.
4. `python3 -m desk shock show`로 이미 기록된 뉴스를 본다. 같은 사건(같은 원자료)을 다시 넣지 않는다.
5. 지난 24~36시간(직전 실행 이후)에 처음 공개된 굵직한 테마 뉴스를 찾는다. 웹 검색은 10회 이하로 한다. 순서는 반도체·메모리 → 빅테크·소프트웨어·AI 인프라(자금·데이터센터) → 크립토 → 거시·지정학(관세·연준·전쟁) → 기타 테마(양자·전력·테슬라·바이오)다.
   - 넣는 것: 정책·규제·수출통제, 회사 발표, 연구 발표, 해킹·사고, 자금·신용 사건, 중앙은행·지표 서프라이즈, 지정학 행동, 유명인의 새 사실 공개(공매도 공개 등), 기존 사업을 위협하는 신제품.
   - 넣지 않는 것: 가격 움직임만 다룬 기사, 정기 실적 발표, 애널리스트 의견·목표가 변경, 확인되지 않은 소문.
   - 포함 여부를 가격이 이미 빠졌는지로 정하지 않는다. 심각도(3~5)는 내용만 보고 정한다. 기사에 가격 반응이 실렸으면 `price_reaction_in_sources: true`로 적기만 한다.
   - 공개 시각은 최초 공개(보도자료·공식 게시·첫 통신 기사) 기준 UTC로 적는다. `et_date`는 그 시각의 뉴욕 날짜와 같아야 한다.
   - 시각을 확인하지 못하면 `time_precision: "date_only"`로 하고 `et_date`에 미국 동부 날짜를 쓴다. `first_public_utc`는 `<et_date>T12:00:00Z`로 둔다(타이밍 계산에 쓰이지 않음).
   - 악재가 중심이다. 굵직한 호재는 비교용으로 `direction: "positive"`로 넣을 수 있다.
6. 사건이 있으면 저장소 밖 임시 경로(예: `/tmp/shock_YYYYMMDD.json`)에 `{"events": [...]}`를 쓴다.
   - 필드는 `REQUIRED`가 전부이고, 필요하면 `OPTIONAL` 필드만 더한다. 모르는 필드는 거부된다.
   - id는 `YYYYMMDD-짧은영문`, theme은 `THEMES` 키다. OTHER는 `other_proxy`(미국 상장 종목 코드 문자열)가 필요하다.
   - 쓴 뒤 `python3 -m desk shock add <경로>`를 실행한다. 기록 시각·조건·해시는 명령이 붙인다. 오류가 나면 입력을 고쳐 다시 넣고, 이미 잠긴 기록은 고치지 않는다.
7. `python3 -m desk shock fill`, 이어서 `python3 -m desk shock report --days 2`를 실행한다.
8. 바뀐 파일만 커밋한다. 대상은 `data/news_evidence/shock_paper.json`과 `data/news_evidence/shock_scores.json` 중 바뀐 것이다.
   - `git add <바뀐 경로>` → `git commit -m "data: YYYY-MM-DD 뉴스 충격 기록 (claude)" -- <바뀐 경로>`.
   - 클라우드 세션이면 지정 브랜치에 푸시한 뒤 `git push origin HEAD:master`로 합친다. 거부되면 `git pull --rebase origin master` 뒤 다시 올린다. 강제 푸시는 쓰지 않는다.
9. 한국어로 짧게 보고한다. 첫 줄은 "오늘 핵심 악재 N건(후보 조건 M건)" 또는 "신규 없음"이다.
   - 표 하나: 뉴스, 테마, 왜 중요한지 한 줄, 테마 50일선 위치, VIX, 후보 여부, 해당 인버스 ETF.
   - `report`의 채점 표를 그대로 붙인다.
   - 끝에 한 줄: "종이 기록용이며 매수 추천·주문 수량이 아니다. 후보 조건은 2026 사후 탐색에서 나온 미확인 가설이다."
   - 마지막에 `AGENTS.md` Gate C 자기검증 블록을 붙인다.
