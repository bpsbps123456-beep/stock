"""논문별 전략 코드. 파일 하나가 설계도 하나(data/paperlab/specs/<slug>.yaml)와 짝이다.

규격(docs/paper_lab.md §3):
- PARAMS: 논문 기본 설정값
- NEIGHBORS: 설정값을 조금 바꾼 이웃 4개 이상(스트레스 테스트)
- MIN_HISTORY: 신호가 나오기까지 필요한 거래일 수(검증용 무작위 자료 길이)
- signal(panel, params) -> 날짜 x 종목 비중. 그날 종가까지의 정보만 쓴다. 체결은 엔진이 다음 날 시가로 한다.
- reference_signal(panel, params): 논문 수식을 한 줄씩 옮긴 느린 구현. signal과 결과가 같아야 한다.
"""
