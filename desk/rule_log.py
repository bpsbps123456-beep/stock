"""실전 주문 규칙 변경 기록(2026-12-09 사용자 "1·2·3번 다 진행해요", 지난 S&P 500 프로젝트 교훈 3번).

왜: 지난 S&P 500 섹터 회전 프로젝트는 자체 감사가 '연구만 유지'라고 한 지 13.5시간 뒤, 그리고 정책상 그림자 3개월을
1~3일로 줄여 실전 규칙을 바꿨다(07-29~10-05 −11.25%). GBRC도 2026-11-20~12-08 사이 실전 규칙을 세 번 바꿨는데
세 번 모두 새 판의 전방 기록이 없었다.

규칙: 데스크 실전 주문 규칙(아래 fingerprint가 보는 값)을 바꾸려면 RECORDS 맨 끝에 기록 한 줄을 먼저 더한다.
`tests/test_desk_rule_log.py`가 현재 코드 값과 마지막 기록의 fingerprint가 다르면, 또는 필수 칸이 비면 실패한다.
값을 그대로 비교하는 행동 점검이다(파일 해시 고정이 아니다). 사람 읽는 서술은 docs/operations_changelog.md에 함께 쓴다.
"""
from __future__ import annotations

FIELDS = (
    "date",               # 시행일
    "change",             # 무엇을 바꿨나
    "user_decision",      # 사용자 결정 원문 요지
    "rebuttal",           # 마지막 반박·재측정 판정
    "gates",              # 연도 내 전방·관문 결과(통과하지 못한 것 포함)
    "full_2026",          # 2026 전체 숫자(비용 기준 표시)
    "latest_quarter",     # 가장 최근 분기 숫자(없으면 '미측정'이라고 쓴다)
    "search_generation",  # 시험한 설정 수와 같은 2026 창에서 몇 번째 탐색인가
    "paper_gate_skipped", # 건너뛴 종이 기록·그림자 관문(없으면 '없음')
    "doc",                # 근거 문서
    "fingerprint",        # 바꾼 뒤 실전 값
)


def fingerprint() -> dict:
    """지금 코드의 실전 주문 규칙 값."""
    from dataclasses import asdict
    from . import config, daily_allocation, daily_defense, finviz_switch
    return {
        "order_rule": daily_allocation.ORDER_RULE_NAME,
        "weekly_rule": dict(config.RULE),
        "switch_sma": finviz_switch.SWITCH_SMA,
        "basket_source": daily_defense.SOURCE,
        "basket_screen": asdict(daily_defense.RULE),
        "allocation": asdict(daily_allocation.RULE),
    }


RECORDS = [
    {
        "date": "2026-11-20",
        "change": "주문 초안 기본값을 SOXX 100일선 전환(위면 주간 7종목, 아래면 월초 FINVIZ 재무 강화 바구니)으로",
        "user_decision": "재무 조건을 강화한 FINVIZ 전환 전략을 수동 주문 초안의 기본값으로 선택(종이 기록 없이)",
        "rebuttal": "11/21 재측정: 끝난 대피 4번 합 −6.5%, 이득은 열린 10/13 대피 하나. 12/8 7월 이후 재검증: 끝난 대피 3번 −8.26%(하루 지연 −0.45%)",
        "gates": "2026 상반기 100일선 아래가 2일뿐이라 연도 내 전방 검증 불가. 표본 안 서술만 있음",
        "full_2026": "원화·편도 0.1% 1/2~11/19 전환 +169.4% 대 주간 모델만 +135.0%",
        "latest_quarter": "10/1→12/8 +6.70% 대 TIME −28.43%(비용 0%, 12/8 재검증, 채택 전 구간 포함)",
        "search_generation": "FINVIZ 재무 조건 결과 170개에서 선택 · 같은 2026 창 탐색 4세대째(#774 격자 → 반도체 50% → FINVIZ 전환)",
        "paper_gate_skipped": "종이 기록 없이 즉시 기본값",
        "doc": "docs/operations_changelog.md 2026-11-20 · data/derived/analysis/desk_etf_validation_20261121/report.md",
        "fingerprint": {
            "order_rule": "SOXX 100일선 · 주간 TIME / 월간 FINVIZ",
            "weekly_rule": {"lookback": 120, "n": 7, "buffer": 5, "stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50},
            "switch_sma": 100,
            "basket_source": "finviz_close",
            "basket_screen": {"short": 20, "medium": 50, "long": 200, "cur_ratio_min": 1.5, "debt_eq_max": 0.5},
        },
    },
    {
        "date": "2026-11-21",
        "change": "주간 7종목 순위 점수를 120일 수익률에서 60일 잔차 모멘텀(QQQ 영향 제거)으로",
        "user_decision": "종이 기록 대신 즉시 교체를 고름",
        "rebuttal": "독립 재계산·회의적 감사 통과. 2025 하반기 보조에서는 우위가 일관되지 않음(장세 전환 위험)",
        "gates": "상반기 선택·하반기 확인·지연·비용 기준을 넘은 유일한 설정. 단 하반기도 손실(−14.2%)",
        "full_2026": "USD 데스크 구조 +167.5%(이전 +127.4%), 최대 낙폭 −21.2%",
        "latest_quarter": "미측정(하반기 −14.2%, 이전 규칙 −26.9%만 보고)",
        "search_generation": "설정 10,004개 · 같은 2026 창 탐색 5세대째",
        "paper_gate_skipped": "종이 기록(전방 관찰) 건너뜀",
        "doc": "docs/operations_changelog.md 2026-11-21 · data/derived/analysis/momentum_variants_20261120/",
        "fingerprint": {
            "order_rule": "SOXX 100일선 · 주간 TIME / 월간 FINVIZ",
            "weekly_rule": {"score": "res", "lookback": 60, "n": 7, "buffer": 5, "stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50},
            "switch_sma": 100,
            "basket_source": "finviz_close",
            "basket_screen": {"short": 20, "medium": 50, "long": 200, "cur_ratio_min": 1.5, "debt_eq_max": 0.5},
        },
    },
    {
        "date": "2026-12-08",
        "change": "월초 방어 바구니를 FINVIZ 웹 수집에서 미국 전종목 자체 스크리너(Nasdaq·Alpaca SIP·SEC·Yahoo 13F)로",
        "user_decision": "FINVIZ에 의존하지 않고 미국 전종목을 직접 거르기로(\"그래요 그렇게해요\")",
        "rebuttal": "2026-11 대조 5/7 일치·공통 종목 순위 100% 일치. 12월 명단은 12/8에 늦게 만들어 최신 13F를 써서 사후 재구성(12/9 전방 채점 제외)",
        "gates": "같은 조건식의 자료원 교체라 규칙 판정 연구 없음. 13F 기관보유는 시점 자료가 없어 최신값 사용",
        "full_2026": "미측정(자료원 교체)",
        "latest_quarter": "미측정(자료원 교체)",
        "search_generation": "새 탐색 없음(FINVIZ 조건식 그대로)",
        "paper_gate_skipped": "종이 기록 없이 즉시 실전 바구니로 사용. 12월 바구니는 전방 채점에서 뺌(2026-12-09 사용자 결정)",
        "doc": "docs/operations_changelog.md 2026-12-08 'FINVIZ 의존 제거' · desk/defensive_screener.py",
        "fingerprint": {
            "order_rule": "SOXX 100일선 · 주간 TIME / 월간 FINVIZ",
            "weekly_rule": {"score": "res", "lookback": 60, "n": 7, "buffer": 5, "stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50},
            "switch_sma": 100,
            "basket_source": "self_screen_sip_sec",
            "basket_screen": {"short": 20, "medium": 50, "long": 200, "cur_ratio_min": 1.5, "debt_eq_max": 0.5},
        },
    },
    {
        "date": "2026-12-14",
        "change": "SOXX 100일선 미만 구간을 매일 점검하는 하루·3일 상대거래량 결합 5개와 변동성 1배 전량 익절로 교체",
        "user_decision": "매일 점검을 기본으로 배수를 세밀하게 비교해 확정하고 기본 데스크에 넣기로 요청. 모델과 배수는 연구 기준으로 선정",
        "rebuttal": "호가 11/2~12/11 +14.31%, 최대낙폭 −6.44%. 현금 출발 +8.66%, 첫 돌파 분 매수호가 확인 +11.69%. 0.95배와 차이 0.04%p",
        "gates": "10~11월 선택 후 12월 전환 +1.77% 대 익절 없음 +1.64%. 이동 전방 11월 이후 +10.34% 대 +10.75%. 반복 검증 우위 미확정",
        "full_2026": "연초부터 미측정(6월 말 종목군). 7/1~12/11 원화 호가 비용 0% −9.60%",
        "latest_quarter": "10/1~12/11 원화 호가 비용 0% +24.28% 대 같은 결합 모델 익절 없음 +22.89%",
        "search_generation": "2개 선발법 × (81배수 + 4대조) 170개 · 같은 창 30세대 · 호가 하반기 PBO 91%, 유효 1개, DSR 미정의",
        "paper_gate_skipped": "사용자 요청으로 신규 종이 성적을 기다리지 않고 12/14부터 수동 초안에 적용. 30·40·175 관찰과 과거 원장은 유지",
        "doc": "docs/desk_system.md §3.3 · data/derived/analysis/desk_vol_daily_20261214/report.md",
        "fingerprint": {
            "order_rule": "SOXX 100일선 · 주간 TIME 7 / 매일 결합 5 · 변동성 1배",
            "weekly_rule": {"score": "res", "lookback": 60, "n": 7, "buffer": 5, "stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50},
            "switch_sma": 100,
            "basket_source": "sp500_20260630_sip",
            "basket_screen": {
                "effective": "2026-12-14", "screen": "pair", "days": 1, "fast": 1, "base": 63,
                "slow": 3, "slow_base": 60, "rank_offset": 7, "n": 5, "retain": 25, "sector_limit": 2,
                "stock_cap": 0.25, "min_price": 10, "min_dollars": 50000000, "min_vol": 0.006,
                "window": 20, "multiplier": 1.0, "floor": 0.01, "ceiling": 0.12, "exit": "day_full",
            },
        },
    },
    {
        "date": "2026-12-28",
        "change": "방어 구간에 결합 5종목을 추적하고 명단 교체일에 그 안의 다섯째만 비워 상위 4개에 각 25% 배분",
        "user_decision": "12/27 사용자 교체 지시. 첫째·다섯째 중 선택은 Claude와 상의해 반영하도록 위임",
        "rebuttal": "12/17 개장 전 1·2위가 재구성과 반대. 12/14~24 원장가 첫째 제외 +5.07%, 다섯째 +6.26%, 종전 +5.22%. Opus 5.6 Max 재검토 후 다섯째 선택",
        "gates": "7~11월 수익 선발은 첫째. 12월 중간가 순위 보정 첫째 +11.88%, 다섯째 +13.53%. 11월 이후 다섯째 +27.94%, 낙폭 −8.03%로 종전 −5.92%보다 깊음. 표본 밖 우위 미확정",
        "full_2026": "연초부터 미측정(6월 말 종목군). 7/1~12/24 원화 중간가 비용 0% +3.41%, 종전 +1.39%",
        "latest_quarter": "10/1~12/24 원화 중간가 비용 0% +36.78%, 종전 +36.66%. 양방향 호가 +23.41%, 종전 +24.25%",
        "search_generation": "같은 창 38세대 40개 중 두 기존 배분 재검산. 원 연구 11월 이후 중간가 PBO 61%·유효 1/40·DSR 미정의, 종전 대비 PBO 40%·17/39·다섯째 DSR 0.13",
        "paper_gate_skipped": "사용자 요청으로 신규 전방 종이 기록을 기다리지 않고 12/28부터 수동 초안·가정 계좌에 적용. 과거 명단·익절·원장과 멈춤 기준은 유지",
        "doc": "docs/desk_system.md §3.3 · data/derived/analysis/desk_equal_20261227/decision/report.md",
        "fingerprint": {
            "order_rule": "SOXX 100일선 · 주간 TIME 7 / 방어 5종목 추적 · 상위 4종목 각 25% · 변동성 1배",
            "weekly_rule": {"score": "res", "lookback": 60, "n": 7, "buffer": 5, "stock_cap": 0.25, "sector_cap": 0.60, "semis_cap": 0.50},
            "switch_sma": 100,
            "basket_source": "sp500_20260630_sip",
            "basket_screen": {
                "effective": "2026-12-14", "screen": "pair", "days": 1, "fast": 1, "base": 63,
                "slow": 3, "slow_base": 60, "rank_offset": 7, "n": 5, "retain": 25, "sector_limit": 2,
                "stock_cap": 0.25, "min_price": 10, "min_dollars": 50000000, "min_vol": 0.006,
                "window": 20, "multiplier": 1.0, "floor": 0.01, "ceiling": 0.12, "exit": "day_full",
            },
            "allocation": {"effective": "2026-12-28", "exclude": 5, "weight": 0.25},
        },
    },
]
