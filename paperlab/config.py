"""논문 전략 검증기의 경로와 고정 기준. 기준의 근거는 docs/paper_lab.md에 적는다."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "paperlab"
INBOX = DATA / "inbox"            # 수집 원본(날짜별 jsonl, 고치지 않는다)
STATE = DATA / "state.json"       # 논문별 단계
TRIAGE = DATA / "triage"          # 초록 선별 판정(에이전트가 쓴다)
SPECS = DATA / "specs"            # 논문별 전략 설계도(YAML)
RESULTS = DATA / "results"        # 전략별 백테스트 결과(json)
REPORTS = DATA / "reports"        # 아침 보고서
CACHE = DATA / "cache"            # 가격·PDF 캐시(Git 제외)
LEDGER = DATA / "paper_ledger.json"

USER_AGENT = "paperlab/0.1 (research reader)"   # 개인 연락처를 넣지 않는다

# --- 수집 -----------------------------------------------------------------
ARXIV_CATEGORIES = ("q-fin.TR", "q-fin.PM", "q-fin.ST", "q-fin.CP", "q-fin.GN", "q-fin.RM")
SSRN_QUERIES = (
    "trading strategy returns", "stock return predictability", "momentum reversal stocks",
    "cross-section of stock returns anomaly", "market timing volatility", "technical analysis trading rule",
    "portfolio backtest out-of-sample", "option implied stock returns", "leveraged ETF returns",
    "intraday returns overnight", "earnings announcement drift",
)
FIRST_FETCH_DAYS = 30

# --- 평가 구간(2026년만 평가, 그 전 자료는 지표 준비용) ------------------------
PRICE_START = "2022-01-03"      # 36개월 지표까지 준비할 수 있게 넉넉히 받는다
EVAL_START = "2026-01-01"
EVAL_END = "2027-01-01"         # 이 날 전까지만 평가한다(해가 바뀐 뒤 다시 돌려도 2026년만)
HALF_SPLIT = "2026-07-01"
RECENT_START = "2026-10-01"       # 가장 최근 분기

# 급락 건: SOXX 종가 고점 -> QQQ·SOXX 공통 종가 저점. 전략을 돌리기 전에 가격만 보고 고정했다(2026-12-04).
CRASHES = (
    {"key": "4월(3/30 저점)", "peak": "2026-02-25", "trough": "2026-03-30"},
    {"key": "7월(7/29 저점)", "peak": "2026-06-22", "trough": "2026-07-29"},
    {"key": "11월(11/20 저점)", "peak": "2026-10-05", "trough": "2026-11-20"},
)
REBOUND_DAYS = 10

# --- 비용 ------------------------------------------------------------------
# 판정은 비용 0%다(AGENTS.md 연구 보고 규칙 '거래 조건', 수수료 0원 docs/desk_system.md §1,
# 2026-12-10 사용자 "paperlab 비용도 0%로 맞춰요"). 호가 스프레드 한쪽 0.10%는 민감도 칸으로만 보이고 판정에 쓰지 않는다.
# 그 전(2026-12-04~12-09)에는 한쪽 0.05% 본값 + '비용 2배(0.10%)' 관문이었다.
COST_PER_SIDE = 0.0
SENSITIVITY_COST = 0.001

# --- 판정 기준(사전 고정) ---------------------------------------------------
NEIGHBOR_PASS_SHARE = 0.60
BOOTSTRAP_P = 0.10
BOOTSTRAP_N = 2000
BOOTSTRAP_BLOCK = 5
CRASH_PASS_MIN = 2                # 급락 3건 중 기준 이상이어야 하는 건수
BEST_WEEKS_DROPPED = 3            # '최고 3주 빼기' 관문: 초과가 가장 컸던 주 수(2026-12-09)

# --- 유니버스 ---------------------------------------------------------------
SECTOR_ETF = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]
INDEX_ETF = ["SPY", "QQQ", "IWM", "DIA", "SOXX", "SMH"]
ASSET_ETF = ["SPY", "QQQ", "IWM", "EFA", "EEM", "TLT", "IEF", "LQD", "HYG", "GLD", "SLV", "USO", "DBC", "VNQ", "UUP"]
MEGA_CAP = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "AVGO", "TSLA", "BRK-B", "LLY", "JPM", "V",
            "WMT", "XOM", "UNH", "MA", "ORCL", "COST", "NFLX", "JNJ", "PG", "HD", "ABBV", "BAC", "KO",
            "AMD", "CRM", "CSCO", "PLTR", "MU"]
LEVERAGED = ["SOXL", "SOXS", "TQQQ", "SQQQ", "UPRO", "SPXU", "TECL", "TECS"]


def named_universe(name: str) -> list[str]:
    """이름으로 종목 묶음을 돌려준다. us_ai는 watchlist.AI_UNIVERSE의 미국 상장 종목이다."""
    if name == "us_ai":
        import watchlist
        syms = [s for subs in watchlist.AI_UNIVERSE.values() for group in subs.values() for s in group]
        return sorted({s for s in syms if "." not in s})
    if name == "sp500":
        lines = (ROOT / "paperlab" / "universes" / "sp500.txt").read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    table = {"sector_etf": SECTOR_ETF, "index_etf": INDEX_ETF, "asset_etf": ASSET_ETF,
             "mega_cap": MEGA_CAP, "leveraged": LEVERAGED}
    if name not in table:
        raise KeyError(f"알 수 없는 유니버스: {name}")
    return list(table[name])
