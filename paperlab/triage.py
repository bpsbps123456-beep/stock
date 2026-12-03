"""초록 1차 선별. 단어 규칙으로 명백한 비대상을 먼저 버리고, 남은 것만 사람·AI 판정 줄에 세운다.

단어 규칙은 '버릴 것을 줄이는' 용도다. 살릴지 말지의 최종 판정은 초록을 읽은 판정 파일
(data/paperlab/triage/*.jsonl, 한 줄에 {"id", "keep", "reason", "rule_hint"})이 정한다.
"""

from __future__ import annotations

import json
import re

from . import config

STRONG = ("trading strategy", "trading strategies", "trading rule", "long-short", "long short", "sharpe",
          "outperform", "abnormal return", "excess return", "predicts return", "predict return",
          "return predictab", "predictability", "anomal", "profitab", "market timing", "momentum",
          "reversal", "backtest", "out-of-sample", "alpha", "risk-adjusted", "portfolio sort",
          "cross-section of", "drift", "overnight return", "trend-following", "trend following",
          "mean-reversion", "mean reversion", "pairs trading", "statistical arbitrage")
ASSET = ("stock", "equit", "etf", "futures", "index", "option", "nasdaq", "s&p", "treasur", "volatility")
WEAK = ("portfolio", "signal", "factor", "returns", "forecast", "transaction cost", "rebalanc", "hedg")
NEGATIVE = ("option pricing", "calibration", "limit order book simulat", "market making", "optimal execution",
            "credit risk", "insurance", "actuar", "stochastic control", "viscosity", "survey of", "a survey",
            "systemic risk", "bank ", "monetary policy", "central bank", "blockchain protocol", "defi",
            "llm agent", "multi-agent", "pricing kernel", "term structure model")


def score(record: dict) -> dict:
    """단어 점수. 통과 조건: 강한 단어 1개 이상 + 자산 단어 1개 이상 + 점수 3 이상."""
    text = f"{record.get('title', '')} {record.get('abstract', '')}".lower()
    strong = sorted({w for w in STRONG if w in text})
    asset = sorted({w for w in ASSET if w in text})
    weak = sorted({w for w in WEAK if w in text})
    negative = sorted({w for w in NEGATIVE if w in text})
    value = 2 * len(strong) + len(weak) + min(len(asset), 2) - 2 * len(negative)
    return {"score": value, "strong": strong, "negative": negative,
            "pass": bool(strong) and bool(asset) and value >= 3 and bool(record.get("abstract"))}


def load_decisions() -> dict[str, dict]:
    """판정 파일을 모두 읽는다. 같은 논문이 여러 번 나오면 마지막 줄이 이긴다."""
    out: dict[str, dict] = {}
    if not config.TRIAGE.exists():
        return out
    for path in sorted(config.TRIAGE.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row.get("keep"), bool) or not row.get("id"):
                raise ValueError(f"{path.name}: id와 keep(true/false)가 필요하다: {line[:80]}")
            out[row["id"]] = row
    return out


_SLUG = re.compile(r"[^a-z0-9]+")


def slugify(title: str, limit: int = 40) -> str:
    return _SLUG.sub("_", title.lower()).strip("_")[:limit].rstrip("_")
