"""나스닥 가속 탭의 '상위 20 — 무슨 회사·최근 뉴스' 카드(docs/desk_system.md §19.1, 2026-12-19 사용자 요청).

화면 표시 전용이다. 가속 순위·잠금·채점·기록(desk/semi_accel.py)에 쓰지 않고, 뉴스를 못 받아도 탭의 다른 칸은 그대로다.
- 무슨 회사: watchlist.COMPANY_PROFILES의 업종·한 줄 설명. 없으면 나스닥 상장 목록 이름만 보이고 '설명 미등록'으로 둔다.
- 최근 뉴스: Alpaca 뉴스 API(/v1beta1/news, 5분봉과 같은 데이터 키). 창은 결정일 t의 두 세션 전(t−2) 마감부터 지금까지다
  (가속은 t−1·t 두 세션의 상대강도로 정해진다). 결정일 종가 뒤 기사는 '결정 뒤'로 표시한다(그날 순위의 원인이 아니다).
- 거름: 티커만 겹친 다른 회사 기사(2026-12-18 AAL에 Anglo American, ANT에 Anteros Metals)는 제목·요약에 회사 이름이나
  별칭이 없으면 뺀다. 여러 종목 묶음 기사(종목 7개 이상)는 제목에 이름이 있을 때만 남긴다.
- 꼬리표: 영어 제목을 낱말 규칙(RULES)으로 한국어 꼬리표(실적·목표가 상향·수주 등)와 호재·악재·중립으로 나눈다.
  번역하지 않고 원문 제목을 그대로 보인다. 규칙은 참고용이며 오른 이유를 확정하지 않는다.
- 업종 흐름: 상위 20 안에서 같은 업종이 2종목 이상이면 묶어 보인다(동반 강세인지 개별 재료인지 가늠).
"""

from __future__ import annotations

import re
import threading
import time as _time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd

import watchlist

from . import config
from . import semi_accel as sa
from .common import read_cache, write_atomic

TOP_N = 20                     # 뉴스·업종 흐름을 붙이는 순위(사용자: "적어도 상위 20개까지")
PER_TICKER = 3                 # 종목마다 보이는 기사 수
MAX_TICKERS = 150              # 설명만 붙이는 전체 순위 상한(나스닥 상위 100 + 여유)
NEWS_URL = "https://data.alpaca.markets/v1beta1/news"
PAGE = 50                      # Alpaca 한 쪽 최대
MAX_PAGES = 12                 # 20종목 × 4~5일이면 2026-12-18 기준 3~4쪽
TTL = 30 * 60                  # 뉴스 캐시 수명(초)
ROUNDUP = 7                    # 종목이 이만큼 이상 붙은 기사는 묶음 기사로 본다
SOURCE = "Alpaca 뉴스"
FOLDER = config.record_dir(sa.FOLDER / "cache" / "context")   # 결정일별 뉴스 원문(Git 제외)

_LOCK = threading.Lock()
_TICKER = re.compile(r"^[A-Z][A-Z0-9.]{0,6}$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ── 꼬리표 규칙 ───────────────────────────────────────────────────────────────
# 위에서부터 처음 맞는 규칙이 기사의 대표 꼬리표다(순서가 우선순위). 영어 제목에만 건다.
# tone: pos = 호재, neg = 악재, neu = 중립. '목표가'는 숫자·동사로 방향을 정한다(_target_move).
_EARN = r"(estimates?|expectations?|consensus|forecasts?|EPS|revenue|earnings|results|quarter|Q[1-4])"
RULES: tuple[tuple[str, str, re.Pattern], ...] = tuple((tag, tone, re.compile(rx, re.I)) for tag, tone, rx in (
    ("실적 일정", "neu", r"conference call|to (report|announce) .{0,40}(results|earnings)|earnings date|will report"),
    ("실적 호조", "pos", rf"\b(beats?|tops?|exceeds?|surpass\w*|crush\w*)\b.{{0,40}}\b{_EARN}|\brecord (quarter|revenue|results|sales)"),
    ("실적 부진", "neg", rf"\b(miss(es|ed)?|falls? short|trails?)\b.{{0,40}}\b{_EARN}|\bbelow (estimates|expectations)"),
    ("가이던스 상향", "pos", r"\b(raises?|raised|lifts?|boosts?|ups|hikes?)\b.{0,40}\b(guidance|outlook|forecast)"),
    ("가이던스 하향", "neg", r"\b(cuts?|lowers?|slash\w*|reduces?|trims?)\b.{0,40}\b(guidance|outlook|forecast)"),
    ("실적 발표", "neu", r"\b(earnings|quarterly results|financial results|(first|second|third|fourth)[- ]quarter|Q[1-4] (results|revenue|earnings|sales))\b"),
    ("등급 상향", "pos", r"\bupgrad"),
    ("등급 하향", "neg", r"\bdowngrad"),
    ("목표가", "neu", r"price target|\bPT\b"),
    ("매수 의견 개시", "pos", r"\b(initiat|start|resum|assum)\w*\b.{0,50}\b(buy|outperform|overweight)"),
    ("커버리지 개시", "neu", r"\b(initiat|start|resum|assum)\w* .{0,20}coverage"),
    ("매수 의견 유지", "neu", r"\b(maintain|reiterat|reaffirm)\w*\b.{0,40}\b(buy|outperform|overweight)"),
    ("보조금·지원", "pos", r"\b(grants?|subsid\w*|funding award)\b"),
    ("수주·계약", "pos", r"\b(contracts?|awarded|awards?|wins?|won|selected|orders? (for|from|worth)|purchase agreement|supply agreement|deal with|adopt\w*)\b"),
    ("인수·합병", "neu", r"\b(acqui\w*|merger|merges?|takeover|buyout|to buy|bid for)\b"),
    ("규제·소송", "neg", r"\b(investigat\w*|probe|lawsuit|sues?|sued|charges?|antitrust|subpoena|class action|penalt\w*|fined?)\b"),
    ("사고·보안", "neg", r"\b(incidents?|breach\w*|hack\w*|cyberattacks?|collision|crash\w*|recalls?|outages?|halts?|suspend\w*)\b"),
    ("내부자 매도", "neg", r"\b(insiders?|directors?|officers?|CEO|CFO|executives?|vice president|president|chairman|founder)\b.{0,60}\b(sells?|sold|sale)\b|\bshare sale\b"),
    ("내부자 매수", "pos", r"\b(insiders?|directors?|officers?|CEO|CFO|chairman)\b.{0,60}\b(buys?|bought|purchases?)\b"),
    ("자금 조달", "neu", r"\b(offering|convertible|private placement|financing|notes due)\b|\braise[sd]?\b.{0,20}\$"),
    ("지수 편입", "pos", r"S&P 500|Nasdaq-100|added to .{0,30}index|join\w* .{0,30}index"),
    ("자사주 매입", "pos", r"\b(buyback|repurchase)"),
    ("승인", "pos", r"\b(FDA|approv\w*|clearance|authoriz\w*)\b"),
    ("제휴", "pos", r"\b(partner\w*|collaborat\w*|teams? up|alliance|integrat\w*|joins forces)\b"),
    ("신제품·출시", "pos", r"\b(launch\w*|introduc\w*|unveil\w*|debut\w*|rolls? out|expands?)\b"),
    ("배당", "neu", r"\bdividend"),
    ("주가 상승", "pos", r"\b(shares?|stock)\b.{0,30}\b(rises?|jump\w*|surg\w*|soar\w*|climb\w*|rall\w*|gains?|higher|spik\w*)\b"),
    ("주가 하락", "neg", r"\b(shares?|stock)\b.{0,30}\b(falls?|drop\w*|plung\w*|slid\w*|sinks?|tumbl\w*|lower|slump\w*)\b"),
))
OTHER = "기타"
# 대표 꼬리표의 무게: 방향이 있는 재료 > 중립 재료 > 일정·의견 유지·기타. 종목마다 보일 기사를 고를 때 쓴다.
_LIGHT = {"실적 일정", "매수 의견 유지", "커버리지 개시", "배당", OTHER}

_UP = re.compile(r"\b(raise[sd]?|increas\w*|boost\w*|lift\w*|hike[sd]?|ups)\b", re.I)
_DOWN = re.compile(r"\b(lower\w*|cuts?|reduc\w*|trim\w*|slash\w*)\b", re.I)
_TO_FROM = re.compile(r"to \$\s?([\d,]+(?:\.\d+)?)\s+from \$\s?([\d,]+(?:\.\d+)?)", re.I)
_FROM_TO = re.compile(r"from \$\s?([\d,]+(?:\.\d+)?)\s+to \$\s?([\d,]+(?:\.\d+)?)", re.I)


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _target_move(headline: str, summary: str = "") -> int:
    """목표가 방향: +1 상향, −1 하향, 0 모름. 제목의 '$새 from $옛'·'from $옛 to $새' 숫자, 그다음 동사, 그다음 요약."""
    for text in (headline, summary or ""):
        m = _TO_FROM.search(text)
        if m:
            new, old = _num(m.group(1)), _num(m.group(2))
            return (new > old) - (new < old)
        m = _FROM_TO.search(text)
        if m:
            old, new = _num(m.group(1)), _num(m.group(2))
            return (new > old) - (new < old)
        up, down = bool(_UP.search(text)), bool(_DOWN.search(text))
        if up != down:
            return 1 if up else -1
    return 0


def classify(headline: str, summary: str = "") -> tuple[str, str]:
    """기사 하나 → (한국어 꼬리표, tone). 맞는 규칙이 없으면 ('기타', 'neu')."""
    for tag, tone, rx in RULES:
        if rx.search(headline or ""):
            if tag == "목표가":
                move = _target_move(headline, summary)
                return ("목표가 상향", "pos") if move > 0 else ("목표가 하향", "neg") if move < 0 else ("목표가 조정", "neu")
            return tag, tone
    return OTHER, "neu"


def weight(tag: str, tone: str) -> int:
    return 0 if tag in _LIGHT else (2 if tone != "neu" else 1)


# ── 회사 설명 ─────────────────────────────────────────────────────────────────

def listed_names() -> dict[str, str]:
    """가장 최근 나스닥 상장 목록 저장본의 {티커: 이름}(받지 않고 읽기만). 없으면 빈 사전."""
    files = sorted(Path(sa.LIST_CACHE).glob("????-??-??.txt"))
    if not files:
        return {}
    out = {}
    for line in files[-1].read_text(encoding="utf-8").splitlines()[1:]:
        f = line.split("|")
        if len(f) > 1 and f[0] and not line.startswith("File Creation Time"):
            out[f[0]] = f[1].split(" - ")[0].strip()
    return out


def profile(ticker: str, names: dict[str, str] | None = None) -> dict:
    """화면용 회사 정보 {ticker, name, group, desc, known, aliases}. 미등록이면 상장 목록 이름만."""
    p = watchlist.company_profile(ticker)
    if p is None:
        return {"ticker": ticker, "name": (names or {}).get(ticker) or ticker, "group": None,
                "desc": None, "known": False, "aliases": None}
    group, name, aliases, desc = p
    return {"ticker": ticker, "name": name, "group": group, "desc": desc, "known": True, "aliases": list(aliases)}


def _alias_rx(aliases: Sequence[str]) -> re.Pattern:
    alt = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9])({alt})(?![A-Za-z0-9])", re.I)


def relevant(item: dict, ticker: str, aliases: Sequence[str] | None) -> bool:
    """이 티커의 회사 기사인지. 별칭이 없으면(설명 미등록) 거르지 않는다."""
    if not aliases:
        return True
    head = item.get("headline") or ""
    text = head if len(item.get("symbols") or []) >= ROUNDUP else f"{head} {item.get('summary') or ''}"
    return bool(_alias_rx(aliases).search(text)) or f"({ticker})" in text or f"${ticker}" in text


# ── 뉴스 받기 ─────────────────────────────────────────────────────────────────

def window(decision: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(뉴스 시작 = t−2 마감, 결정일 t 마감). 결정일이 미국 거래일이 아니면 SemiAccelError."""
    try:
        s = sa.sessions_ending(decision, 3)
    except Exception as exc:   # exchange_calendars NotSessionError·범위 밖 날짜
        raise sa.SemiAccelError(f"결정일 {decision}은 미국 거래일이 아닙니다") from exc
    return s[0][1], s[-1][1]


def fetch_news(symbols: list[str], start, end) -> list[dict]:
    """Alpaca 뉴스(최신순, 쪽 넘김). 실패하면 SemiAccelError."""
    import requests
    params = {"symbols": ",".join(symbols), "start": sa._utc(start), "end": sa._utc(end), "limit": PAGE,
              "sort": "desc", "include_content": "false"}
    headers = sa._headers()
    out: list[dict] = []
    with requests.Session() as session:
        for _ in range(MAX_PAGES):
            data = None
            for attempt in range(4):
                try:
                    resp = session.get(NEWS_URL, headers=headers, params=params, timeout=30)
                except requests.RequestException as exc:
                    if attempt == 3:
                        raise sa.SemiAccelError(f"Alpaca 뉴스 접속 실패: {type(exc).__name__}") from exc
                    _time.sleep(1.5 * 2 ** attempt)
                    continue
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt == 3:
                        raise sa.SemiAccelError(f"Alpaca 뉴스 응답 오류 {resp.status_code}(재시도 초과)")
                    _time.sleep(1.5 * 2 ** attempt)
                    continue
                if resp.status_code != 200:
                    raise sa.SemiAccelError(f"Alpaca 뉴스 응답 오류 {resp.status_code}")
                try:
                    data = resp.json()
                except ValueError:
                    data = None
                if isinstance(data, dict) and isinstance(data.get("news") or [], list):
                    break
                if attempt == 3:
                    raise sa.SemiAccelError("Alpaca 뉴스 응답을 읽지 못했습니다(JSON 형식이 아님)")
                _time.sleep(1.5 * 2 ** attempt)
            out.extend(_slim(n) for n in data.get("news") or [] if isinstance(n, dict))
            token = data.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
    return out


def _slim(n: dict) -> dict:
    url = str(n.get("url") or "")
    return {"id": n.get("id"), "created_at": n.get("created_at"), "headline": str(n.get("headline") or "")[:300],
            "summary": str(n.get("summary") or "")[:500], "source": n.get("source"),
            "url": url if url.startswith(("https://", "http://")) else None,
            "symbols": [s for s in n.get("symbols") or [] if isinstance(s, str)]}


# ── 묶기 ──────────────────────────────────────────────────────────────────────

def _parse_request(decision: str, tickers: Iterable[str]) -> tuple[str, list[str]]:
    if not _DAY.match(str(decision or "")):
        raise sa.SemiAccelError("결정일(date=YYYY-MM-DD)이 필요합니다")
    seen, out = set(), []
    for t in tickers:
        t = str(t).strip().upper()
        if t and t not in seen:
            if not _TICKER.match(t):
                raise sa.SemiAccelError(f"티커 형식이 아닙니다: {t[:12]}")
            seen.add(t)
            out.append(t)
    if not out:
        raise sa.SemiAccelError("티커(tickers=A,B,…)가 필요합니다")
    return str(decision), out[:MAX_TICKERS]


def assemble(decision: str, tickers: Sequence[str], raw: list[dict] | None, decision_close, start,
             names: dict[str, str] | None = None) -> dict:
    """뉴스 원문 → 화면 JSON(입출력 없음). raw가 None이면 뉴스 없이 설명·업종 흐름만."""
    top = list(tickers[:TOP_N])
    profiles = {t: profile(t, names) for t in tickers}
    groups: dict[str, list[str]] = {}
    for t in top:
        g = profiles[t]["group"]
        if g:
            groups.setdefault(g, []).append(t)
    close = pd.Timestamp(decision_close)
    items = []
    for t in tickers:
        p = profiles[t]
        row = {k: p[k] for k in ("ticker", "name", "group", "desc", "known")}
        if t in top:
            row["peers"] = [x for x in groups.get(p["group"], []) if x != t] if p["group"] else []
            if raw is not None:
                row.update(_ticker_news(t, p["aliases"], raw, close))
        items.append(row)
    flow = [{"group": g, "tickers": ts} for g, ts in groups.items() if len(ts) >= 2]
    flow.sort(key=lambda f: (-len(f["tickers"]), top.index(f["tickers"][0])))
    return {"decision": decision, "top_n": len(top), "items": items, "flow": flow,
            "missing_profiles": [t for t in top if not profiles[t]["known"]],
            "window": {"start_kst": sa._kst(start), "decision_close_kst": sa._kst(close)}}


def _ticker_news(ticker: str, aliases, raw: list[dict], close: pd.Timestamp) -> dict:
    mine = []
    seen = set()
    for n in raw:
        if ticker not in (n.get("symbols") or []) or not relevant(n, ticker, aliases):
            continue
        key = n.get("id") or n.get("headline")
        if key in seen:
            continue
        seen.add(key)
        tag, tone = classify(n.get("headline") or "", n.get("summary") or "")
        ts = pd.Timestamp(n["created_at"])
        mine.append({"time_kst": sa._kst(ts), "headline": n.get("headline"), "summary": n.get("summary") or None,
                     "url": n.get("url"), "source": n.get("source"), "tag": tag, "tone": tone,
                     "after_decision": bool(ts > close), "_w": weight(tag, tone), "_ts": ts})
    counts: dict[tuple[str, str], int] = {}
    for m in mine:
        if m["tag"] != OTHER and not m["after_decision"]:
            counts[(m["tag"], m["tone"])] = counts.get((m["tag"], m["tone"]), 0) + 1
    tags = [{"tag": tg, "tone": tn, "n": c} for (tg, tn), c in
            sorted(counts.items(), key=lambda kv: (-weight(*kv[0]), -kv[1], kv[0][0]))][:4]
    # 결정 전 기사(순위에 영향을 줄 수 있던 것)를 먼저, 그 안에서 무게·최신순
    shown = sorted(mine, key=lambda m: (m["after_decision"], -m["_w"], -m["_ts"].value))[:PER_TICKER]
    shown.sort(key=lambda m: -m["_ts"].value)
    news = [{k: v for k, v in m.items() if not k.startswith("_")} for m in shown]
    return {"news_total": len(mine), "news_before": sum(not m["after_decision"] for m in mine), "tags": tags, "news": news}


# ── 캐시·진입점 ───────────────────────────────────────────────────────────────

def payload(decision: str, tickers: Iterable[str], force: bool = False, now=None,
            fetch: Callable[..., list[dict]] | None = None) -> dict:
    """/api/semi-accel/context. 결정일·상위 20이 같으면 30분 캐시. 뉴스를 못 받으면 저장본(있으면)이나 설명만 돌려준다."""
    decision, tickers = _parse_request(decision, tickers)
    fetch = fetch or fetch_news
    now = sa._ts(now)
    start, close = window(decision)
    top = tickers[:TOP_N]
    key = ",".join(sorted(top))
    path = Path(FOLDER) / f"{decision}.json"
    note = None
    with _LOCK:
        cached = read_cache(path)
        same = bool(cached and cached.get("key") == key and isinstance(cached.get("news"), list))
        age = (_time.time() - cached.get("epoch", 0)) if same else None
        if same and not force and age < TTL:
            raw, fetched_at = cached["news"], cached.get("fetched_at")
        else:
            try:
                raw = fetch(top, start, now)
                fetched_at = sa._kst(now)
                write_atomic(path, {"decision": decision, "key": key, "fetched_at": fetched_at, "epoch": _time.time(),
                                    "news": raw}, indent=None)
            except sa.SemiAccelError as exc:
                if same:
                    raw, fetched_at = cached["news"], cached.get("fetched_at")
                    note = f"새 뉴스를 받지 못해 {fetched_at} 저장본을 보여요({exc})"
                else:
                    raw, fetched_at, note = None, None, f"뉴스를 받지 못했어요({exc}) — 회사 설명과 업종 흐름만 보여요"
    out = assemble(decision, tickers, raw, close, start, listed_names())
    out.update({"source": SOURCE, "fetched_at": fetched_at, "note": note, "generated_at": now.floor("s").isoformat()})
    return out


def print_context(p: dict) -> None:
    """명령줄: 상위 20 설명·꼬리표·대표 기사 한 건."""
    print(f"\n[상위 {p['top_n']} — 무슨 회사·최근 뉴스] 뉴스 {p['window']['start_kst'][5:16]} 뒤 ({p['source']}, "
          f"받은 시각 {str(p['fetched_at'] or '—')[5:16]})")
    if p["flow"]:
        print("업종 동반: " + " / ".join(f"{f['group']} {len(f['tickers'])} ({'·'.join(f['tickers'])})" for f in p["flow"]))
    for i, x in enumerate(p["items"][:p["top_n"]], 1):
        tags = ", ".join(f"{t['tag']}{'' if t['n'] == 1 else ' ' + str(t['n'])}" for t in x.get("tags") or [])
        print(f"{i:>2} {x['ticker']:<5} {x['name']} — {x['desc'] or '설명 미등록'}"
              + (f" [{x['group']}]" if x["group"] else "") + (f" | {tags}" if tags else ""))
        lead = (x.get("news") or [None])[0]
        if lead:
            print(f"      {lead['time_kst'][5:16]} {lead['tag']}: {lead['headline']}"
                  + (" (결정 뒤)" if lead["after_decision"] else ""))
    if p["missing_profiles"]:
        print(f"설명 미등록: {', '.join(p['missing_profiles'])} (watchlist.COMPANY_PROFILES에 추가)")
    if p["note"]:
        print(f"참고: {p['note']}")
