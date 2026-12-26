"""나스닥 가속 공식 상위 3에 '급등 종목 먼저 팔기'(T1)를 나란히 채점한다 — 종이 기록 전용(실험 탭).

왜: 10세대 연구(data/derived/analysis/semi_rs_20261218/combo/report.md)에서 11월 이후 수익이 가장 높았지만
우연과 가려지지 않아 '11·12월 관찰 후보'로 남았다. 본 뒤에 정한 규칙이라 새로 쌓이는 날로만 판정한다.

규칙(산 종목·산 시각은 공식과 같고 파는 시각만 다르다):
- 전날 수익 = 결정일 t의 정규장 종가 / 그 전 세션 종가 − 1(Alpaca 일봉, 분할 반영). 연구 features.py의 ret1은 로그지만
  combo.py build가 expm1로 되돌려 문턱과 견주므로 여기서도 단순 수익을 쓴다.
- 문턱 5·6·7·8% 가운데 넘은 비율(early_share 0~1)만큼 산 날 일찍 팔고, 나머지는 다음 날 시가에 판다(add.py split_w와 같다).
- 일찍 파는 시각: 서머타임 10:00 ET(한국 23:00), 겨울 09:55 ET(한국 23:55 — 주문 마감 24:00 전). 가격은 그 시각까지
  끝난 마지막 1분봉 종가. 그때까지 체결이 없던 종목은 팔 수 없으므로 다음 날 시가에 판다.
- 실험 2는 진입 종목 평균, 실험 3은 50·25·25%, 실험 4는 잠금 1위만 100%다. 비용 0%.

기록:
- 공식 원장(semi_accel n100/paper_ledger.jsonl)에 줄이 있는 결정일만, 그 줄의 진입·청산 가격과 수익을 그대로 써서
  ledger.jsonl에 한 줄씩 덧붙인다(desk/ledger.py). 공식 줄이 없으면 다음 실행을 기다린다.
- START 전에 산 줄은 reconstructed=True로 표시하고 판정에서 뺀다.
- 판정은 연구가 모의로 정한 값 그대로다(judge). 원장에 적힌 순서(보통 진입일 순)대로 보고, 한 번 난 결론은 뒤에 바뀌지 않는다.
- 시험 서버(DESK_JOURNAL_DIR)는 config.record_dir로 scratch 폴더에 쓴다.
"""

from __future__ import annotations

import hashlib
import json
import threading
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from . import common, config, ledger
from . import semi_accel as sa

START = "2026-12-28"                    # 이날 시가에 산 것부터 실시간
HALF_WEIGHTS = (0.50, 0.25, 0.25)
SINGLE_WEIGHTS = (1.0, 0.0, 0.0)
ALLOCATIONS = {"half_t1": HALF_WEIGHTS, "single_t1": SINGLE_WEIGHTS}
THRESHOLDS = (0.05, 0.06, 0.07, 0.08)
STOP_FROM, STOP_PP = 40, -15.0          # 40진입일 뒤부터 매일
ADOPT_PP = {80: 45.0, 120: 40.0, 160: 45.0}   # 이 진입일에만 본다
LAST = 160
SPLIT_GAP = 0.10                        # 1분봉 시가와 공식 진입가가 이보다 다르면 그 사이 분할로 보고 비율로 맞춘다
LEDGER = config.record_dir(config.CACHE / "experiments" / "accel_early" / "ledger.jsonl")
BUILDING, STOP, ADOPT, REJECT = "쌓는 중", "중단", "채택 검토", "채택 안 함"
RULE = ("나스닥 가속 상위 3을 똑같이 사되, 전날 5~8% 이상 뛴 종목은 산 날 여름 23:00·겨울 23:55(한국)에 먼저 팔고 "
        "나머지는 다음 날 시가에 판다(문턱 5·6·7·8% 평균, 비용 0%)")
CRITERIA = [
    f"{START}에 산 것부터 센다. 그 전은 재구성이라 판정에서 뺀다.",
    "40진입일 뒤부터 공식과의 하루 차이 합이 −15%p 이하면 중단한다.",
    "차이 합이 80진입일에 +45%p, 120진입일에 +40%p, 160진입일에 +45%p 이상 중 하나이고, 좋은 3일을 빼도 0보다 크면 채택을 검토한다.",
    "160진입일까지 못 넘으면 채택하지 않는다.",
]

_LOCK = threading.Lock()
_DAY_RET: dict[str, dict[str, float]] = {}   # 결정일별 전날 수익(확정 뒤 바뀌지 않아 프로세스 안에서만 다시 쓴다)


# ── 순수 계산 ──────────────────────────────────────────────────────────────────

def early_cut(entry_date: str) -> pd.Timestamp:
    """산 날 일찍 파는 시각(ET). 서머타임 10:00, 겨울 09:55."""
    summer = pd.Timestamp(f"{entry_date} 12:00", tz=sa.NY).dst() != pd.Timedelta(0)
    return pd.Timestamp(f"{entry_date} {'10:00' if summer else '09:55'}", tz=sa.NY)


def early_share(day_ret: float) -> float:
    """문턱 4개 중 넘은 비율."""
    return sum(day_ret >= h for h in THRESHOLDS) / len(THRESHOLDS)


def score(official: dict, day_ret: Mapping[str, float], minutes: Mapping[str, list], cut: pd.Timestamp | None = None) -> dict:
    """공식 원장 한 줄 → T1 한 줄(입출력 없음). minutes = {티커: 산 날 09:30부터의 1분봉 [{t, o, c}]}.

    공식이 진입하지 못한 종목(entry 없음)은 평균에서 뺀다. 자료가 빠진 종목이 있으면 SemiAccelError."""
    d = official["decision_date"]
    cut = early_cut(official["entry_date"]) if cut is None else cut
    picks, gaps = [], []
    flow_at = pd.Timestamp(f"{official['entry_date']} 09:54", tz=sa.NY)
    for p in official["picks"]:
        T, entry = p["ticker"], p["entry"]
        x = day_ret.get(T)
        if x is None and entry is not None:     # 사지 못한 종목은 평균에서 빠지므로 전날 수익이 없어도 된다
            raise sa.SemiAccelError(f"{d} 결정분: {T} 전날 수익을 계산할 종가가 없습니다")
        share, early, r_early = None if x is None else early_share(x), None, None
        bar_start, lag, flow_ret = None, None, None
        if entry is not None:
            bars = sorted(((pd.Timestamp(b["t"]), float(b["o"]), float(b["c"])) for b in minutes.get(T) or []))
            if not bars:
                raise sa.SemiAccelError(f"{d} 결정분: {T} 산 날 1분봉이 없습니다")
            scale = entry / bars[0][1]
            factor = scale if abs(scale - 1) > SPLIT_GAP else 1.0
            # 보조 지표의 사후 검증용 시가. 조기 매도 실험의 가격·수익에는 사용하지 않는다.
            exact = [b for b in minutes[T] if pd.Timestamp(b["t"]) == flow_at and b.get("v", 1) > 0]
            if len(exact) == 1 and float(exact[0]["o"]) > 0:
                flow_ret = float(exact[0]["o"]) * factor / entry - 1
            done = [b for b in bars if b[0] < cut]   # 1분봉 시각은 시작 시각이라 cut 전에 시작한 봉은 cut까지 끝난다
            if done:
                bar_start = sa._kst(done[-1][0])
                lag = int((cut - done[-1][0]).total_seconds() / 60) - 1
                early = done[-1][2] * factor
                r_early = early / entry - 1
            gaps.append(share * (r_early - p["ret"]) if r_early is not None else 0.0)
        picks.append({"ticker": T, "day_ret": sa._r(x), "early_share": share, "entry": entry, "early": sa._r(early, 6),
                      "early_bar_kst": bar_start, "lag_min": lag,
                      "ret_0954": sa._r(flow_ret), "exit_type": p.get("exit_type"),
                      "exit": p["exit"], "ret_official": p["ret"], "ret_early": sa._r(r_early)})
    diff = float(np.mean(gaps)) if gaps else 0.0
    return {"decision_date": d, "entry_date": official["entry_date"], "exit_date": official["exit_date"],
            "early_kst": sa._kst(cut), "picks": picks, "ret": sa._r(official["ret"] + diff), "base": official["ret"],
            "diff_pp": sa._r(diff * 100, 6), "reconstructed": official["entry_date"] < START}


def _wo_best3(diffs: list[float]) -> float:
    return float(sum(sorted(diffs)[:-3]))


def judge(diffs: list[float]) -> tuple[str, int | None]:
    """적힌 순서의 하루 차이(%p) → (판정, 결론이 난 진입일 수). 연구 모의(critic_c.py sim)와 같은 순서로 본다."""
    for n in range(STOP_FROM, min(len(diffs), LAST) + 1):
        total = round(sum(diffs[:n]), 6)
        if n in ADOPT_PP and total >= ADOPT_PP[n] and _wo_best3(diffs[:n]) > 0:
            return ADOPT, n
        if total <= STOP_PP:
            return STOP, n
    return (REJECT, LAST) if len(diffs) >= LAST else (BUILDING, None)


def summarize(rows: Iterable[dict]) -> dict:
    """실시간 줄만 센다. cum·cum_base는 누적 수익(소수).

    원장에 적힌 순서로 센다. 자료가 늦게 와 뒤에 붙은 날이 이미 난 결론을 뒤집지 못하게 하려는 것이다."""
    live = [r for r in rows if not r["reconstructed"]]
    diffs = [r["diff_pp"] for r in live]
    verdict, at = judge(diffs)
    return {"n": len(live), "sum_diff_pp": sa._r(sum(diffs), 4),
            "cum": sa._r(np.prod([1 + r["ret"] for r in live]) - 1),
            "cum_base": sa._r(np.prod([1 + r["base"] for r in live]) - 1),
            "best3_removed_pp": sa._r(_wo_best3(diffs), 4), "verdict": verdict, "verdict_n": at}


# ── 자료 받기 ─────────────────────────────────────────────────────────────────

def day_returns(day: str, tickers: list[str], now=None) -> dict[str, float]:
    """결정일 정규장 하루 수익 {티커: 수익}. 결정일 마감 + 16분 전이면 빈 값."""
    now = sa._ts(now)
    cal = config.market_calendar()
    if now < cal.session_close(day) + sa.DATA_DELAY:
        return {}
    prev = cal.previous_session(day).date().isoformat()
    end = min(pd.Timestamp(f"{day} 23:59", tz=sa.NY), now - sa.DATA_DELAY)
    raw = sa._fetch_window(list(tickers), pd.Timestamp(f"{prev} 00:00", tz=sa.NY), end, sa._headers(), "1Day", "split")
    out = {}
    for T, bars in raw.items():
        close = {pd.Timestamp(b["t"]).tz_convert(sa.NY).date().isoformat(): float(b["c"]) for b in bars}
        if day in close and prev in close:
            out[T] = close[day] / close[prev] - 1
    return out


def _minutes(entry_date: str, tickers: list[str]) -> dict[str, list]:
    """산 날 09:30~10:00 1분봉(분할 반영). 청산 시가 뒤에만 부르므로 무료 키 지연에 걸리지 않는다."""
    start = sa._session_open(entry_date)
    return sa._fetch_window(list(tickers), start, start + pd.Timedelta(minutes=29), sa._headers(), "1Min", "split")


# ── 기록·화면 자료 ─────────────────────────────────────────────────────────────

def _identity(rec: dict) -> dict:
    """공백·줄바꿈을 제외한 공식 잠금 본문 전체의 지문. 원래 순서도 채점 줄에 남긴다."""
    raw = json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return dict(order=locked_order(rec), locked_at=rec["locked_at"],
                sha256=hashlib.sha256(raw.encode("utf-8")).hexdigest())


def _plan(rec: dict, *, prepare=False, now=None) -> dict | None:
    """개장 전에만 비율을 저장한다. 지나간 날은 계획을 사후 작성하지 않는다."""
    day, entry = rec["decision_date"], rec["entry_date"]
    if entry < START:
        return None
    identity = _identity(rec)
    path = LEDGER.parent / "plans" / f"{day}.json"
    opened = sa._session_open(entry)
    if not path.exists() and prepare and sa._ts(rec["locked_at"]) <= sa._ts(now) < opened:
        changes = day_returns(day, identity["order"], now)
        if not all(t in changes and np.isfinite(changes[t]) for t in identity["order"]):
            raise ValueError("개장 전 전날 수익 미확정")
        changes = {t: changes[t] for t in identity["order"]}
        stamp = sa._ts(now)  # 일봉 조회 도중 개장했으면 늦은 계획을 남기지 않는다.
        if stamp < opened:
            common.write_once(path, dict(decision_date=day, entry_date=entry, lock=identity,
                prepared_at=sa._kst(stamp), day_ret=changes, early_kst=sa._kst(early_cut(entry)),
                shares={t: early_share(x) for t, x in changes.items()}, weights=ALLOCATIONS))
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if (saved["lock"] != identity or saved["decision_date"] != day or saved["entry_date"] != entry
            or not sa._ts(rec["locked_at"]) <= sa._ts(saved["prepared_at"]) < opened
            or saved["early_kst"] != sa._kst(early_cut(entry))
            or saved["weights"] != {k: list(w) for k, w in ALLOCATIONS.items()}
            or saved["shares"] != {t: early_share(saved["day_ret"][t]) for t in identity["order"]}):
        raise ValueError("개장 전 비율·잠금 기록 불일치")
    return saved


def update(now=None) -> dict:
    """개장 전에 계획을 잠그고 청산 시가 + 50분이 지난 공식 줄만 채점한다."""
    at = sa._ts(now)
    result = {"added": 0, "drift": 0, "issues": []}
    with _LOCK:
        recs, official, done = sa.records(sa.N100_PICKS), sa.ledger_rows(sa.N100_LEDGER), sa.ledger_rows(LEDGER)
        rows = []
        for d, rec in recs.items():
            if d in done:
                continue
            try:
                plan = _plan(rec, prepare=True, now=now)
                if d not in official or at < pd.Timestamp(rec["exit_open_kst"]) + sa.SCORE_AFTER:
                    continue
                line = official[d]
                identity = _identity(rec)
                names = identity["order"]
                if (names != [p["ticker"] for p in line["picks"]]
                        or any(line[k] != rec[k] for k in ("decision_date", "entry_date", "exit_date"))):
                    raise ValueError("공식 원장과 잠금 종목·날짜 불일치")
                changes = plan["day_ret"] if plan else day_returns(d, names, at)
                rows.append({**score(line, changes, _minutes(line["entry_date"], names)),
                             "lock": identity, "prepared_at": plan and plan["prepared_at"],
                             "source": "alpaca_sip_1m_1d_split"})
            except (sa.SemiAccelError, ValueError, KeyError, TypeError, OSError) as exc:
                result["issues"].append(f"{d} 결정분 먼저 팔기 기록을 미뤘습니다: {exc}")
        if rows:
            result.update(ledger.append(LEDGER, rows, key="decision_date"))
    return result


def _pending(rec: dict, now: pd.Timestamp, issues: list[str]) -> dict:
    d = rec["decision_date"]
    names = [p["ticker"] for p in rec["picks"]]
    try:
        plan = _plan(rec)
        got = plan["day_ret"] if plan else _DAY_RET.get(d)
    except (ValueError, KeyError, TypeError, OSError):
        # weighted_views에서 원인을 알린다. 검증되지 않은 계획을 보여 주지 않는다.
        plan, got = None, {}
    if got is None:
        try:
            got = day_returns(d, names, now)
        except sa.SemiAccelError as exc:
            got = {}
            issues.append(f"{d} 결정분 전날 수익을 받지 못했습니다: {exc}")
        if all(T in got for T in names):
            _DAY_RET[d] = got
    picks = []
    for T in names:
        x = got.get(T)
        share = None if x is None else early_share(x)
        picks.append({"ticker": T, "day_ret": sa._r(x), "early_share": share, "sell_early": None if x is None else share > 0})
    entry_open, exit_open = pd.Timestamp(rec["entry_open_kst"]), pd.Timestamp(rec["exit_open_kst"])
    return {"decision_date": d, "entry_date": rec["entry_date"], "exit_date": rec["exit_date"],
            "entry_open_kst": rec["entry_open_kst"], "early_kst": sa._kst(early_cut(rec["entry_date"])),
            "exit_open_kst": rec["exit_open_kst"],
            "prepared_at": plan and plan["prepared_at"],
            "status": ("waiting" if now < entry_open else "open" if now < early_cut(rec["entry_date"])
                       else "cutoff" if now < exit_open else "scoring"),
            "picks": picks, "reconstructed": rec["entry_date"] < START}


def weighted_trade(row: dict, order: list[str], weights: tuple[float, ...]) -> dict:
    """잠금 순위를 기준으로 같은 T1 체결을 재배분한다. 원장 순서와 사후 수익 순위를 쓰지 않는다."""
    by_name = {p["ticker"]: p for p in row["picks"]}
    if len(row["picks"]) != 3 or len(order) != 3 or len(set(order)) != 3 or set(order) != set(by_name):
        raise ValueError("잠긴 상위 3과 체결 종목 불일치")
    active = [by_name[t]["entry"] is not None for t in order]
    mass = sum(w for w, ok in zip(weights, active) if ok)
    picks, base, equal = [], [], []
    ret = same_hold = 0.0
    for i, ticker in enumerate(order):
        p = by_name[ticker]
        w, r = 0.0, None
        if active[i]:
            # 1위 단독일 때 1위가 미진입이면 현금이다. 다른 두 종목도 원장 대조에는 쓴다.
            w = weights[i] / mass if mass else 0.0
            hold, early, part = p["ret_official"], p["ret_early"], p["early_share"]
            if hold is None or part is None or not 0 <= part <= 1:
                raise ValueError(f"{ticker} 수익 또는 매도 비율 누락")
            r = hold if early is None else hold + part * (early - hold)
            base.append(hold)
            equal.append(r)
            ret += w * r
            same_hold += w * hold
        if weights[i]:
            picks.append(dict(ticker=ticker, rank=i + 1, weight=w, ret=r,
                              lag_min=p.get("lag_min") if p["early_share"] else None,
                              contribution_pp=100 * w * (r or 0.0)))
    for values, key in ((base, "base"), (equal, "ret")):
        if not np.isclose(np.mean(values) if values else 0, row[key], atol=1e-6, rtol=0):
            raise ValueError("원장 수익 불일치")
    return dict(entry_date=row["entry_date"], reconstructed=row["reconstructed"], picks=picks,
                prepared_at=row.get("prepared_at"), same_hold=same_hold,
                ret=ret, equal=row["ret"], base=row["base"], gap_pp=100 * (ret - row["ret"]))


def half_trade(row: dict, order: list[str]) -> dict:
    """13세대 연구의 읽기 전용 비교에서도 호출한다."""
    return weighted_trade(row, order, HALF_WEIGHTS)


def weighted_summary(rows: Iterable[dict]) -> dict:
    """진입일 순 복리. 매일 시작 자산을 곱한 기여도 합은 전체 누적 수익률과 같다."""
    live = sorted((r for r in rows if not r["reconstructed"] and r["entry_date"] >= START),
                  key=lambda r: r["entry_date"])
    nav = equal = base = hold = planned = planned_hold = peak = 1.0
    planned_n, mdd = 0, 0.
    names = {}
    for row in live:
        for p in row["picks"]:
            if p["ret"] is None or not p["weight"]:
                continue
            item = names.setdefault(p["ticker"], dict(ticker=p["ticker"], n=0, contribution_pp=0.0))
            item["n"] += 1
            item["contribution_pp"] += nav * p["contribution_pp"]
        nav *= 1 + row["ret"]
        peak = max(peak, nav)
        mdd = min(mdd, nav / peak - 1)
        hold *= 1 + row["same_hold"]
        if row.get("prepared_at"):
            planned_n += 1
            planned *= 1 + row["ret"]
            planned_hold *= 1 + row["same_hold"]
        equal *= 1 + row["equal"]
        base *= 1 + row["base"]
    return dict(n=len(live), cum=nav - 1, cum_equal=equal - 1, cum_base=base - 1,
                cum_hold=hold - 1, timing_pp=100 * (nav - hold), mdd=mdd,
                planned_n=planned_n, planned_cum=planned - 1, planned_timing_pp=100 * (planned - planned_hold),
                cash_days=[r["entry_date"] for r in live if not any(p["weight"] for p in r["picks"])],
                gap_pp=100 * (nav - equal), base_gap_pp=100 * (nav - base),
                contributions=sorted(names.values(), key=lambda p: (-p["contribution_pp"], p["ticker"])))


def locked_order(rec: dict) -> list[str]:
    """채점과 대기 화면에 같은 잠금 순위를 사용한다."""
    cal = config.market_calendar()
    t, e, end = rec["decision_date"], rec["entry_date"], rec["exit_date"]
    if (cal.next_session(t).date().isoformat() != e or cal.next_session(e).date().isoformat() != end
            or not rec.get("locked_at") or not cal.session_close(t) <= sa._ts(rec["locked_at"]) < cal.session_open(e)):
        raise ValueError("개장 전 잠금 또는 거래일 불일치")
    order = [p["ticker"] for p in rec["picks"]]
    if (len(order) != 3 or len(set(order)) != 3
            or any(p.get("rank") != i for i, p in enumerate(rec["picks"], 1))
            or ("ranking" in rec and order != [p["ticker"] for p in rec["ranking"][:3]])):
        raise ValueError("잠금 순위 불일치")
    return order


def weighted_views(done: dict, recs: dict, issues: list[str]) -> dict:
    trades = {key: [] for key in ALLOCATIONS}
    for d in sorted(done.keys() | recs.keys(), reverse=True):
        try:
            rec = recs[d]
            identity = _identity(rec)
            order = identity["order"]
            if rec["decision_date"] != d:
                raise ValueError("잠금 파일 날짜 불일치")
            plan = _plan(rec)
            if d not in done:
                continue
            row = done[d]
            if row["entry_date"] >= START and (row.get("lock") != identity
                    or row.get("prepared_at") != (plan and plan["prepared_at"])
                    or (plan and any(p["early_share"] != plan["shares"][p["ticker"]] for p in row["picks"]))):
                raise ValueError("채점 당시의 순위·잠금·매도 비율 불일치")
            if any(row[k] != rec[k] for k in ("decision_date", "entry_date", "exit_date")):
                raise ValueError("잠금 날짜 불일치")
            for key, weights in ALLOCATIONS.items():
                trades[key].append(weighted_trade(row, order, weights))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            issues.append(f"{d} 결정분 1위 50%·100% 비교 보류 · {exc}")
            return dict.fromkeys(ALLOCATIONS)
    return {key: dict(weights=ALLOCATIONS[key], summary=weighted_summary(rows), trades=rows)
            for key, rows in trades.items()}


def coverage(done: dict, recs: dict, now: pd.Timestamp) -> dict:
    """개장이 실제 지난 세션만 대조한다. 잠금 누락·채점 지연·비율 사후 확인을 구분한다."""
    cal = config.market_calendar()
    last = now.tz_convert(sa.NY).date().isoformat()
    missing, pending = [], []
    if last >= START:
        for day in cal.sessions_in_range(START, last):
            if cal.session_open(day) > now:
                continue
            d = cal.previous_session(day).date().isoformat()
            if d not in recs:
                missing.append(day.date().isoformat())
            elif d not in done and now >= cal.session_open(cal.next_session(day)) + sa.SCORE_AFTER:
                pending.append(day.date().isoformat())
    return dict(missing=missing, overdue=pending,
                unplanned=[r["entry_date"] for r in done.values() if not r["reconstructed"] and not r.get("prepared_at")])


def payload(now=None) -> dict:
    """실험 탭의 '급등 먼저 팔기' 칸. 원장은 읽기만 한다(덧붙이기는 update)."""
    now = sa._ts(now)
    issues: list[str] = []
    done = sa.ledger_rows(LEDGER)
    recs = sa.records(sa.N100_PICKS)
    return {"rule": RULE, "start": START, "coverage": coverage(done, recs, now),
            **weighted_views(done, recs, issues),
            "trades": [done[d] for d in sorted(done, reverse=True)],
            "pending": [_pending(recs[d], now, issues) for d in sorted(recs, reverse=True) if d not in done],
            "summary": summarize(done.values()), "criteria": list(CRITERIA), "issues": issues}
