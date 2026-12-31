"""나스닥 가속 23분 보조 지표. 실험 2~4 및 주문 경로와 분리한다.

13세대 audit.learn과 같은 표준화·릿지 회귀다. 입력은 시가 전까지 확정한
학습 표본과 개장 23분까지 끝난 봉뿐이다. 단위는 소수 수익률이다.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from gbrc import manifest
from . import accel_early, common, config
from . import semi_accel as sa

SOURCE = config.ROOT / "data/derived/analysis/semi_rs_20261218/nasdaq13"
CACHE = (config.RECORDS_SCRATCH or Path(os.getenv("LOCALAPPDATA") or tempfile.gettempdir())) / "GBRC/flow23/v1"
SEEN = config.record_dir(config.CACHE / "experiments/flow23/seen")
MIN = pd.Timedelta(minutes=1)
GRACE = pd.Timedelta(seconds=2)  # 막 끝난 09:52분봉이 집계될 시간


def features(a: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(dict(
        rank=a["rank"], acc=a.s2, day=a.ret1, prev=a.ret2 - a.ret1,
        vol=a.sd20, volume=np.log1p(a.relvol), clv=a.clv, pm=a.pm_gap.fillna(0),
        jump=(a.ret1 >= np.log1p(.05)) * 1., gap=a.c5 / a.open - 1,
        middle=a.c15 / a.c5 - 1, last=a.c23 / a.c15 - 1))


@dataclass(frozen=True)
class Model:
    center: np.ndarray
    scale: np.ndarray
    beta: np.ndarray
    mean: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.mean + (x - self.center) / self.scale @ self.beta

    def fingerprint(self) -> str:
        values = np.r_[self.center, self.scale, self.beta, self.mean].astype("<f8")
        return hashlib.sha256(values.tobytes()).hexdigest()


def ridge(x: np.ndarray, y: np.ndarray, alpha: float = 1.) -> Model:
    """학습 표본 안에서만 표준화한다. 절편은 벌점 없이 표본 평균으로 둔다."""
    ok = np.isfinite(y)
    u, v = x[ok], y[ok]
    if not len(u) or not np.isfinite(u).all():
        raise ValueError("학습 표본이 비었거나 값이 빠졌습니다")
    center, scale = u.mean(0), u.std(0)
    scale = np.where(scale < 1e-9, 1, scale)
    z = (u - center) / scale
    beta = np.linalg.solve(z.T @ z + len(v) * alpha * np.eye(z.shape[1]), z.T @ (v - v.mean()))
    return Model(center, scale, beta, float(v.mean()))


@lru_cache(maxsize=1)
def history() -> pd.DataFrame:
    manifest.verify(SOURCE / "inputs_manifest.json")
    raw = pd.read_csv(SOURCE / "input.csv")
    return raw.loc[raw["rank"] <= 3].copy()


def train(rows: pd.DataFrame, decision: str) -> Model:
    """오늘 시가로 청산되는 전 거래일 진입분은 아직 학습에 넣지 않는다."""
    a = rows.loc[rows.exit <= decision]
    if a.e.nunique() < 40 or not (a.e < a.exit).all() or a.duplicated(["e", "rank"]).any():
        raise ValueError("학습 거래일 수 또는 청산 시점을 확인해 주세요")
    adv = (a.o24 / a.open - 1) - (a["next"] / a.open - 1)
    return ridge(features(a).to_numpy(), adv.to_numpy())


def _lock(rec: dict) -> dict:
    """상위 3의 순서, 세션, 잠근 시각이 맞는 줄만 쓴다."""
    identity = accel_early._identity(rec)
    t, e, end = rec["decision_date"], rec["entry_date"], rec["exit_date"]
    points = [float(p["s2"]) for p in rec["picks"]]
    if not np.isfinite(points).all():
        raise ValueError("가속 점수가 없습니다")
    return dict(t=t, e=e, exit=end, names=identity["order"], points=points,
                locked_at=identity["locked_at"], sha256=identity["sha256"])


def _daily(bars: list, dates: list[str]) -> dict:
    """t−22..t 종가로 t−21..t−2의 20일 로그 수익 변동성을 계산한다."""
    by_day = {pd.Timestamp(b["t"]).tz_convert(sa.NY).date().isoformat(): b for b in bars}
    if any(d not in by_day for d in dates):
        raise ValueError("직전 23거래일의 일봉이 부족합니다")
    rows = [by_day[d] for d in dates]
    closes = np.array([r["c"] for r in rows], dtype=float)
    volume = np.array([r["v"] for r in rows], dtype=float)
    high, low = float(rows[-1]["h"]), float(rows[-1]["l"])
    if (not np.isfinite([*closes, *volume, high, low]).all() or closes.min() <= 0
            or not low <= closes[-1] <= high or volume[1:-2].mean() <= 0):
        raise ValueError("일봉 가격이나 거래량 오류")
    lr = np.log(closes[1:] / closes[:-1])
    return dict(close=closes[-1], ret1=lr[-1], ret2=lr[-1] + lr[-2],
                sd20=lr[:-2].std(ddof=1), relvol=volume[-2:].max() / volume[1:-2].mean(),
                clv=(closes[-1] - low) / (high - low) if high > low else .5)


def _minutes(bars: list, start: pd.Timestamp) -> dict:
    """키는 개장부터의 분 수다. 봉 시작 시각을 기준으로 한다."""
    out = {}
    for bar in bars:
        ts = pd.Timestamp(bar["t"])
        offset = (ts - start) / MIN
        if not offset.is_integer() or offset in out:
            raise ValueError("1분봉 중복 또는 시각 오류")
        if bar["v"] > 0 and all(0 < float(bar[x]) < np.inf for x in ("o", "c")):
            out[int(offset)] = bar
    return out


def _fetch(lock: dict, start, end, frame="1Min", feed="sip") -> dict:
    return sa._fetch_window(lock["names"], start, end, sa._headers(), frame, "split", feed=feed, quick=True)


def _inputs(lock: dict, *, closed=False) -> list:
    """예측용 SIP는 09:34 시작 봉까지만. 과거 학습용일 때만 09:54와 다음 개장을 읽는다."""
    dates = [d for d, _ in sa.sessions_ending(lock["t"], 23)]
    start = sa._session_open(lock["e"])
    daily = _fetch(lock, pd.Timestamp(dates[0], tz=sa.NY), config.market_calendar().session_close(lock["t"]), "1Day")
    morning = _fetch(lock, start - 330 * MIN, start + (24 if closed else 4) * MIN)
    if closed:
        tomorrow = sa._session_open(lock["exit"])
        following = _fetch(lock, tomorrow, tomorrow + 34 * MIN)
    rows = []
    for i, ticker in enumerate(lock["names"]):
        row = dict(e=lock["e"], t=lock["t"], exit=lock["exit"], ticker=ticker, rank=i+1, s2=lock["points"][i])
        try:
            day = _daily(daily.get(ticker, []), dates)
            bars = _minutes(morning.get(ticker, []), start)
            pre = max((m for m in bars if -330 <= m < -5), default=None)
            if pre is None and not closed:
                raise ValueError("09:25까지 프리장 자료 없음")
            price = day.pop("close")
            row.update(day, pm_gap=bars[pre]["c"] / price - 1 if pre is not None else None)
            if not closed:
                if 0 not in bars or 4 not in bars:
                    raise ValueError("시가 또는 첫 5분 종가 없음")
                row.update(open=bars[0]["o"], c5=bars[4]["c"])
            else:
                # 연구 prepare.py와 같은 첫 체결·구간 끝까지의 마지막 체결. 09:54 미체결은 학습에서 빠진다.
                past = _minutes(following.get(ticker, []), tomorrow)
                row.update(open=bars[min(m for m in bars if m >= 0)]["o"],
                           o24=bars.get(24, {}).get("o"), next=past[min(m for m in past if m >= 0)]["o"])
                for n in (5, 15, 23):
                    row[f"c{n}"] = bars[max(m for m in bars if 0 <= m < n)]["c"]
        except (ValueError, KeyError, TypeError) as exc:
            row["issue"] = str(exc)
        rows.append(row)
    return rows


def _closed(lock: dict) -> list:
    """12/24 진입 이후 청산이 끝난 행만 PC 로컬에 재생 가능한 학습 입력으로 보관한다."""
    path = CACHE / (lock["e"] + ".json")
    cached = common.read_cache(path)
    if cached and cached.get("lock") == lock and len(cached.get("rows", [])) == 3:
        return cached["rows"]
    rows = _inputs(lock, closed=True)
    if all(not r.get("issue") and r.get("o24") is not None for r in rows):
        common.write_atomic(path, common.clean(dict(lock=lock, rows=rows)))
    return rows


def _fit(decision: str) -> tuple[Model, int, list]:
    data = history()
    cal = config.market_calendar()
    # 첫 추가 표본은 12/24 진입·12/28 청산. 결정일에 이미 청산된 건만 허용한다.
    first = data.exit.max()
    extra, gaps = [], []
    if decision > first:
        recs = sa.records(sa.N100_PICKS)
        for date in cal.sessions_in_range(first, decision)[:-1]:
            d = cal.previous_session(date).date().isoformat()
            if d not in recs:
                # 사전 순위가 없던 날은 사후에 순위를 만들어 넣지 않는다. 누락일은 화면에 공개한다.
                gaps.append(date.date().isoformat())
                continue
            lock = _lock(recs[d])
            if lock["e"] != date.date().isoformat() or lock["exit"] > decision:
                raise ValueError("학습 가능일 불일치")
            for row in _closed(lock):
                if row.get("issue") or row.get("o24") is None:
                    # 한 종목의 상장 이력 부족·미체결이 이후 모든 날을 막지 않도록 표시하고 제외한다.
                    gaps.append(f"{lock['e']} {row['ticker']} ({row.get('issue') or '09:54 시가 없음'})")
                else:
                    extra.append(row)
    if extra:
        data = pd.concat([data, pd.DataFrame(extra)], ignore_index=True)
    return train(data, decision), int(data.loc[data.exit <= decision, "e"].nunique()), gaps


@lru_cache(maxsize=4)
def _fit_locked(key: str) -> tuple:
    """한 번 학습한 모형을 당일의 분봉 재조회와 분리한다."""
    return _fit(json.loads(key)["t"])


@lru_cache(maxsize=4)
def _ready(key: str) -> tuple:
    lock = json.loads(key)
    with ThreadPoolExecutor(max_workers=2) as pool:
        fitted = pool.submit(_fit_locked, key)
        rows = _inputs(lock)
    model, n, gaps = fitted.result()
    return model, n, rows, gaps


def evaluate(model: Model, rows: list, bars: dict, feed: str, gaps=None) -> list:
    """개별 종목의 09:44·09:52 종가가 모두 있어야 표시한다. 잘못된 봉을 앞 봉으로 메우지 않는다."""
    start = sa._session_open(rows[0]["e"])
    out = []
    for row in rows:
        ticker = row["ticker"]
        p = dict(ticker=ticker, rank=row["rank"])
        out.append(p)
        if row.get("issue"):
            p["issue"] = row["issue"]
            continue
        try:
            by_minute = _minutes(bars.get(ticker, []), start)
            missing = [m for m in (14, 22) if m not in by_minute]
            if missing:
                if gaps is not None:
                    gaps[ticker] = (missing, [by_minute[m] for m in (14, 22) if m in by_minute])
                marks = "·".join(f"09:{30+m}" for m in missing)
                p["issue"] = f"{feed.upper()} {marks} 봉 없음"
                continue
            a = pd.DataFrame([dict(row, c15=by_minute[14]["c"], c23=by_minute[22]["c"])])
            x = features(a)
            score = float(model.predict(x.to_numpy())[0])
            if not np.isfinite(score):
                raise ValueError("점수 누락")
            p.update(edge_pp=100 * score, early=score > 0, moves=x.iloc[0, -3:].tolist(),
                     prices={k: float(a[k].iloc[0]) for k in ("open", "c5", "c15", "c23")})
        except (ValueError, KeyError, TypeError):
            p["issue"] = "1분봉 또는 입력 오류"
    return out


def _late(lock: dict, model: Model, rows: list, feed: str, gaps=None) -> list:
    start = sa._session_open(lock["e"])
    bars = _fetch(lock, start + 14 * MIN, start + 22 * MIN, feed=feed)
    return evaluate(model, rows, bars, feed, gaps)


def _yahoo_minutes(ticker: str, start: pd.Timestamp, missing: list[int]) -> list:
    """IEX에서 빠진 봉만 받는다. Yahoo의 마지막 현재가 행과 다른 날·다른 분은 쓰지 않는다."""
    params = dict(interval="1m", period1=int(start.timestamp()), period2=int((start + 23 * MIN).timestamp()))
    try:
        resp = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}",
                            params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=1.5)
        resp.raise_for_status()
        data = resp.json()["chart"]["result"][0]
        meta = data["meta"]
        if meta["symbol"] != ticker or meta["dataGranularity"] != "1m" or meta["currency"] != "USD":
            return []
        stamps, q = data["timestamp"], data["indicators"]["quote"][0]
        if not isinstance(stamps, list) or any(len(q[k]) != len(stamps) for k in ("open", "close", "volume")):
            return []
        bars = []
        for m in missing:
            ts = start + m * MIN
            epoch = int(ts.timestamp())
            if stamps.count(epoch) != 1:
                return []
            i = stamps.index(epoch)
            o, c, v = (q[k][i] for k in ("open", "close", "volume"))
            if not all(type(x) in (float, int) and 0 < x < np.inf for x in (o, c, v)):
                return []
            bars.append(dict(t=sa._utc(ts), o=o, c=c, v=v))
        return bars
    except (requests.RequestException, KeyError, TypeError, IndexError, ValueError):
        return []


def _feed(pick: dict) -> str:
    minutes = pick.get("yahoo_minutes", [])
    if minutes == []:
        return "iex"
    if minutes == [15, 23]:
        return "yahoo"
    if minutes in ([15], [23]):
        return "iex+yahoo"
    raise ValueError("보완한 분봉 시각 오류")


_LIVE_LOCK = threading.Lock()
_LIVE: dict = {}  # 화면과 예약 작업이 공유하는 첫 유효 점수. 사후 수정 봉으로 바꾸지 않는다.


def _observation(lock: dict, rank: int, pick: dict | None = None) -> dict | None:
    """실제 수신한 첫 점수를 순위당 한 번만 남긴다. 재생·학습·실험 2~4는 여기에 쓰지 않는다."""
    path = SEEN / lock["e"] / f"{rank}.json"
    if pick is not None:
        common.write_once(path, dict(lock=lock, pick=pick, feed=_feed(pick)))
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    p = saved["pick"]
    start = sa._session_open(lock["e"])
    if (saved["lock"] != lock or saved["feed"] != _feed(p) or p["rank"] != rank
            or p["ticker"] != lock["names"][rank-1] or not np.isfinite(p["edge_pp"])
            or p["early"] != (p["edge_pp"] > 0)
            or not start + 23 * MIN + GRACE <= sa._ts(p["received_kst"]) < start + 24 * MIN):
        raise ValueError("첫 수신 기록과 잠금 또는 판단 시각이 다릅니다")
    return p


def _missing(lock: dict, rank: int, pick=None) -> dict | None:
    """첫 결측도 보관한다. 뒤늦게 봉이 도착해도 처음부터 값이 있었던 것처럼 보이지 않게 한다."""
    path = SEEN / lock["e"] / f"missing-{rank}.json"
    if pick is not None:
        common.write_once(path, dict(lock=lock, pick=pick))
    if not path.exists():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["lock"] != lock or saved["pick"]["ticker"] != lock["names"][rank-1]:
        raise ValueError("결측 기록과 잠금 불일치")
    return saved["pick"]


def _live(key: str, model: Model, rows: list, deadline, now, training_days: int, training_gaps: list) -> list:
    with _LIVE_LOCK:
        lock = json.loads(key)
        slot = (key, now is None)
        if slot not in _LIVE:
            _LIVE.clear()
            _LIVE[slot] = {}
        held = _LIVE[slot]
        if now is None:
            # 재시도 사이에 다른 프로세스가 먼저 기록한 종목도 그대로 쓴다.
            for rank, ticker in enumerate(lock["names"], 1):
                if ticker not in held and (saved := _observation(lock, rank)):
                    held[ticker] = saved
        if len(held) == len(rows):
            return [held[r["ticker"]] for r in rows]
        gaps = {}
        try:
            current = _late(lock, model, rows, "iex", gaps)
        except sa.SemiAccelError as exc:
            current = [dict(ticker=r["ticker"], rank=r["rank"], issue=str(exc)) for r in rows]
        received = sa._ts(now)
        if received >= deadline:
            return []

        def keep(p, stamp):
            pick = dict(p, received_kst=sa._kst(stamp), training_days=training_days,
                        model_sha256=model.fingerprint(), training_gaps=training_gaps)
            if "early" in p:
                held[p["ticker"]] = _observation(lock, p["rank"], pick) if now is None else pick
            elif now is None:
                _missing(lock, p["rank"], pick)

        for p in current:
            if p["ticker"] not in held:
                keep(p, received)

        # 우선 IEX 첫 수신·결측을 고정한다. 보완 요청이 늦어도 다른 종목의 수신 시각은 그대로다.
        pending = {r["ticker"]: r for r in rows if r["ticker"] in gaps and r["ticker"] not in held}
        if pending and sa._ts(now) < deadline:
            start = sa._session_open(lock["e"])
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                jobs = {pool.submit(_yahoo_minutes, t, start, gaps[t][0]): t for t in pending}
                for job in as_completed(jobs):
                    ticker = jobs[job]
                    extra = job.result()
                    if not extra:
                        continue
                    missing, original = gaps[ticker]
                    p = evaluate(model, [pending[ticker]], {ticker: original + extra}, "yahoo")[0]
                    stamp = sa._ts(now)
                    if "early" in p and stamp < deadline:
                        p["yahoo_minutes"] = [m + 1 for m in missing]
                        keep(p, stamp)
            for p in current:
                if p["ticker"] in pending and p["ticker"] not in held:
                    p["issue"] += " · Yahoo 동일 분봉 미확인"
        return [held.get(p["ticker"], p) for p in current]


def _unseen(lock: dict) -> str:
    miss = _missing(lock, 1)
    if miss:
        return "판정 보류 · " + miss["issue"]
    folder = SEEN / lock["e"]
    if (folder / "timeout.json").is_file():
        return "판정 보류 · 응답 시한 초과"
    if (folder / "blocked.json").is_file():
        return "판정 보류 · 준비 또는 조회 오류"
    return "수신 기록 없음"


def scorecard(now=None) -> dict:
    """서버에서 제때 받은 1위만 같은 날의 실험 4와 비교한다. 사후 시세 조회나 기록 쓰기는 없다."""
    at = sa._ts(now)
    last = at.tz_convert(sa.NY).date().isoformat()
    start = accel_early.START
    cal = config.market_calendar()
    recs = sa.records(sa.N100_PICKS)
    ledger = sa.ledger_rows(accel_early.LEDGER)
    rows = []
    for day in cal.sessions_in_range(start, last) if last >= start else ():
        if at < cal.session_open(day) + 24 * MIN:
            continue
        d = cal.previous_session(day).date().isoformat()
        entry = day.date().isoformat()
        item = dict(entry=entry)
        rows.append(item)
        try:
            if d not in recs:
                item["note"] = "순위 잠금 없음"
                continue
            rec = recs[d]
            lock = _lock(rec)
            if lock["e"] != entry or lock["t"] != d:
                raise ValueError("잠금 날짜 불일치")
            item["ticker"] = lock["names"][0]
            seen = _observation(lock, 1)
            if not seen:
                item["note"] = _unseen(lock)
                continue
            item["received"] = seen["received_kst"]
            if at < cal.session_open(lock["exit"]) + sa.SCORE_AFTER or d not in ledger:
                item["note"] = "채점 대기"
                continue
            row = ledger[d]
            issues = []
            views = accel_early.weighted_views({d: row}, {d: rec}, issues)
            if issues or row["reconstructed"]:
                raise ValueError("원장 또는 잠금 불일치")
            p = next(p for p in row["picks"] if p["ticker"] == item["ticker"])
            sell, hold = p.get("ret_0954"), p["ret_official"]
            if sell is None or hold is None or p.get("exit_type") != "open":
                item["note"] = "09:54 또는 다음 시가 미확인"
                continue
            chose = sell if seen["early"] else hold
            item.update(early=seen["early"], sell=sell, hold=hold, chosen=chose,
                        opening=p["entry"], official=row["base"],
                        better=None if sell == hold else chose == max(sell, hold),
                        t1=views["single_t1"]["trades"][0]["ret"],
                        lag_min=p.get("lag_min") if p["early_share"] else None,
                        unplanned=not row.get("prepared_at"))
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as exc:
            item["note"] = f"대조 보류 · {exc}"
    valid = [r for r in rows if "chosen" in r]
    def compound(key):
        return float(np.prod([1 + r[key] for r in valid]) - 1) if valid else None
    return dict(start=start, total=len(rows), received=sum("received" in r for r in rows), scored=len(valid),
                correct=sum(r["better"] is True for r in valid), ties=sum(r["better"] is None for r in valid),
                gains=sum(r["chosen"] > 0 for r in valid), cum=compound("chosen"), t1=compound("t1"),
                rows=rows[::-1])


def live_window(start):
    """화면과 예약 기록의 준비·조회 시작·만료 시각."""
    return start + 5 * MIN + sa.DATA_DELAY, start + 23 * MIN + GRACE, start + 24 * MIN


def payload(now=None, *, replay: bool = False) -> dict:
    """장중 표시는 개장 23~24분에만 허용한다. 복기는 지연 SIP까지 확인된 뒤 별도 요청한다."""
    stamp = sa._ts(now)
    timing = sa.timing(stamp)
    cal = config.market_calendar()
    entry = timing["entry"]
    if replay and stamp < timing["entry_open"] + 23 * MIN + sa.DATA_DELAY:
        entry = timing["decision"]
    decision = cal.previous_session(entry).date().isoformat()
    start = cal.session_open(entry)
    warm, query, deadline = live_window(start)
    signal = query - GRACE
    sip = signal + sa.DATA_DELAY
    base = dict(entry=entry, decision=decision, warm=sa._kst(warm), signal=sa._kst(signal), query=sa._kst(query),
                deadline=sa._kst(deadline), confirm=sa._kst(sip), replay=replay)

    def result(status, **kwargs):
        current = sa._ts(now)
        if not replay and current >= deadline and status in ("live", "ready"):
            status, kwargs = "expired", {}
        if now is None and not replay and warm <= stamp < deadline and status in ("expired", "blocked"):
            # 진단 시각만 남긴다. 못 받은 종목의 방향을 만들거나 미접속이라고 추정하지 않는다.
            reason = "timeout" if current >= deadline else "blocked"
            try:
                common.write_once(SEEN / entry / f"{reason}.json", dict(
                    entry=entry, requested_kst=sa._kst(stamp), ended_kst=sa._kst(current), reason=reason))
            except OSError:
                kwargs["issue"] = "지표 오류 시각을 기록하지 못했습니다"
        return dict(base, status=status, now=sa._kst(current), **kwargs)

    if not replay and stamp >= deadline:
        return result("expired")
    if replay and stamp < sip:
        return result("waiting")
    try:
        rec = sa.records(sa.N100_PICKS).get(decision)
        if not rec or sa._ts(rec["locked_at"]) > stamp:
            return result("unlocked")
        lock = _lock(rec)
        if (lock["t"], lock["e"]) != (decision, entry):
            raise ValueError("잠금 날짜 불일치")
        base["names"] = lock["names"]
        if stamp < warm:
            return result("waiting")
        key = json.dumps(lock, sort_keys=True)
        model, n, rows, gaps = _ready(key)
        if any("issue" in r for r in rows) and (replay or sa._ts(now) >= query):
            # 준비 때 일부가 빠져도 나머지 종목은 09:53 첫 기회에 바로 계산한다.
            # 첫 표시 이후 재시도할 때만 SIP를 다시 요청한다. 학습 모형은 고정이다.
            _ready.cache_clear()
        base["training_days"] = n
        base["training_gaps"] = gaps
        if replay:
            with ThreadPoolExecutor(max_workers=2) as pool:
                proxy = pool.submit(_late, lock, model, rows, "iex")
                actual = _late(lock, model, rows, "sip")
            return result("replay", picks=proxy.result(), sip=actual,
                          missing=[_missing(lock, i) for i in range(1, 4)],
                          seen=[_observation(lock, i) for i in range(1, 4)])
        if sa._ts(now) < query:
            return result("ready", issues=[f"{r['ticker']} · {r['issue']}" for r in rows if r.get("issue")])
        if sa._ts(now) >= deadline:
            return result("expired")
        return result("live", picks=_live(key, model, rows, deadline, now, n, gaps))
    except (sa.SemiAccelError, OSError, KeyError, TypeError, ValueError, manifest.ManifestMismatch) as exc:
        return result("blocked", issue=str(exc))
