"""SOXS·SOXL·SOXX 24시간 1분봉을 거래일마다 쌓는다. '실험' 탭(desk/experiments.py)의 입력이다.

- 바탕 base.parquet: 연구 테이프 2026-08-31 20:00 ET ~ 12-24 17:00 ET(make_base.py가 만든다).
- 하루 파일 days/<거래일>.csv.gz: 거래일(전날 20:00 ET ~ 그날 20:00 ET)이 끝나고 16분 뒤 한 번만 쓴다. 끝나지 않은 날은
  저장하지 않고 받은 것만 돌려준다.
- 하루 파일에는 앞 거래일 정규장 마지막 60분도 넣는다. 저장된 값과 견줘 분할·병합 배율을 구하고, 앞 가격 전체에 곱해 잇는다.
  배율이 1도 정수 배도 아니거나 고르지 않으면 잇지 않고 멈춘다(가짜 수익 방지).
- 봉이 모자란 날도 잇지 않는다. 그 뒤 날짜는 다음 실행에서 다시 받는다. 병합·분할 시행일은 밤 거래가 없어 정규장 봉만 센다.
- 저장소가 공개라 바탕과 하루 파일은 Git에 올리지 않는다. 하루 파일은 Alpaca에서 다시 받을 수 있다.
"""

from __future__ import annotations

import gzip
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import semi_accel as sa
from .common import replacing
from .soxs_rules import ET, MIN, session_start

SYMBOLS = ("SOXS", "SOXL", "SOXX")
COLUMNS = ["t", "o", "h", "l", "c", "v", "ok"]
FOLDER = config.CACHE / "experiments" / "soxs_flow"
BASE = FOLDER / "base.parquet"
DAYS = config.record_dir(FOLDER / "days")
BASE_LAST = "2026-12-24"        # 바탕이 다 덮는 마지막 거래일
OVERLAP = 60                    # 앞 정규장 끝에서 겹쳐 받는 분
DELAY = 16 * MIN                # 무료 키는 15분 안의 봉을 주지 않는다
SAME = 2e-4                     # 겹친 종가가 같다고 보는 차이. 12/10~24 재수신에서 벗어난 봉은 0개였다
REGULAR, ALL_DAY = .90, .60     # 정규장·하루 전체에 있어야 할 봉의 몫. 2026년 정규장은 100%, 12월 하루는 80~96%였다
NIGHT_OPEN = 60 * MIN           # 야간 거래는 거래일 시작(20:00 ET) 한 시간 뒤인 21:00 ET에 열린다(2026-12-06부터)
JUMP = (.55, 1.8)               # 이웃한 두 봉이 이보다 크게 벌어지면 분할 처리가 어긋난 것으로 본다


class TapeError(Exception):
    """봉을 이을 수 없는 이유를 담은 한국어 오류."""


def _next(day: str) -> str:
    return config.market_calendar().next_session(day).date().isoformat()


def day_end(day: str) -> int:
    return pd.Timestamp(f"{day} 20:00", tz=ET).value


def _hours(day: str) -> tuple[int, int]:
    cal = config.market_calendar()
    return cal.session_open(day).value, cal.session_close(day).value


def _get(symbol: str, start: int, end: int) -> pd.DataFrame:
    """start~end(봉 시작 시각)의 1분봉."""
    rows = sa._fetch_window([symbol], pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), sa._headers(), "1Min").get(symbol, [])
    d = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v"])
    d["t"] = pd.DatetimeIndex(pd.to_datetime(d.t, utc=True)).as_unit("ns").asi8
    return d.astype({k: float for k in "ohlcv"}).drop_duplicates("t", keep="last").sort_values("t", ignore_index=True)


def _fetch(day: str, end: int) -> dict[str, pd.DataFrame]:
    before = _hours(config.market_calendar().previous_session(day).date().isoformat())[1] - OVERLAP * MIN
    with ThreadPoolExecutor(len(SYMBOLS)) as pool:
        got = pool.map(lambda s: _get(s, before, end - MIN), SYMBOLS)
    return dict(zip(SYMBOLS, got))


def _ratio(old: pd.DataFrame, new: pd.DataFrame, name: str) -> float:
    """겹친 봉의 새 종가 / 저장된 종가. 1이거나 정수 배(병합·분할)여야 한다."""
    j = old[["t", "c"]].merge(new[["t", "c"]], on="t", suffixes=("", "_new"))
    if len(j) < OVERLAP / 2:
        raise TapeError(f"{name}: 앞 거래일과 겹치는 봉이 {len(j)}개뿐입니다")
    r = (j.c_new / j.c).to_numpy()
    m = float(np.median(r))
    n = round(m) if m >= 1 else 1 / round(1 / m)
    if abs(m / n - 1) > 1e-3 or (np.abs(r / m - 1) > 1e-3 + SAME).mean() > .1:
        raise TapeError(f"{name}: 다시 받은 앞 거래일 가격이 저장된 값과 다릅니다(중앙 {m:.4f}배)")
    return float(n)


def join(bars: dict, new: dict, day: str, end: int) -> dict:
    """앞 봉에 거래일 하나를 잇는다. 이상하면 TapeError."""
    start, (a, z), out = session_start(day), _hours(day), {}
    for s in SYMBOLS:
        old, d, name = bars[s], new[s], f"{day} {s}"
        k = _ratio(old, d, name)
        add = d[(d.t >= start) & (d.t < end)]
        for lo, hi, need, what in ((a, min(z, end), REGULAR, "정규장"), (start + NIGHT_OPEN, min(end, z + 240 * MIN), ALL_DAY, "하루")):
            if k != 1 and what == "하루":      # 병합·분할 시행일은 전날 밤부터 08~09시 ET까지 거래가 없다(2026년 실제 18건)
                continue
            minutes = (hi - lo) // MIN
            have = int(((add.t >= lo) & (add.t < hi)).sum())
            if minutes >= 60 and have < need * minutes:
                raise TapeError(f"{name}: {what} 봉이 {minutes}개 중 {have}개뿐입니다")
        if k != 1:
            old = old.assign(**{c: old[c] * k for c in "ohlc"}, v=old.v / k)
        x = pd.concat([old, add.assign(ok=True)[COLUMNS]], ignore_index=True)
        gap = x.o.to_numpy()[-len(add) or len(x):] / x.c.shift().to_numpy()[-len(add) or len(x):]
        if len(gap) and not (JUMP[0] < gap.min() and gap.max() < JUMP[1]):
            raise TapeError(f"{name}: 이웃한 봉의 가격이 {gap.min():.2f}~{gap.max():.2f}배로 끊깁니다")
        out[s] = x
    return out


def _save(path: Path, new: dict) -> None:
    text = pd.concat([d.assign(symbol=s) for s, d in new.items()]).to_csv(index=False, lineterminator="\n")
    with replacing(path) as temp:
        temp.write_bytes(gzip.compress(text.encode(), mtime=0))
    if gzip.decompress(path.read_bytes()).decode() != text:
        path.unlink()
        raise TapeError(f"{path.name}: 쓴 파일이 원본과 다릅니다")


def _read(path: Path) -> dict:
    d = pd.read_csv(path, float_precision="round_trip")
    return {s: d[d.symbol == s].drop(columns="symbol").reset_index(drop=True) for s in SYMBOLS}


def base() -> dict:
    if not BASE.exists():
        raise TapeError(f"바탕 봉이 없습니다. py {FOLDER.relative_to(config.ROOT).as_posix()}/make_base.py 로 만드세요")
    d = pd.read_parquet(BASE)
    return {s: d[d.symbol == s][COLUMNS].reset_index(drop=True) for s in SYMBOLS}


def load(now=None) -> dict:
    """{bars: {종목: 봉}, through: 이 시각까지의 봉은 다 있다(ns), issues: [문장]}"""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    limit = (now.value - DELAY) // MIN * MIN        # 이 시각까지 끝난 봉만 받는다
    bars, through, day, issues = base(), day_end(BASE_LAST), _next(BASE_LAST), []
    while session_start(day) < limit:
        end = min(day_end(day), limit)
        path = DAYS / f"{day}.csv.gz"
        saved = next((p for p in (path, config.real_record(path)) if p.exists()), None)
        try:
            new = _read(saved) if saved else _fetch(day, end)
            bars = join(bars, new, day, end)
            if saved is None and end == day_end(day):
                try:
                    _save(path, new)
                except PermissionError:     # 다른 프로세스가 같은 날을 쓰는 중이다. 저장이 안 됐으면 다음 실행에서 다시 받는다
                    pass
        except (TapeError, sa.SemiAccelError) as exc:
            issues.append(f"1분봉을 {pd.Timestamp(through, tz='UTC').tz_convert(config.KST):%m/%d %H:%M}까지만 이었습니다. {exc}")
            break
        through, day = end, _next(day)
    else:
        through = max(through, limit)               # 주말·휴장이라 새 봉이 없다
    return dict(bars=bars, through=through, issues=issues)
