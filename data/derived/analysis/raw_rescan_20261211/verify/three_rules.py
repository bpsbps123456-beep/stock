"""세 규칙 함께 보기 — 2026-12-11 사용자 질문.

"1번 2번도 좋고 그리고 soxs 장중(나는 프리장 주간거래 둘다가능해요) 이렇게 하면 3개 남길만한건가?"

결과를 보기 전에 아래 정의를 고정해 커밋한다. 비용 0%, 매개변수 탐색 없음.

규칙(재시험 기본 설정 그대로):
  ① soxs-prev-sma5-open: SOXS 전 정규장 종가 > 직전 5개 완전 정규장 종가 평균 → 정규장 시가 매수, 종가 경매 매도.
  ② soxl-pre-gap3-soxs-0945: SOXL 08:59 ET 1분 종가 ≥ 전 정규장 종가 × 1.03
     → SOXS 09:00 봉 종가(09:01) 매수, 09:44 봉 종가(09:45) 매도.
  ③ soxs-minute-pullback-b50: 1분 둘째 음봉 + 2분 5봉 +0.5% 이상 + 3분 양봉 5개 연속
     → 다음 실행 1분봉 시가, +2% 목표, 손절 없음, C1 종가 경매.
원장은 각 후보 코드(① rescan.py, ② retest.py, ③ simulation.py)를 그대로 불러 만든다.
7/1~12/10 거래 수·누적이 보고서와 다르면 멈춘다.

재는 것:
  - 겹침: 보유 구간 [진입, 청산)이 겹친 거래 수와 날 수, 동시 보유 최대 개수.
  - 1/3 고정 배분 합산: 각 몫은 자기 거래만 복리하고 재배분하지 않는다. 구간 시작마다 1/3로 새로 나눈다.
    셋 다 SOXS라 보유 중 평가는 SOXS 1분 종가로 한다.
    최대 낙폭은 청산 시점 실현 자산과 1분 평가 자산 둘 다 낸다.
  - 각 규칙의 보유 중 최대 역행(진입가 대비 보유 봉 1분 저가 최저).
  - ③은 청산 종류·세션·한국 시각과 보유 시간도 낸다.
구간: 7/1~12/10 본 구간, 7~9월, 10~12월. 1~6월은 장세 위험 한 줄용이다.

실행: py -B data/derived/analysis/raw_rescan_20261211/verify/three_rules.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CANDS = ROOT / "cands"
OUT = ROOT / "results/three_rules.json"
for sub in ("p2_soxs_min_code", "p2_gap_code", "soxs-prev-sma5-open/code"):
    sys.path.insert(0, str(CANDS / sub))
import rescan as DAY  # noqa: E402  ①
import retest as GAP  # noqa: E402  ②
import simulation as SIM  # noqa: E402  ③
from rules import CANDIDATES  # noqa: E402
from gbrc import manifest  # noqa: E402

ET = "America/New_York"
KST = "Asia/Seoul"
MIN = SIM.MIN
WINDOWS = {"main": ("2026-07-01", "2026-12-11"), "q3": ("2026-07-01", "2026-10-01"),
           "q4": ("2026-10-01", "2026-12-11"), "h1": ("2026-01-02", "2026-07-01")}
EXPECT = {"sma5": (58, 2.553602000165012), "gap3": (45, 0.7564761626959073), "b50": (122, 7.877664193998701)}
NAMES = {"sma5": "① SOXS 전일 종가>5일선 시가→종가", "gap3": "② SOXL 프리장 +3% → SOXS 09:01→09:45",
         "b50": "③ SOXS B50 분봉 눌림 +2%"}


def stamp(day):
    return pd.Timestamp(day, tz=ET).value


def frame(entry_ns, exit_ns, entry_px, ret, kind=0):
    out = pd.DataFrame({"entry_ns": np.asarray(entry_ns, np.int64), "exit_ns": np.asarray(exit_ns, np.int64),
                        "entry_px": np.asarray(entry_px, float), "ret": np.asarray(ret, float),
                        "kind": np.broadcast_to(np.asarray(kind, int), len(np.asarray(ret)))})
    out = out.sort_values("entry_ns").reset_index(drop=True)
    if (out.exit_ns <= out.entry_ns).any() or (out.entry_ns.to_numpy()[1:] < out.exit_ns.to_numpy()[:-1]).any():
        raise ValueError("한 규칙 안에서 거래가 겹치거나 순서가 틀렸습니다.")
    return out


def ledger_sma5():
    days, _, _ = DAY.load_sessions(manifest.verify(DAY.MANIFEST))
    tr = DAY.trades_for(days, "sma", {"lookback": 5, "threshold": 0.0, "exit_et": "close"})
    return frame([pd.Timestamp(t).value for t in tr.entry_ts], [pd.Timestamp(t).value for t in tr.exit_ts],
                 tr.entry_price, tr["return"])


def ledger_gap3():
    tr, _ = GAP.Replay(False).trades(GAP.Setting(3, "09:00", "09:45"))
    days = [f"{d:%Y-%m-%d}" for d in tr.index]
    return frame([pd.Timestamp(f"{d} 09:01", tz=ET).value for d in days],
                 [pd.Timestamp(f"{d} 09:45", tz=ET).value for d in days], tr["entry"], tr["ret"])


def ledger_b50(research):
    spec = CANDIDATES["soxs-minute-pullback-b50"]
    raw = research.run(spec, spec["base"])
    picked = []
    for a, b, flat in ((stamp("2026-01-02"), stamp("2026-07-01"), True), (stamp("2026-07-01"), SIM.END, False)):
        tr = SIM.choose(raw, a, b, flat_at=b if flat else None)
        picked.append(tr.loc[tr.exit != SIM.PENDING])
    tr = pd.concat(picked)
    return frame(tr.entry, tr.exit, tr.entry_px, tr.ret, tr.kind)


def pick(tr, window):
    a, b = (stamp(x) for x in WINDOWS[window])
    return tr.loc[(tr.entry_ns >= a) & (tr.entry_ns < b)].reset_index(drop=True)


def mdd(equity):
    equity = np.r_[1.0, equity]
    return float(np.min(equity / np.maximum.accumulate(equity) - 1.0))


class Marks:
    """SOXS 1분봉(엔진 원자료, 7/1 뒤 12/10 증분 포함)으로 보유 중 평가·역행을 잰다."""

    def __init__(self, minute):
        ns, close, low = minute["ns"], minute["c"], minute["l"]
        if np.any(np.diff(ns) <= 0):
            keep = np.r_[np.diff(ns) > 0, True]   # 같은 시각이 둘이면 뒤 행을 쓴다
            ns, close, low = ns[keep], close[keep], low[keep]
        self.start, self.end, self.close, self.low = ns, ns + MIN, close, low

    def equity(self, tr, lo, hi):
        """격자 [lo, hi)의 봉 끝마다 한 몫의 자산: 진입 전 이전 자산, 보유 중 1분 종가 평가, 청산 뒤 실현."""
        eq = np.ones(hi - lo)
        value = 1.0
        for t in tr.itertuples():
            a = np.searchsorted(self.end, t.entry_ns, "right") - lo
            b = np.searchsorted(self.end, t.exit_ns, "left") - lo
            eq[a:b] = value * self.close[lo + a: lo + b] / t.entry_px
            value *= 1.0 + t.ret
            eq[b:] = value
        return eq

    def holding(self, tr, lo, hi):
        busy = np.zeros(hi - lo, bool)
        for t in tr.itertuples():
            a = np.searchsorted(self.end, t.entry_ns, "right") - lo
            b = np.searchsorted(self.end, t.exit_ns, "left") - lo
            busy[a:b] = True
        return busy

    def mae(self, tr):
        out = []
        for t in tr.itertuples():
            j, k = np.searchsorted(self.start, (t.entry_ns, t.exit_ns), "left")
            out.append(float(self.low[j:k].min() / t.entry_px - 1.0) if k > j else 0.0)
        return np.asarray(out)


def realized(tr, times):
    eq = np.r_[1.0, np.cumprod(1.0 + tr.ret.to_numpy())]
    return eq[np.searchsorted(tr.exit_ns.to_numpy(), times, "right")]


def combine(marks, ledgers, window):
    parts = {key: pick(tr, window) for key, tr in ledgers.items()}
    start = stamp(WINDOWS[window][0])
    last = max([stamp(WINDOWS[window][1])] + [int(p.exit_ns.max()) for p in parts.values() if len(p)])
    lo = int(np.searchsorted(marks.end, start, "left"))
    hi = int(np.searchsorted(marks.end, last, "right"))
    paths = {key: marks.equity(p, lo, hi) for key, p in parts.items()}
    busy = sum(marks.holding(p, lo, hi).astype(int) for p in parts.values())
    times = np.unique(np.concatenate([p.exit_ns.to_numpy() for p in parts.values()]))
    real = np.mean([realized(p, times) for p in parts.values()], axis=0)
    mixed = np.mean(list(paths.values()), axis=0)
    dates = pd.to_datetime(marks.end[lo:hi]).tz_localize("UTC").tz_convert(ET).strftime("%Y-%m-%d")
    per_day = pd.Series(busy).groupby(dates).max()
    single = {key: dict(n=len(p), cum=float(np.prod(1.0 + p.ret) - 1.0),
                        mdd_closed=mdd(np.cumprod(1.0 + p.ret.to_numpy())), mdd_minute=mdd(paths[key]))
              for key, p in parts.items()}
    return dict(window=WINDOWS[window], each=single,
                third_each=dict(cum=float(np.mean([1.0 + s["cum"] for s in single.values()]) - 1.0),
                                mdd_closed=mdd(real), mdd_minute=mdd(mixed)),
                max_open=int(busy.max()), days_two_plus=int((per_day >= 2).sum()),
                days_three=int((per_day >= 3).sum()), days_any=int((per_day >= 1).sum()))


def overlap(a, b):
    hit = [bool(((b.entry_ns < t.exit_ns) & (b.exit_ns > t.entry_ns)).any()) for t in a.itertuples()]
    return int(sum(hit))


def session(ns):
    t = pd.Timestamp(int(ns), tz="UTC").tz_convert(ET)
    hm = t.hour * 60 + t.minute
    if 570 <= hm < 960:
        return "정규장"
    if 240 <= hm < 570:
        return "프리장"
    if 960 <= hm < 1200:
        return "애프터"
    return "야간(주간거래)"


def b50_detail(tr, marks):
    target = tr.kind.to_numpy() == 1
    bar = np.where(target, tr.exit_ns - MIN, tr.exit_ns)
    kst_hour = pd.to_datetime(bar).tz_localize("UTC").tz_convert(KST).hour
    mae = marks.mae(tr)
    hold = (tr.exit_ns - tr.entry_ns) / 3.6e12
    return dict(
        n=len(tr), target_hits=int(target.sum()), deadline_exits=int((~target).sum()),
        deadline_mean=float(tr.ret[~target].mean()) if (~target).any() else None,
        worst_trade=float(tr.ret.min()),
        entry_sessions=pd.Series([session(x) for x in tr.entry_ns]).value_counts().to_dict(),
        target_exit_sessions=pd.Series([session(x) for x in bar[target]]).value_counts().to_dict(),
        target_exit_kst_00_08=int(((kst_hour < 8) & target).sum()),
        mae_worst=float(mae.min()), mae_median=float(np.median(mae)),
        mae_below_5=int((mae < -0.05).sum()), mae_below_10=int((mae < -0.10).sum()),
        hold_hours_median=float(np.median(hold)), hold_hours_max=float(hold.max()))


def main():
    research = SIM.Research()
    ledgers = {"sma5": ledger_sma5(), "gap3": ledger_gap3(), "b50": ledger_b50(research)}
    for key, (n, cum) in EXPECT.items():
        got = pick(ledgers[key], "main")
        got_cum = float(np.prod(1.0 + got.ret) - 1.0)
        if len(got) != n or abs(got_cum - cum) > 1e-9:
            raise SystemExit(f"{key} 원장이 보고서와 다름: {len(got)}번 {got_cum:.6f} (기대 {n}번 {cum:.6f})")
    marks = Marks(research.minute)
    main_part = {key: pick(tr, "main") for key, tr in ledgers.items()}
    b50_main = main_part["b50"]
    result = dict(
        question="1번 2번도 좋고 그리고 soxs 장중(프리장·주간거래 가능) — 3개 남길 만한가",
        rules=NAMES, cost="0%", weighting="1/3 고정 배분, 몫마다 자기 거래만 복리, 구간 시작마다 새로 나눔",
        windows={w: combine(marks, ledgers, w) for w in WINDOWS},
        overlap_main=dict(
            sma5_with_gap3=overlap(main_part["sma5"], main_part["gap3"]),
            sma5_with_b50=overlap(main_part["sma5"], b50_main),
            gap3_with_b50=overlap(main_part["gap3"], b50_main)),
        mae_main={key: dict(worst=float(m.min()), median=float(np.median(m)))
                  for key, m in ((k, marks.mae(p)) for k, p in main_part.items())},
        b50_main=b50_detail(b50_main, marks))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
