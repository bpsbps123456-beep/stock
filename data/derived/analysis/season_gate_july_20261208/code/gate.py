"""시즌 계기판 '급락 경계'(SOXX 종가 < 그날 포함 20일 단순평균 → 다음 미국 정규장 시가부터 현금)를
데스크 전략에 얹은 7월 이후 원화 비교(미국 6/30 종가 → 12/7 종가, 한국 종가 환산). 2026-12-08, claude.

사전 선언(결과 보기 전):
- 신호 정의는 desk/season.py 그대로다(SMA 20, 직전 확정 종가로 그날 개장 결정, 20일 미만 자료는 '위'로 본다).
- 얹는 곳 셋: ① §3.1 전환(사용자 실제 주문 초안) ② 주간 7종목 ③ SOXX 한 종목. 급락 경계 날은 전부 달러 현금,
  풀리면 그날 개장에 전략의 지금 비중으로 다시 산다(desk_indicator_july_20261208 overlay.simulate의 대피·재매수 방식).
- 비용 편도 0%(본값, docs/desk_system.md §1)·0.1%·0.25%(민감도), 체결 하루 늦게. 기간 7월 이후·3분기·10월 이후(최근 분기)·종이 기록 뒤(11/20~)·월별.
- 대조군 둘: (a) 같은 평균 주식 비중을 매일 고정으로 들기, (b) 7월 이후 '현금 구간 길이'와 '보유 구간 길이'를
  무작위로 섞은 가짜 신호 2,000개(같은 현금 일수·같은 전환 횟수).
- 이동 전방: 매월 초 직전 2개월에 급락 경계가 도움이 됐으면(얹은 쪽 수익 > 안 얹은 쪽) 그 달에 쓴다.
- 참고(판정에 안 씀): 이평 길이 10·50·100일 같은 방식, 계기판 '두 다이얼'의 7월 이후 사후 재생값.
사용: py data/derived/analysis/season_gate_july_20261208/code/gate.py → summary.json, daily.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data/derived/analysis/desk_indicator_july_20261208/code"))
import overlay as O  # noqa: E402  (같은 날 7월 이후 점검들의 공용 틀: 재측정 원장 재현 확인 포함)

START, LAST_US, Q4 = O.START, O.LAST_US, "2026-09-30"
PAPER_FROM = "2026-11-19"  # 계기판 종이 기록 첫 세션 11/20의 직전 종가
MAIN_SMA = 20
N_RANDOM = 2000
MAIN_COST = 0.0  # 연구 본값 비용 0%(docs/desk_system.md §1, 2026-12-08 사용자 재확인). 0.1·0.25%는 민감도


def soxx_up(p: O.Panel, n: int) -> pd.Series:
    c = p.book.cls["SOXX"].astype(float).reindex(p.book.days)
    sma = c.rolling(n).mean()
    return (c >= sma) | sma.isna()      # 계기판처럼 SMA 미확정은 '위'(현금 아님)


def gate_mask(p: O.Panel, up: pd.Series, lag: int = 0) -> np.ndarray:
    """mask[i] = 세션 i 개장 때 주식 보유 허용(직전 확정 종가 기준). lag=1이면 하루 늦게 반영."""
    days = p.book.days
    rows = [days[p.k0 + i - 1 - lag] for i in range(len(p.days))]
    ok = up.loc[rows].to_numpy(bool)
    return np.repeat(ok[:, None], len(p.tickers), axis=1)


def run(p, dec, tgt, cost, mask=None, under=None):
    eq, w, sells, buys = O.simulate(p, dec, tgt, cost, mask=mask, under=under)
    return O.krw(p, eq), w


def runs_of(flags: np.ndarray) -> list[tuple[bool, int]]:
    out = []
    for f in flags:
        if out and out[-1][0] == f:
            out[-1] = (f, out[-1][1] + 1)
        else:
            out.append((bool(f), 1))
    return out


def shuffled(flags: np.ndarray, rng) -> np.ndarray:
    """같은 첫 상태로 시작해 보유·현금 구간 길이를 각각 무작위로 섞어 다시 잇는다(현금 일수·전환 횟수 보존)."""
    r = runs_of(flags)
    on = [n for f, n in r if f]
    off = [n for f, n in r if not f]
    rng.shuffle(on)
    rng.shuffle(off)
    seq, first = [], r[0][0]
    a, b = (on, off) if first else (off, on)
    for k in range(len(r)):
        src = a if k % 2 == 0 else b
        state = first if k % 2 == 0 else not first
        seq.extend([state] * src[k // 2])
    return np.array(seq, bool)


def window_ret(s: pd.Series, a: str, b: str) -> float:
    return float(s.loc[b] / s.loc[a] - 1)


def stats(series: dict, a: str, b: str) -> dict:
    return O.stats(series, a, b)


def main():
    p = O.Panel()
    plans = {"switch": p.switch_plan(), "base": p.weekly_plan()}
    days = p.days
    sel = [i for i, d in enumerate(days) if START < d <= LAST_US]
    july_i0 = sel[0]
    series, info = {}, {"checks": {}}
    ups = {n: soxx_up(p, n) for n in (10, 20, 50, 100)}
    for name, (dec, tgt, mode) in plans.items():
        base = {}
        for cost in (0.0, 0.001, 0.0025):
            base[cost], w = run(p, dec, tgt, cost)
            series[f"{name}|{cost:g}"] = base[cost]
            if cost == MAIN_COST:
                under = w
        ledger = p.switch_ledger if name == "switch" else p.base_ledger
        d0 = [d for d in days if d <= O.ANCHOR]
        mine, theirs = base[0.001].loc[d0], ledger.krw10.loc[d0]
        err = float((mine / mine.iat[0] - theirs / theirs.iat[0]).abs().max())
        info["checks"][f"{name} 원장 재현 최대 오차(1/2~11/19)"] = err
        assert err < 1e-4, (name, err)
        for n, up in ups.items():
            for lag in (0, 1):
                if (n != MAIN_SMA) and lag:
                    continue
                mask = gate_mask(p, up, lag)
                for cost in ((0.0, 0.001, 0.0025) if (n == MAIN_SMA and lag == 0) else (MAIN_COST,)):
                    eq, w2 = run(p, dec, tgt, cost, mask=mask, under=under)
                    series[f"{name}+sma{n}{'_lag1' if lag else ''}|{cost:g}"] = eq
                    if n == MAIN_SMA and lag == 0 and cost == MAIN_COST:
                        expo = w2[sel].sum(axis=1)
                        info[f"{name} 평균 주식 비중(7월 이후)"] = {"급락 경계 얹음": float(expo.mean()),
                                                         "안 얹음": float(under[sel].sum(axis=1).mean())}
        # (a) 같은 평균 비중 고정: 안 얹은 경로의 달러 일수익 × x + 현금(달러) × (1 − x), 매일 맞춤(비용 없음)
        usd = (base[MAIN_COST] / pd.Series(p.fx[1:] / p.fx[0], index=days)).to_numpy()
        x = info[f"{name} 평균 주식 비중(7월 이후)"]["급락 경계 얹음"] / info[f"{name} 평균 주식 비중(7월 이후)"]["안 얹음"]
        mix = np.ones(len(days))
        for i in range(1, len(days)):
            mix[i] = mix[i - 1] * (1 + x * (usd[i] / usd[i - 1] - 1)) if i > july_i0 else usd[i] / usd[0]
        series[f"{name}+same_exposure|{MAIN_COST:g}"] = pd.Series(mix * p.fx[1:] / p.fx[0], index=days)
        # (b) 무작위 현금 구간: 7월 이후 구간만 섞는다(그 전은 실제 신호 그대로)
        real = gate_mask(p, ups[MAIN_SMA])[:, 0]
        rng = np.random.default_rng(20261208)
        rand = []
        for _ in range(N_RANDOM):
            fake = real.copy()
            fake[july_i0:] = shuffled(real[july_i0:], rng)
            eq, _ = run(p, dec, tgt, MAIN_COST, mask=np.repeat(fake[:, None], len(p.tickers), axis=1), under=under)
            rand.append((window_ret(eq, START, LAST_US), window_ret(eq, Q4, LAST_US)))
        rand = np.array(rand)
        actual = series[f"{name}+sma{MAIN_SMA}|{MAIN_COST:g}"]
        a_all, a_q4 = window_ret(actual, START, LAST_US), window_ret(actual, Q4, LAST_US)
        info[f"{name} 무작위 현금 구간 대조"] = {
            "실제 급락 경계 7월 이후": a_all, "무작위 중앙값 7월 이후": float(np.median(rand[:, 0])),
            "실제 백분위 7월 이후": float((rand[:, 0] < a_all).mean()),
            "실제 급락 경계 10월 이후": a_q4, "무작위 중앙값 10월 이후": float(np.median(rand[:, 1])),
            "실제 백분위 10월 이후": float((rand[:, 1] < a_q4).mean()),
            "현금 구간·보유 구간 수(7월 이후)": [sum(1 for f, _ in runs_of(real[july_i0:]) if not f),
                                          sum(1 for f, _ in runs_of(real[july_i0:]) if f)],
            "현금 일수(7월 이후)": int((~real[july_i0:]).sum()), "세션 수(7월 이후)": len(sel)}
    # SOXX 한 종목(달러): 보유 대 급락 경계 현금, 편도 0.1%
    c = p.book.cls["SOXX"].astype(float)
    o = p.book.opn["SOXX"].astype(float)
    up = ups[MAIN_SMA]
    bd = p.book.days
    k_start = bd.index(START)
    hold, gated, pos = [1.0], [1.0], bool(up.iat[k_start - 1])   # 6/30 종가 때 보유 여부 = 6/29 종가 판정(비용 0%)
    for k in range(k_start + 1, bd.index(LAST_US) + 1):
        hold.append(hold[-1] * c.iat[k] / c.iat[k - 1])
        v = gated[-1]
        want = bool(up.iat[k - 1])
        if pos:
            v *= o.iat[k] / c.iat[k - 1]
        if want != pos:
            v *= 1 - MAIN_COST
            pos = want
        if pos:
            v *= c.iat[k] / o.iat[k]
        gated.append(v)
    sidx = bd[k_start:bd.index(LAST_US) + 1]
    series["SOXX 보유(달러)"] = pd.Series(hold, index=sidx)
    series["SOXX+급락 경계(달러)"] = pd.Series(gated, index=sidx)
    # 급락 경계 구간(7월 이후)
    flags = up.loc[[d for d in bd if START <= d <= LAST_US]]
    spans, cur = [], None
    for d, f in flags.items():
        if not f and cur is None:
            cur = d
        if f and cur is not None:
            spans.append((cur, prev))
            cur = None
        prev = d
    if cur is not None:
        spans.append((cur, "진행 중"))
    info["급락 경계 구간(그날 종가로 판정, 다음 개장부터 현금)"] = spans
    # 이동 전방: 매월 초 직전 2개월 얹은 쪽이 나았으면 그 달에 얹는다(전환 전략, 편도 0.1%)
    month_ends = pd.Series(days, index=pd.to_datetime(days)).groupby(pd.to_datetime(days).to_period("M")).last()
    ends = month_ends.tolist()                       # 각 달 마지막 세션(12월은 12/7)
    roll = []
    for name in ("switch", "base"):
        b, g = series[f"{name}|{MAIN_COST:g}"], series[f"{name}+sma{MAIN_SMA}|{MAIN_COST:g}"]
        value, rows = 1.0, []
        for k in range(2, len(ends) - 1):            # 결정 시점 ends[k](전달 마지막 종가) → 적용 구간 ends[k]~ends[k+1]
            if ends[k] < START:
                continue
            prior = window_ret(g, ends[k - 2], ends[k]) - window_ret(b, ends[k - 2], ends[k])
            use = prior > 0
            r = window_ret(g if use else b, ends[k], ends[k + 1])
            value *= 1 + r
            rows.append({"month": ends[k + 1][:7], "use_gate": bool(use), "prior_2m_edge": prior, "ret": r})
        roll.append({"strategy": name, "months": rows, "total": value - 1})
    info["이동 전방(직전 2개월에 도움 됐으면 얹기)"] = roll
    # 계기판 '두 다이얼' 사후 재생(달러, 비용 없음) — 화면 값과 같은 계산
    try:
        from desk import season
        res = season.compute(p.book, p.path)
        jd = res["days"].index(next(d for d in res["days"] if d >= "2026-07-01"))
        q4d = res["days"].index(next(d for d in res["days"] if d >= "2026-10-01"))
        info["계기판 사후 재생(달러, 비용 없음)"] = {
            nm: {"7월 이후": float(s[-1] / s[jd - 1] - 1), "10월 이후": float(s[-1] / s[q4d - 1] - 1)}
            for nm, s in (("현행 7종목", res["cls"]["MOM"]), ("두 다이얼", res["dials"]["dial2"]["close"]),
                          ("성격 다이얼", res["dials"]["dial1"]["close"]), ("QQQ", res["cls"]["QQQ"]))}
    except Exception as exc:  # 계기판 계산이 안 되면 참고값만 비운다(판정에 안 씀)
        info["계기판 사후 재생(달러, 비용 없음)"] = f"계산 실패: {exc}"
    # 달러 기준(계기판 화면 값과 비교용)과 원/달러 변화
    fxr = pd.Series(p.fx[1:] / p.fx[0], index=days)
    c0 = f"{MAIN_COST:g}"
    usd = {k: series[v] / fxr for k, v in (("전환", f"switch|{c0}"), ("전환+급락 경계", f"switch+sma{MAIN_SMA}|{c0}"),
                                            ("7종목", f"base|{c0}"), ("7종목+급락 경계", f"base+sma{MAIN_SMA}|{c0}"))}
    info["달러 기준"] = {w: stats(usd, a, b) for w, (a, b) in {"7월 이후": (START, LAST_US), "10월 이후": (Q4, LAST_US)}.items()}
    info["원/달러 변화(6/30→12/7, 데스크 환율)"] = float(fxr.loc[LAST_US] / fxr.loc[START] - 1)
    # 하루 늦게 반영했을 때 차이를 만든 날(전환 전략, 원화 일수익 %p)
    r0 = series[f"switch+sma{MAIN_SMA}|{c0}"].pct_change()
    r1 = series[f"switch+sma{MAIN_SMA}_lag1|{c0}"].pct_change()
    dd = (r1 - r0).loc[[d for d in days if START < d <= LAST_US]]
    top = dd.abs().sort_values(ascending=False).head(8).index
    info["하루 늦게 반영 차이 상위 8일(전환, %p)"] = {d: {"바로": float(r0[d]), "하루 늦게": float(r1[d]),
                                                  "전략 자체": float(series[f"switch|{c0}"].pct_change()[d])} for d in top}
    july = pd.read_csv(O.JULY, index_col="us_date")
    kdays = [d for d in days if d >= START]
    frame = pd.DataFrame({k: v.reindex(kdays) for k, v in series.items()})
    frame["time"], frame["koact"], frame["krx_date"] = (july[c].reindex(kdays) for c in ("time", "koact", "krx_date"))
    frame.index.name = "us_date"
    frame.to_csv(OUT / "daily.csv", float_format="%.9f", lineterminator="\n")
    pick = {"전환": frame[f"switch|{c0}"], "전환+급락 경계": frame[f"switch+sma{MAIN_SMA}|{c0}"],
            "7종목": frame[f"base|{c0}"], "7종목+급락 경계": frame[f"base+sma{MAIN_SMA}|{c0}"],
            "TIME": frame["time"], "KoAct": frame["koact"]}
    windows = {"7월 이후": (START, LAST_US), "3분기": (START, Q4), "10월 이후": (Q4, LAST_US),
               "종이 기록 뒤(11/20~)": (PAPER_FROM, LAST_US)}
    ends2 = month_ends[month_ends >= START].tolist()
    months = {(b[:7] if b != LAST_US else b[:7] + "(1~7일)"): (a, b) for a, b in zip(ends2[:-1], ends2[1:])}
    variants = {k: frame[k] for k in frame.columns if k not in ("krx_date",) and not k.startswith("SOXX")}
    summary = {"windows": {k: stats(pick, a, b) for k, (a, b) in windows.items()},
               "months": {k: stats(pick, a, b) for k, (a, b) in months.items()},
               "variants": {k: stats(variants, a, b) for k, (a, b) in windows.items()},
               "soxx_usd": {k: stats({"보유": series["SOXX 보유(달러)"], "급락 경계": series["SOXX+급락 경계(달러)"]}, a, b)
                            for k, (a, b) in windows.items()},
               "krx_dates": {k: [frame.at[a, "krx_date"], frame.at[b, "krx_date"]] for k, (a, b) in {**windows, **months}.items()},
               **info}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    for block in ("windows", "months"):
        for k, v in summary[block].items():
            print(f"{k:14s}", " | ".join(f"{c} {v[c]['ret']*100:+.2f}% ({v[c]['mdd']*100:.1f})" for c in pick))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("windows", "months", "variants", "krx_dates")},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
