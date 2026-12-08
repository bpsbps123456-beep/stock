"""거인의 어깨 ◆ 대 추세 등급 S — 같은 주간 규칙으로 2026년 맞대결 (2026-12-08, Path-Q 연구).

사용자 질문(2026-12-08): "추세 등급과 거인의 어깨 중 뭐가 수익률이 높아? 하락장을 생각하면 거인의 어깨는
버리고 추세 등급만 남기는 게 낫나?"

방법(결과를 보기 전에 정함, report.md '방법'과 같다)
- 결정일: 2026년 매주 마지막 미국 거래일 종가. 그날까지의 자료로 두 탭이 그날 보였을 표시를 데스크 코드 그대로
  다시 계산한다(추세: desk/trend.py indicators·score_table·grade_table, 거인: desk/giant.py find_anchor·
  stock_metrics·rank_and_check).
- 체결: 다음 미국 거래일 시가에 같은 금액으로 사서 다음 결정의 체결 시가까지 든다(주간 교체). 수수료 0(§1),
  편도 10bp는 보조 줄.
- 대상: 미국 상장만(사용자는 미국 주식만 매매, docs/desk_system.md §1).
  추세 S·S+A: 그 결정일까지 공개된 두 펀드 PDF의 보유 종목(탭과 같은 모집단, 순위는 미국 보유끼리).
  거인 ◆: AI_UNIVERSE 전체(아시아 포함)로 네 조건을 계산하고 미국 상장 ◆만 산다. ◆가 없으면 탭의 보류 안내대로
  AI 유니버스 미국 전체를 든다(비면 현금안은 참고).
- 비교: 두 펀드 미국 보유 전체, AI 유니버스 미국 전체, QQQ, SOXX.
- 구간: 2026 전체, SOXX 종가 고점·저점으로 나눈 상승기·7월 급락·반등·최근 하락·최근 반등, 최근 63거래일.
- 하락 주: SOXX 주간(체결 시가→다음 체결 시가) 수익이 음수인 주의 평균.
- 이동 전방: 매달 첫 체결 주에 직전 4·13주(결정일 종가까지) 성적이 나은 탭을 그달 내내 쓴다.

실행(저장소 루트): py data/derived/analysis/tab_compare_20261208/code/compare.py [--refresh]
가격 캐시는 ../cache/(Git 제외), 결과는 ../results/.
desk/giant.py는 이 결과로 2026-12-08에 지웠다. 다시 돌리려면 `git show 612d9a0d:desk/giant.py > desk/giant.py`로 잠시 되살린다.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT))
import ai_ath_gap  # noqa: E402
import watchlist  # noqa: E402
from desk import giant, trend  # noqa: E402
from gbrc.etf.market import company_key, is_cash_holding, listing_market, yahoo_ticker  # noqa: E402
from gbrc.etf.storage import NORMALIZED_HOLDINGS_DIR, load_normalized_snapshot  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CACHE = BASE / "cache" / "bars"
OUT = BASE / "results"
FIRST_DAY = pd.Timestamp("2026-01-02")
NY = ZoneInfo("America/New_York")
CAL_SYMBOL = trend.BENCH          # QQQ: 데스크 추세 탭의 기준 달력
BENCHES = ["QQQ", "SOXX"]
COST = 0.001                      # 보조: 편도 10bp
ROLL_WEEKS = (4, 13)
RECENT_SESSIONS = 63
US = "미국"

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)


# ----------------------------------------------------------------------------- prices
def _cache_path(sym: str) -> Path:
    return CACHE / f"{sym.replace('/', '_').replace('^', '_')}.parquet"


def fetch_all(symbols: list[str], refresh: bool) -> dict[str, pd.DataFrame]:
    """전체 일봉(분할 반영·배당 미반영 종가, ai_ath_gap.fetch = 거인 탭과 같은 받기). 캐시를 다시 쓴다."""
    CACHE.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for s in sorted(set(symbols)):
        p = _cache_path(s)
        if p.exists() and not refresh:
            out[s] = pd.read_parquet(p)
        else:
            todo.append(s)
    if todo:
        print(f"가격 받기 {len(todo)}종목 ...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for s, b in pool.map(lambda s: ai_ath_gap.fetch(s, None), todo):
                if b is None:
                    continue
                b = b[["Open", "High", "Low", "Close", "Volume"]].astype(float)
                b.to_parquet(_cache_path(s))
                out[s] = b
    return out


def last_settled_day(cal_bars: pd.DataFrame) -> pd.Timestamp:
    """뉴욕 16:15 전이면 오늘 봉은 아직 움직이는 중이다(데스크 settled와 같은 기준)."""
    ny = datetime.now(NY)
    today = pd.Timestamp(ny.date())
    limit = today if ny.strftime("%H:%M") >= "16:15" else today - pd.Timedelta(days=1)
    return cal_bars.index[cal_bars.index <= limit][-1]


# ----------------------------------------------------------------------------- rosters
def snapshot_paths() -> dict[str, list[Path]]:
    return {fid: sorted(NORMALIZED_HOLDINGS_DIR.glob(f"*_{fid}.json")) for fid, _ in trend.FUNDS}


def roster_at(day: str, paths: dict[str, list[Path]]) -> tuple[list[dict], dict]:
    """day까지 공개된 두 펀드 최신 PDF의 보유(desk/trend.py holdings와 같은 줄 규칙)."""
    rows: dict[str, dict] = {}
    used = {}
    for fid, label in trend.FUNDS:
        avail = [p for p in paths[fid] if p.name[:10] <= day]
        if not avail:
            continue
        path = avail[-1]
        as_of = path.name[:10]
        used[label] = as_of
        for h in load_normalized_snapshot(path)["holdings"]:
            code = h.get("code")
            market = listing_market(code)
            if is_cash_holding(h) or market not in trend.MARKETS:
                continue
            key = company_key(code)
            sym = yahoo_ticker(code, as_of)
            if not sym:
                continue
            rows.setdefault(key, {"key": key, "symbol": sym, "market": trend.MARKETS[market]})
    for row in rows.values():
        alias = watchlist.AI_UNIVERSE_ALIASES.get(row["symbol"])
        if alias and "." in alias:
            row["proxy"] = alias
    return list(rows.values()), used


# ----------------------------------------------------------------------------- tab replays
def trend_letters(day: pd.Timestamp, rows: list[dict], ind_all: dict, cal_all: pd.DatetimeIndex) -> pd.Series:
    """그 결정일 종가에 추세 탭이 보였을 일별 등급(= 다음 주 주간 등급). 미국 보유끼리 순위, 대체 이력은 견줌."""
    ind, ref = {}, set()
    for r in rows:
        if r["market"] != US:
            continue  # 미국 밖 종목은 미국 종목 순위를 바꾸지 않는다(rank_vs) — 사지 않으니 뺀다
        sym = r["symbol"]
        own = ind_all.get(sym)
        own = own.loc[:day] if own is not None else None
        use, proxy_used = own, False
        alt = ind_all.get(r.get("proxy") or "")
        if alt is not None:
            alt = alt.loc[:day]
            if (own is None or len(own) < trend.MIN_BARS) and len(alt) >= trend.MIN_BARS:
                use, proxy_used = alt, True
        if use is not None and len(use):
            ind[sym] = use
            if not proxy_used:
                ref.add(sym)
    cal = cal_all[cal_all <= day][-(trend.SMOOTH + 5):]
    pct, _, _ = trend.score_table(ind, cal, ref)
    return trend.grade_table(pct.iloc[-1:], ind, cal[-1:]).iloc[-1]


def giant_stars(day: pd.Timestamp, uni_rows: list, bars: dict) -> tuple[list[str], dict, int]:
    """그 결정일 종가에 거인 탭이 보였을 ◆(네 조건, 전 시장). 함수는 desk/giant.py 그대로."""
    anchor = giant.find_anchor(bars[giant.ANCHOR]["Close"].loc[:day])
    stocks = {}
    for group, sub, sym in uni_rows:
        b = bars.get(sym)
        if b is None:
            continue
        b = b.loc[:day]
        if len(b) < 2:
            continue
        m = giant.stock_metrics(b, anchor)
        m.update(symbol=sym, group=group, sub=sub)
        stocks[sym] = m
    uni = {k: giant._median(m.get(k) for m in stocks.values())
           for k in ("since_low", "crash", "cycle", "r1m", "r3m", "rev_growth")}
    giant.rank_and_check(stocks, uni)
    return sorted(s for s, m in stocks.items() if m["star"]), anchor, len(stocks)


# ----------------------------------------------------------------------------- engine
def run_basket(weeks: list[dict], members_by_week: list[list[str]], O: pd.DataFrame, C: pd.DataFrame,
               cal: pd.DatetimeIndex, cost: float = 0.0) -> dict:
    """주간 교체 같은 금액 바구니. 체결 시가에 사서 다음 체결 시가에 판다. 일별 종가 평가 자산과 주간 수익."""
    pos = {d: i for i, d in enumerate(cal)}
    eq_close = pd.Series(np.nan, index=cal)
    weekly, held = [], []
    value = 1.0
    prev_w = None  # 직전 주 끝의 비중(가격 변화로 흐른 비중)
    for wk, members in zip(weeks, members_by_week):
        i0 = pos[wk["entry"]]
        i1 = pos[wk["exit"]] if wk["exit"] is not None else None
        stop = (i1 - 1) if i1 is not None else len(cal) - 1
        p0 = O.iloc[i0].reindex(members)
        ok = [s for s in members if np.isfinite(p0.get(s, np.nan)) and p0[s] > 0]
        held.append(ok)
        new_w = pd.Series(1.0 / len(ok), index=ok) if ok else pd.Series(dtype=float)
        if cost:
            old = prev_w if prev_w is not None else pd.Series(dtype=float)
            idx = old.index.union(new_w.index)
            turn = float((new_w.reindex(idx, fill_value=0.0) - old.reindex(idx, fill_value=0.0)).abs().sum())
            value *= 1.0 - cost * turn
        if not ok:
            eq_close.iloc[i0:stop + 1] = value
            weekly.append(0.0)
            prev_w = None
            continue
        closes = C.iloc[i0:stop + 1][ok].ffill()
        rel = closes.div(p0[ok], axis=1)
        eq_close.iloc[i0:stop + 1] = value * rel.mean(axis=1).to_numpy()
        if i1 is not None:
            px = O.iloc[i1][ok]
            px = px.where(np.isfinite(px) & (px > 0), closes.iloc[-1])
        else:
            px = closes.iloc[-1]
        exit_rel = px / p0[ok]
        r = float(exit_rel.mean()) - 1.0
        weekly.append(r)
        prev_w = exit_rel / exit_rel.sum()
        value *= 1.0 + r
    return {"eq": eq_close, "weekly": np.array(weekly), "held": held}


def max_dd(path: pd.Series) -> float:
    path = path.dropna()
    return float((path / path.cummax() - 1.0).min()) if len(path) else float("nan")


def period_stats(eq: pd.Series, start, end, start_value: float | None = None) -> tuple[float, float]:
    """start 종가(또는 start_value)→end 종가 수익과 그 사이 종가 최대 낙폭."""
    seg = eq.loc[start:end]
    if start_value is not None:
        seg = pd.concat([pd.Series([start_value], index=[start - pd.Timedelta(hours=12)]), seg])
    return float(seg.iloc[-1] / seg.iloc[0] - 1.0), max_dd(seg)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="가격 캐시를 다시 받는다")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    uni_rows = ai_ath_gap.universe_rows()
    paths = snapshot_paths()

    # 1) 결정일 달력: 기준 달력을 먼저 받는다
    base = fetch_all([CAL_SYMBOL, *BENCHES, giant.ANCHOR], args.refresh)
    end = last_settled_day(base[CAL_SYMBOL])
    cal_all = base[CAL_SYMBOL].index[base[CAL_SYMBOL].index <= end]
    cal26 = cal_all[cal_all >= FIRST_DAY]
    week_last = pd.Series(cal26, index=cal26).groupby(cal26.to_period("W-SUN")).max()
    complete = [d for d in week_last if d < week_last.iloc[-1] or d.weekday() == 4]
    decisions = [d for d in complete if d < end]  # 체결일(다음 거래일)이 있어야 한다
    weeks = []
    for i, d in enumerate(decisions):
        entry = cal_all[cal_all > d][0]
        nxt = decisions[i + 1] if i + 1 < len(decisions) else None
        exit_ = cal_all[cal_all > nxt][0] if nxt is not None else None
        weeks.append({"decision": d, "entry": entry, "exit": exit_})
    print(f"자료 끝 {end.date()}, 결정 {len(weeks)}주 ({weeks[0]['decision'].date()} ~ {weeks[-1]['decision'].date()})")

    # 2) 결정일별 펀드 보유(시점 그대로)와 필요한 종목
    rosters = {}
    for wk in weeks:
        rows, used = roster_at(wk["decision"].date().isoformat(), paths)
        rosters[wk["decision"]] = (rows, used)
    need = {s for _, _, s in uni_rows}
    for rows, _ in rosters.values():
        for r in rows:
            if r["market"] == US:
                need.add(r["symbol"])
                if r.get("proxy"):
                    need.add(r["proxy"])
    bars = {**base, **fetch_all(sorted(need), args.refresh)}
    bars = {s: b[b.index <= end] for s, b in bars.items() if len(b)}
    print(f"가격 {len(bars)}종목")

    # 3) 탭 재현
    ind_all = {s: trend.indicators(b) for s, b in bars.items()}
    is_us = lambda s: ai_ath_gap.market_of(s) == US  # noqa: E731
    uni_us = sorted(s for _, _, s in uni_rows if is_us(s) and s in bars)
    picks = {k: [] for k in ("T_S", "T_SA", "T_ALL", "G_STAR", "G_STAR_CASH", "G_STAR_ALLMKT", "G_ALL")}
    meta = []
    for wk in weeks:
        d = wk["decision"]
        rows, used = rosters[d]
        letters = trend_letters(d, rows, ind_all, cal_all)
        us_rows = [r["symbol"] for r in rows if r["market"] == US]
        t_s = sorted(s for s in us_rows if letters.get(s) == "S")
        t_sa = sorted(s for s in us_rows if letters.get(s) in ("S", "A"))
        stars, anchor, n_uni = giant_stars(d, uni_rows, bars)
        stars_us = [s for s in stars if is_us(s)]
        picks["T_S"].append(t_s)
        picks["T_SA"].append(t_sa)
        picks["T_ALL"].append(sorted(us_rows))
        picks["G_STAR"].append(stars_us if stars_us else uni_us)
        picks["G_STAR_CASH"].append(stars_us)
        picks["G_STAR_ALLMKT"].append(stars)
        picks["G_ALL"].append(uni_us)
        graded = letters.dropna()
        meta.append({"decision": d.date().isoformat(), "entry": wk["entry"].date().isoformat(),
                     "funds": used, "us_roster": len(us_rows), "graded": int(len(graded)),
                     "n_S": len(t_s), "n_SA": len(t_sa), "n_D": int((graded == "D").sum()),
                     "stars_all": len(stars), "stars_us": len(stars_us), "anchor_peak": anchor["peak_date"],
                     "anchor_low": anchor["low_date"], "anchor_age": anchor["age"], "uni_priced": n_uni,
                     "T_S": t_s, "G_STAR_US": stars_us, "G_STAR_ALL": stars})
        print(f"{d.date()} S {len(t_s):2d} S+A {len(t_sa):2d} | ◆ 전체 {len(stars):2d} 미국 {len(stars_us):2d} "
              f"(기준 {anchor['peak_date']}→{anchor['low_date']}, 저점 뒤 {anchor['age']}일)", flush=True)

    # 4) 수익
    syms = sorted({s for k in picks for wk in picks[k] for s in wk} | set(BENCHES))
    cal_run = cal_all[cal_all >= weeks[0]["entry"]]
    O = pd.DataFrame({s: bars[s]["Open"] for s in syms if s in bars}).reindex(cal_run)
    C = pd.DataFrame({s: bars[s]["Close"] for s in syms if s in bars}).reindex(cal_run)
    names = {"T_S": "추세 S", "T_SA": "추세 S+A", "T_ALL": "두 펀드 미국 보유 전체",
             "G_STAR": "거인 ◆(비면 AI 전체)", "G_STAR_CASH": "거인 ◆(비면 현금)", "G_ALL": "AI 유니버스 미국 전체",
             "QQQ": "QQQ", "SOXX": "SOXX"}
    runs, runs_cost = {}, {}
    for k in names:
        mem = picks[k] if k in picks else [[k]] * len(weeks)
        runs[k] = run_basket(weeks, mem, O, C, cal_run)
        runs_cost[k] = run_basket(weeks, mem, O, C, cal_run, COST)

    # 5) 구간: SOXX 종가의 고점·저점(설명용 구분)
    sx = C["SOXX"]
    peak1 = sx.loc[:"2026-07-15"].idxmax()
    low1 = sx.loc[peak1:"2026-08-31"].idxmin()
    peak2 = sx.loc[low1:].idxmax()
    low2 = sx.loc[peak2:].idxmin()
    recent0 = cal_run[-RECENT_SESSIONS - 1]
    first = cal_run[0]
    periods = [("2026 전체", first, end, True), ("상승기", first, peak1, True), ("7월 급락", peak1, low1, False),
               ("반등", low1, peak2, False), ("최근 하락", peak2, low2, False)]
    if low2 < end:
        periods.append(("최근 반등", low2, end, False))
    periods.append((f"최근 {RECENT_SESSIONS}거래일", recent0, end, False))
    table = []
    for k, nm in names.items():
        row = {"key": k, "name": nm}
        for label, a, b, from_open in periods:
            r, dd = period_stats(runs[k]["eq"], a, b, 1.0 if from_open else None)
            row[label] = round(r * 100, 1)
            row[label + " 낙폭"] = round(dd * 100, 1)
        rc, _ = period_stats(runs_cost[k]["eq"], first, end, 1.0)
        row["2026 전체(편도 10bp)"] = round(rc * 100, 1)
        table.append(row)
    tab = pd.DataFrame(table).set_index("name")

    # 6) 하락 주·상승 주
    wsoxx = runs["SOXX"]["weekly"]
    down, up = wsoxx < 0, wsoxx >= 0
    big = wsoxx <= -0.05
    wk_rows = []
    for k, nm in names.items():
        w = runs[k]["weekly"]
        wk_rows.append({"name": nm, "하락 주 평균": round(w[down].mean() * 100, 2),
                        "하락 주 누적": round((np.prod(1 + w[down]) - 1) * 100, 1),
                        "SOXX −5% 이하 주 평균": round(w[big].mean() * 100, 2),
                        "상승 주 평균": round(w[up].mean() * 100, 2),
                        "상승 주 누적": round((np.prod(1 + w[up]) - 1) * 100, 1)})
    wk_tab = pd.DataFrame(wk_rows).set_index("name")

    # 맞대결: 주마다 추세 S − 거인 ◆
    diff = runs["T_S"]["weekly"] - runs["G_STAR"]["weekly"]
    h2h = {"weeks": int(len(diff)), "T_S_wins": int((diff > 0).sum()),
           "mean_diff_pp": round(float(diff.mean() * 100), 2),
           "t": round(float(diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))), 2),
           "down_weeks": int(down.sum()), "T_S_wins_down": int((diff[down] > 0).sum()),
           "mean_diff_down_pp": round(float(diff[down].mean() * 100), 2),
           "up_weeks": int(up.sum()), "mean_diff_up_pp": round(float(diff[up].mean() * 100), 2)}

    # 7) 이동 전방: 매달 첫 체결 주에 직전 N주 성적(결정일 종가까지)이 나은 탭을 그달 내내
    eqT, eqG = runs["T_S"]["eq"], runs["G_STAR"]["eq"]

    def trailing(eq, i, n):
        a, b = weeks[i - n]["decision"], weeks[i]["decision"]
        va = 1.0 if a < cal_run[0] else eq.asof(a)
        return eq.asof(b) / va - 1.0

    roll = {}
    for n in ROLL_WEEKS:
        choice, rets, cur = [], [], None
        for i, wk in enumerate(weeks):
            first_of_month = i == 0 or wk["entry"].month != weeks[i - 1]["entry"].month
            if i >= n and (first_of_month or cur is None):
                cur = "T_S" if trailing(eqT, i, n) >= trailing(eqG, i, n) else "G_STAR"
            choice.append(cur)
            rets.append(runs[cur]["weekly"][i] if cur else np.nan)
        rets = np.array(rets, dtype=float)
        live = ~np.isnan(rets)
        start_i = int(np.argmax(live))
        recent_i = next(i for i, wk in enumerate(weeks) if wk["entry"] >= recent0)
        res = {"start_entry": weeks[start_i]["entry"].date().isoformat(),
               "switches": int(sum(1 for a, b in zip(choice[start_i:], choice[start_i + 1:]) if a != b)),
               "months_T_S": 0, "months_G": 0}
        for label, s_i in (("from_start", start_i), ("recent", recent_i)):
            res[label] = {
                "roll": round((np.prod(1 + rets[s_i:]) - 1) * 100, 1),
                "T_S": round((np.prod(1 + runs["T_S"]["weekly"][s_i:]) - 1) * 100, 1),
                "G_STAR": round((np.prod(1 + runs["G_STAR"]["weekly"][s_i:]) - 1) * 100, 1)}
        months = {}
        for i in range(start_i, len(weeks)):
            months[weeks[i]["entry"].strftime("%Y-%m")] = choice[i]
        res["months_T_S"] = sum(v == "T_S" for v in months.values())
        res["months_G"] = sum(v == "G_STAR" for v in months.values())
        res["by_month"] = months
        roll[f"{n}w"] = res

    # 8) 겹침·빈 주
    jac, both = [], []
    for a, b in zip(picks["T_S"], picks["G_STAR_CASH"]):
        u = set(a) | set(b)
        jac.append(len(set(a) & set(b)) / len(u) if u else np.nan)
        both.append(len(set(a) & set(b)))
    overlap = {"mean_jaccard": round(float(np.nanmean(jac)), 3), "mean_common": round(float(np.mean(both)), 2),
               "weeks_star_us_empty": int(sum(1 for m in picks["G_STAR_CASH"] if not m)),
               "weeks_T_S_empty": int(sum(1 for m in picks["T_S"] if not m)),
               "mean_n_T_S": round(float(np.mean([len(m) for m in picks["T_S"]])), 1),
               "mean_n_star_us_nonempty": round(float(np.mean([len(m) for m in picks["G_STAR_CASH"] if m] or [0])), 1)}

    # 9) 데스크 대조: 최신 PDF 보유가 desk/trend.py holdings와 같은가
    desk_rows, desk_dates = trend.holdings()
    mine_rows, mine_dates = roster_at(end.date().isoformat(), paths)
    parity = {"desk_funds": desk_dates, "mine_funds": mine_dates,
              "same_symbols": sorted(r["symbol"] for r in desk_rows) == sorted(r["symbol"] for r in mine_rows),
              "n": len(desk_rows)}

    # 저장·출력
    seg = {"peak1": peak1.date().isoformat(), "low1": low1.date().isoformat(), "peak2": peak2.date().isoformat(),
           "low2": low2.date().isoformat(), "recent_from": recent0.date().isoformat(), "end": end.date().isoformat(),
           "first_entry": first.date().isoformat()}
    weekly_df = pd.DataFrame({"decision": [w["decision"].date() for w in weeks],
                              "entry": [w["entry"].date() for w in weeks],
                              **{k: np.round(runs[k]["weekly"] * 100, 3) for k in names}})
    weekly_df.to_csv(OUT / "weekly.csv", index=False, encoding="utf-8")
    pd.DataFrame({k: runs[k]["eq"] for k in names}).round(5).to_csv(OUT / "daily_equity.csv", encoding="utf-8")
    pd.DataFrame(meta).to_json(OUT / "picks.json", orient="records", force_ascii=False, indent=1)
    summary = {"segments": seg, "periods": tab.reset_index().to_dict("records"),
               "weeks_table": wk_tab.reset_index().to_dict("records"), "head_to_head": h2h,
               "rolling": roll, "overlap": overlap, "parity": parity,
               "latest": meta[-1], "n_weeks": len(weeks)}
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    print("\n구간:", seg)
    print(tab.to_string())
    print("\n하락 주·상승 주 (SOXX 하락 주", int(down.sum()), "/", len(wsoxx), ", −5% 이하", int(big.sum()), ")")
    print(wk_tab.to_string())
    print("\n맞대결(추세 S − 거인 ◆):", h2h)
    print("이동 전방:", json.dumps(roll, ensure_ascii=False, default=str))
    print("겹침:", overlap)
    print("대조:", parity)


if __name__ == "__main__":
    main()
