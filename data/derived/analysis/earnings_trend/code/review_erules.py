"""실적 뒤 흐름(데스크 §15) 실전 복기 — 규칙별 성적을 SPY 대비와 '같은 날 발표 동료' 대비로 함께 본다.

실행: py data/derived/analysis/earnings_trend/code/review_erules.py → results/erules_review_<최근 종가일>.csv
원장 data/derived/desk/erules.json을 다시 받지 않고 읽기만 한다(갱신은 py -m desk erules refresh).
동료 = 같은 반응일에 발표해 같은 결과 칸(같은 진입 시가·같은 끝 종가)에 든 모든 실적 사건, 동료 대비 = 내 값 − 동료 중앙.
동료 대비는 SPY 대비 쏠림(장세)을 덜어 낸 규칙의 고르는 힘이다. 새 문턱은 찾지 않는다.
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
from desk import erules  # noqa: E402

OUT_DIR = Path(__file__).resolve().parents[1] / "results"
MIN_PEERS = 5  # 같은 날 동료가 이보다 적으면 요인 분해에서 뺀다(규칙 행에는 동료 수를 함께 적는다)


def outcome(e: dict, key: str) -> dict:
    return (e.get("out") or {}).get(key) or {}


def peer_table(events: list[dict]) -> dict[tuple[str, str], list[float]]:
    peers: dict[tuple[str, str], list[float]] = defaultdict(list)
    for e in events:
        for key in erules.OUTCOMES:
            o = outcome(e, key)
            if o.get("entered") and o.get("x") is not None:
                peers[(key, e["reaction"])].append(o["x"])
    return peers


def rule_rows(events: list[dict], peers: dict, code: str) -> list[dict]:
    key = erules.RULES[code]["out"]
    rows = []
    for e in events:
        o = outcome(e, key)
        if code not in e.get("hits", []) or not o.get("entered") or o.get("x") is None:
            continue
        ps = peers[(key, e["reaction"])]
        pm = median(ps)
        f = e.get("features") or {}
        rows.append({"code": code, "ticker": e["ticker"], "sector": e.get("sector", ""), "ai": e.get("ai", ""),
                     "reaction": e["reaction"], "entry": (e.get("entry_dates") or {}).get(str(erules.OUTCOMES[key][0])),
                     "closed": int(bool(o.get("closed"))), "days": o.get("days"), "x_spy": o["x"],
                     "peer_median": round(pm, 3), "peer_n": len(ps), "x_peer": round(o["x"] - pm, 3),
                     "mcap_b": f.get("mcap_b"), "vol60": f.get("vol60")})
    return sorted(rows, key=lambda r: (r["reaction"], r["ticker"]))


def stat(rows: list[dict]) -> str:
    if not rows:
        return "0건"
    xs, rel = [r["x_spy"] for r in rows], [r["x_peer"] for r in rows]
    return (f"{len(rows)}건 SPY 이김 {sum(x > 0 for x in xs) / len(xs):.0%}(중앙 {median(xs):+.2f}) · "
            f"동료 이김 {sum(x > 0 for x in rel) / len(rel):.0%}(중앙 {median(rel):+.2f}·평균 {sum(rel) / len(rel):+.2f})")


def base(events: list[dict], key: str, closed: bool) -> str:
    xs = [outcome(e, key)["x"] for e in events if outcome(e, key).get("entered") and outcome(e, key).get("x") is not None
          and bool(outcome(e, key).get("closed")) == closed]
    return f"{len(xs)}건 SPY 이김 {sum(x > 0 for x in xs) / len(xs):.0%}(중앙 {median(xs):+.2f})" if xs else "0건"


def factor_split(events: list[dict], peers: dict, key: str) -> dict[str, list[float]]:
    """고변동(60거래일 표준편차 3.5% 이상)·기술 업종·AI 표시로 나눈 동료 대비 값."""
    groups: dict[str, list[float]] = defaultdict(list)
    for e in events:
        o = outcome(e, key)
        ps = peers[(key, e["reaction"])]
        if not o.get("entered") or o.get("x") is None or len(ps) < MIN_PEERS:
            continue
        rel = o["x"] - median(ps)
        hv = ((e.get("features") or {}).get("vol60") or 0) >= 3.5
        groups[("고변동" if hv else "보통변동") + "·" + ("기술" if e.get("sector") == "Technology" else "비기술")].append(rel)
        groups["AI 표시" if e.get("ai") else "AI 아님"].append(rel)
        groups["전체"].append(rel)
    return groups


def main() -> None:
    state = erules.read_state(erules.STATE)
    events = [e for e in state["events"].values() if e.get("status") == "ok"]
    peers = peer_table(events)
    print(f"원장 갱신 {state.get('updated_at')} · 최근 종가 {state.get('latest_close')} · 채점 {len(events)}건 · 경고 {len(state.get('warnings') or [])}건")
    all_rows = []
    for code, rule in erules.RULES.items():
        rows = rule_rows(events, peers, code)
        all_rows += rows
        live = erules.rule_stats(events, code)
        rs = rule["research"]
        print(f"\n{code} {rule['label']} ({'매수' if rule['side'] == 'buy' else '피함'}{'·핵심' if rule['core'] else ''}) "
              f"칸 {rule['out']} · 공식 상태 {live['state']} · 연구 승률 {rs['win']:.0%}(기준 {rs['base']:.0%})")
        print(f"  닫힘  {stat([r for r in rows if r['closed']])} | 같은 칸 전체 {base(events, rule['out'], True)}")
        print(f"  보유 중 {stat([r for r in rows if not r['closed']])} | 같은 칸 전체 {base(events, rule['out'], False)}")
    for key in ("o_h20", "o5_h20", "o_nx"):
        print(f"\n[{key}] 같은 날 동료 대비(%p, 동료 {MIN_PEERS}건 이상인 날)")
        for g, xs in sorted(factor_split(events, peers, key).items()):
            print(f"  {g:8s} {len(xs):5d}건 동료 이김 {sum(x > 0 for x in xs) / len(xs):4.0%} 중앙 {median(xs):+6.2f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"erules_review_{(state.get('latest_close') or 'na').replace('-', '')}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n종목별 {len(all_rows)}행 → {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
