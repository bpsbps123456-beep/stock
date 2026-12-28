"""실험 1 보조 기록. 다음 거래일에만 전날 오후 흐름을 적용한다."""
import numpy as np
import pandas as pd

from . import config, experiments as X, ledger, soxs_rules as rules, soxs_tape
from .common import clean

START = "2026-12-29"


def prices(frame, day, through):
    opening = config.market_calendar().session_open(day).value
    ten = opening + 10 * rules.MIN
    if through < ten + rules.MIN:
        return None
    t = frame.t.to_numpy()
    lo, hi = t.searchsorted([rules.session_start(day), min(through, soxs_tape.day_end(day))])
    f = frame.iloc[lo:hi]
    f = f[f.ok.astype(bool) & rules._korea(f.t) & (f.t + rules.MIN <= through) & (f.o > 0)]
    pm = pd.Timestamp(day + " 17:00", tz=config.KST).value
    i = int(f.t.searchsorted(pm))
    if i == len(f):
        return None
    j, k = f.t.searchsorted([f.t.iloc[i] + rules.MIN, ten])
    if k == len(f) or j >= k or f.t.iloc[j] >= opening:
        return None
    a, b, c = (float(f.o.iloc[n]) for n in (0, j, k))
    return dict(first=a, pm=b, ten=c, times=[X._iso(f.t.iloc[n]) for n in (0, j, k)],
                tail=c / b - 1, full=c / a - 1)


def signal(rate):
    if rate["win"] is None or rate["avg"] is None:
        raise ValueError("SOXS판 완료 거래 10건 미만")
    return rate["win"] <= .5 and rate["avg"] <= 0


def decision(rate, prev, tail):
    on = signal(rate)
    bad = tail <= 1e-12
    consecutive = on and prev["on"]
    skip = consecutive and bad
    prior = prev.get("tail")
    trend = ("하락 전환" if prior is not None and prior > 1e-12 else "약세 지속" if prior is not None else "약세") if bad else (
        "반등" if prior is not None and prior <= 1e-12 else "상승 지속" if prior is not None else "상승")
    return dict(**rate, on=on, skip=skip, tail=tail, trend=trend,
                run=prev["run"] + 1 if consecutive else int(on),
                seen=skip or (consecutive and prev["seen"]),
                first=skip and not prev["seen"] and prev["run"] > 0)


def history(name):
    return {r["session"]: r for r in ledger.read(X.DAILY.parent / "trend" / name)}


def compute(trades, bars, through, use):
    old = history("plans.jsonl")
    plans, issues, daily = {}, [], []
    for d, v in sorted(use.items()):
        if d < START:
            continue
        before = v["asof"]
        px = prices(bars["SOXL"], before, through)
        prior = plans.get(before)
        if not px or (not prior and (before not in use or d != START)):
            issues.append(f"{d} 추세 판정 보류 · 전일 자료 누락")
            break
        cases = {}
        try:
            for c in X.CASES:
                if prior:
                    prev = prior["cases"][c]
                else:
                    # 등록 전에 시작된 구간은 첫 약세 표본에서 제외한다.
                    active = signal(use[before]["rates"][c]["S"]["10"])
                    prev = dict(on=active, seen=active, run=0)
                cases[c] = decision(v["rates"][c]["S"]["10"], prev, px["tail"])
        except ValueError as e:
            issues.append(f"{d} 추세 판정 보류 · {e}")
            break
        plan = dict(session=d, asof=before, previous=px, cases=cases)
        if d in old and any(old[d][k] != val for k, val in plan.items()):
            issues.append(f"{d} 추세 판정 재계산 차이 · 잠금 유지")
        plans[d] = old.get(d, plan)
    days = X._days(START, through) if plans else []
    ends = [soxs_tape.day_end(d) for d in days]
    for i, d in enumerate(days):
        if ends[i] > through or d not in plans:
            break
        px = prices(bars["SOXL"], d, through)
        if not px:
            issues.append(f"{d} 추세 채점 보류 · SOXL 가격 누락")
            continue
        daily.append(dict(session=d, prices=px, ret={}))
    if daily:
        for c in X.CASES:
            book = X.book_of(trades, c)
            parts = {id(q): X._slices(q, ends, bars["SOXS" if q["world"] == "S" else "SOXL"], through)
                     for q in book if q["entry"] >= rules.session_start(START)}
            w = {d: (float(not plans[d]["cases"][c]["on"]), 0.) for d in days if d in plans}
            if len(w) != len(days):
                return dict(plans=plans, daily=[], issues=issues)
            rest = X.run(book, parts, 0, days, w, None)[0]
            cap = X.run(book, parts, 0, days, w, None, np.ones(len(days)))[0] - rest
            positions = {d: i for i, d in enumerate(days)}
            for r in daily:
                i = positions[r["session"]]
                base = rest[i] + cap[i] * r["prices"]["full"]
                skip = plans[r["session"]]["cases"][c]["skip"]
                r["ret"][c] = X._round(dict(base=base, adjusted=rest[i] if skip else base, cap=cap[i]))
    return clean(dict(plans=plans, daily=daily, issues=issues))


def store(x, held, issues, now):
    issues.extend(x["issues"])
    at = X._now(now)
    root = X.DAILY.parent / "trend"
    plans = history("plans.jsonl")
    for d, p in x["plans"].items():
        if d in plans and plans[d]["cases"] != p["cases"]:
            raise X.ExperimentError("추세 판정이 동시에 변경되어 다시 계산해야 합니다")
    new = [dict(p, decided_at=at.tz_convert(config.KST).isoformat(timespec="seconds"),
                late=held[d]["late"] or at.value >= rules.session_start(d))
           for d, p in x["plans"].items() if d not in plans]
    if new:
        ledger.append(root / "plans.jsonl", new, "session")
        plans = history("plans.jsonl")
    old = history("daily.jsonl")
    rows = []
    for r in x["daily"]:
        d = r["session"]
        if d in old:
            if not X._same(old[d]["ret"], r["ret"]) or old[d]["prices"] != r["prices"]:
                issues.append(f"{d} 추세 수익 재계산 차이 · 원장 유지")
        else:
            rows.append(dict(r, late=plans[d]["late"]))
    if rows:
        ledger.append(root / "daily.jsonl", rows, "session")
        old = history("daily.jsonl")
    results = [dict(old[d], cases=plans[d]["cases"]) for d in sorted(old)]
    valid = [r for r in results if not r["late"]]
    scores = {}
    for c in X.CASES:
        skips = [r for r in valid if r["cases"][c]["skip"]]
        diff = [r["ret"][c]["adjusted"] - r["ret"][c]["base"] for r in skips]
        scores[c] = dict(skips=len(skips), avoided=sum(x > 0 for x in diff), missed=sum(x < 0 for x in diff),
                         first=sum(r["cases"][c]["first"] for r in valid))
        for key in ("base", "adjusted"):
            a = [r["ret"][c][key] for r in valid]
            scores[c][key] = dict(cum=X._cum(a), dd=X._drawdown(a))
    return dict(start=START, plan=plans[max(plans)] if plans else None, n=len(valid),
                late=len(results)-len(valid), score=scores, recent=results[-10:][::-1], issues=x["issues"])


def report(t):
    p = t["plan"]
    if not p:
        print(f"10건 추세 전환 · {t['start']}부터 잠금 대기")
        return
    a, s = p["cases"]["lag1"], t["score"]["lag1"]
    action = "쉬기" if a["skip"] else "SOXL" if a["on"] else "SOXS판"
    print(f"10건 추세 전환 {p['session']} {'지연' if p['late'] else '시작 전 잠금'} · {a['trend']} {a['tail']:+.2%} → {action}"
          f" · {t['n']}일 기본 {s['base']['cum']:+.2%} / 조정 {s['adjusted']['cum']:+.2%}")
