"""설계도 하나를 끝까지 평가한다: 코드 검증 -> 2026 백테스트 -> 스트레스 -> 판정.

판정 기준은 config의 고정값과 docs/paper_lab.md §4다. 2026년만 평가한다.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

from . import config, data, engine, spec, store, verify

MIN_ACTIVE_DAYS = 20       # 2026년에 기준과 다르게 움직인 날이 이보다 적으면 표본 부족
MIN_TRADE_DAYS = 4         # 2026년에 매매한 날이 이보다 적으면 사건이 한두 번뿐이라 판정하지 않는다
MIN_POST_DAYS = 20         # 공개 후 거래일이 이보다 적으면 공개 후 성적을 판정에 쓰지 않는다
VERIFY_CASES = 200


def _backtest(panel, module, params, cost, impl, bench_kind=None, delay: int = 0) -> dict:
    weights = module.signal(panel, params)
    if delay:  # 같은 신호를 delay 세션 늦게 체결(엔진은 이미 다음 날 시가 체결이므로 delay=1이면 t+2 시가)
        weights = weights.shift(delay)
    sim = engine.simulate(panel, weights, cost_per_side=cost, long_only=impl.get("long_only", True),
                          max_gross=float(impl.get("max_gross", 1.0)))
    bench = engine.benchmark(panel, bench_kind or impl["benchmark"])
    summary = engine.summarize(sim, bench)
    full = engine.windows(sim.index)["full"]
    summary["bootstrap_p"] = engine.bootstrap_p((sim["net"] - bench).reindex(full))
    return {"summary": summary, "sim": sim, "bench": bench}


def judge(base: dict, cost2: dict, neighbors: list[float], alt: dict, delayed: dict | None = None,
          no_best: float | None = None) -> tuple[str, str, list[dict]]:
    """관문 통과 여부로 네 판정 중 하나를 고른다. (판정, 이유, 관문 목록)
    delayed(하루 늦은 체결 요약)와 no_best(최고 3주를 뺀 2026 초과)를 주면 관문 둘을 더한다(2026-12-09, run은 늘 준다)."""
    s = base["summary"] if "summary" in base else base
    c2 = cost2["summary"] if "summary" in cost2 else cost2
    a = alt["summary"] if "summary" in alt else alt
    if s["activity"]["days_differs"] < MIN_ACTIVE_DAYS:
        return ("NOT TESTABLE", f"2026년에 기준과 다르게 움직인 날이 {s['activity']['days_differs']}일뿐이라 판정할 표본이 없다"
                "(급락 3건에서도 기준과 사실상 같은 길)", [])
    if s["activity"].get("trade_days", MIN_TRADE_DAYS) < MIN_TRADE_DAYS:
        return ("NOT TESTABLE", f"2026년에 매매한 날이 {s['activity']['trade_days']}일뿐이라 판정할 표본이 없다"
                "(사건 한두 번의 결과는 우연과 구분할 수 없다)", [])
    crashes = [s[f"crash{i}_episode"]["excess"] for i in range(1, len(config.CRASHES) + 1)]
    share = sum(x > 0 for x in neighbors) / len(neighbors) if neighbors else 0.0
    gates = [
        {"key": "2026 전체", "pass": s["full"]["excess"] > 0, "value": s["full"]["excess"]},
        {"key": "상반기", "pass": s["h1"]["excess"] > 0, "value": s["h1"]["excess"]},
        {"key": "하반기", "pass": s["h2"]["excess"] > 0, "value": s["h2"]["excess"]},
        {"key": "최근 분기", "pass": s["recent"]["excess"] > 0, "value": s["recent"]["excess"]},
        {"key": "급락 3건", "pass": sum(x >= 0 for x in crashes) >= config.CRASH_PASS_MIN,
         "value": sum(x >= 0 for x in crashes)},
        {"key": "비용 2배", "pass": c2["full"]["excess"] > 0, "value": c2["full"]["excess"]},
        {"key": "설정값 이웃", "pass": share >= config.NEIGHBOR_PASS_SHARE, "value": share},
        {"key": "다른 종목", "pass": a["full"]["excess"] > 0, "value": a["full"]["excess"]},
        {"key": "우연 확률", "pass": s["bootstrap_p"] < config.BOOTSTRAP_P, "value": s["bootstrap_p"]},
    ]
    if delayed is not None:
        d = delayed["summary"] if "summary" in delayed else delayed
        gates.append({"key": "하루 지연", "pass": d["full"]["excess"] > 0, "value": d["full"]["excess"]})
    if no_best is not None:
        gates.append({"key": "최고 3주 빼기", "pass": no_best > 0, "value": no_best})
    failed = [g["key"] for g in gates if not g["pass"]]
    if not failed:
        return "WORKS", f"관문 {len(gates)}개 모두 통과", gates
    if s["h1"]["excess"] > 0 and c2["h1"]["excess"] > 0 and (s["recent"]["excess"] <= 0 or s["h2"]["excess"] <= 0):
        return "DECAYED", "상반기에는 비용 2배에도 기준을 이겼지만 최근 구간에서 밀림: " + ", ".join(failed), gates
    return "FAILED", "불통과: " + ", ".join(failed), gates


_RELATIVE_IMPORT = re.compile(r"^from \.(\w*) import ([\w, ]+)", re.MULTILINE)


def _code_files(path: Path, seen: set[Path]) -> set[Path]:
    """전략 파일과 그 파일이 같은 폴더에서 불러 쓰는 전략 파일들(공통 수식 모듈)을 모은다."""
    if path in seen or not path.exists():
        return seen
    seen.add(path)
    for module, names in _RELATIVE_IMPORT.findall(path.read_text(encoding="utf-8")):
        for name in ([module] if module else [n.strip() for n in names.split(",")]):
            _code_files(path.with_name(f"{name}.py"), seen)
    return seen


def _file_hash(module) -> str:
    """전략 코드 잠금용 해시: 전략 파일 + 불러 쓰는 공통 전략 모듈 + paperlab/tools.py."""
    files = _code_files(Path(module.__file__), set()) | {Path(__file__).with_name("tools.py")}
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.name.encode() + b"|" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def run(item: dict, refresh: bool = False) -> dict:
    out = {"slug": item["slug"], "id": item["id"], "title": item["title"], "published": str(item["published"]),
           "evaluated": date.today().isoformat(), "extracted_by": item.get("extracted_by")}
    if not item["testable"]:
        out.update(verdict="NOT TESTABLE", reason=item["not_testable_reason"])
        return _save(out)
    problems = spec.check(item)
    if problems:
        out.update(verdict="PENDING", reason="설계도 형식 문제: " + "; ".join(problems))
        return _save(out)
    module = spec.load_module(item)
    check = verify.run(item, cases=VERIFY_CASES)
    out["verify"] = check
    out["code_sha256"] = _file_hash(module)
    if not check["ok"]:
        out.update(verdict="PENDING", reason="코드 검증 실패(수식 불일치 또는 미래 정보): " + json.dumps(check, ensure_ascii=False))
        return _save(out)

    impl = item["implementation"]
    main_tickers, alt_tickers = spec.tickers_of(impl["universe"]), spec.tickers_of(impl["alt_universe"])
    alt_bench = impl.get("alt_benchmark", impl["benchmark"])
    extra = list(impl.get("extra_data", []))
    extra += [b.split(":", 1)[1] for b in (impl["benchmark"], alt_bench) if str(b).startswith("ticker:")]
    panel = data.panel(sorted(set(main_tickers) | set(alt_tickers)), extra, refresh=refresh)
    main, other = panel.with_tradable(main_tickers), panel.with_tradable(alt_tickers)
    missing = sorted(set(main_tickers) - set(main.tradable))
    params = dict(module.PARAMS)

    base = _backtest(main, module, params, config.COST_PER_SIDE, impl)
    cost2 = _backtest(main, module, params, config.COST_PER_SIDE * config.COST_STRESS_MULT, impl)
    alt = _backtest(other, module, {**params, **impl.get("alt_params", {})}, config.COST_PER_SIDE, impl, alt_bench)
    neighbor_rows = []
    for change in module.NEIGHBORS:
        result = _backtest(main, module, {**params, **change}, config.COST_PER_SIDE, impl)
        neighbor_rows.append({"change": change, "full_excess": result["summary"]["full"]["excess"],
                              "recent_excess": result["summary"]["recent"]["excess"]})
    delayed = _backtest(main, module, params, config.COST_PER_SIDE, impl, delay=1)
    no_best = engine.excess_without_best_weeks(base["sim"]["net"], base["bench"], config.BEST_WEEKS_DROPPED)
    verdict, reason, gates = judge(base, cost2, [n["full_excess"] for n in neighbor_rows], alt, delayed, no_best)

    post = None
    post_days = base["sim"].index[base["sim"].index >= str(item["published"])]
    if len(post_days) >= MIN_POST_DAYS:
        post = {"days": int(len(post_days)),
                "excess": engine.total(base["sim"]["net"].reindex(post_days)) - engine.total(base["bench"].reindex(post_days))}
    out.update(
        verdict=verdict, reason=reason, gates=gates, params=params, last_day=str(base["sim"].index[-1].date()),
        base=base["summary"], cost2_full_excess=cost2["summary"]["full"]["excess"],
        cost2_h1_excess=cost2["summary"]["h1"]["excess"], alt=alt["summary"]["full"],
        neighbors=neighbor_rows, post_publication=post, missing_tickers=missing,
        universe_size=len(main.tradable), alt_universe_size=len(other.tradable),
        delay1_full_excess=delayed["summary"]["full"]["excess"], best3_dropped_excess=no_best,
        tested_configs=3 + len(neighbor_rows) + 1,
    )
    return _save(out)


def _save(out: dict) -> dict:
    store._write_json(config.RESULTS / f"{out['slug']}.json", out)
    return out


def load_results() -> list[dict]:
    if not config.RESULTS.exists():
        return []
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(config.RESULTS.glob("*.json"))]


def sync_state(state: dict) -> dict:
    """설계도·판정이 생긴 논문의 단계를 state에 적는다."""
    verdicts = {r["slug"]: r["verdict"] for r in load_results()}
    for item in spec.load_all():   # 논문 하나에 설계도가 여럿일 수 있다
        entry = state["papers"].setdefault(item["id"], {"source": item["source"], "published": str(item["published"])})
        entry["stage"] = "spec"
        entry.setdefault("verdicts", {})[item["slug"]] = verdicts.get(item["slug"])
        for other in item.get("duplicates", []):   # 같은 논문의 중복 게재
            if other in state["papers"]:
                state["papers"][other].update(stage="duplicate", duplicate_of=item["id"])
    for entry in state["papers"].values():
        if entry.get("verdicts") and all(entry["verdicts"].values()):
            entry["stage"] = "verdict"
    return state
