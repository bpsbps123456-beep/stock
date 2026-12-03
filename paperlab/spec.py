"""논문별 전략 설계도(YAML) 읽기와 형식 검사. 양식은 docs/paper_lab.md §3."""

from __future__ import annotations

import importlib

import yaml

from . import config

REQUIRED = ("id", "slug", "title", "source", "url", "published", "testable", "formulas", "variables",
            "entry", "exit", "timeframe", "data_required", "claim", "extracted_by")
IMPLEMENTATION = ("module", "universe", "alt_universe", "benchmark")


def load_all(slug: str | None = None) -> list[dict]:
    if not config.SPECS.exists():
        return []
    out = []
    for path in sorted(config.SPECS.glob("*.yaml")):
        item = yaml.safe_load(path.read_text(encoding="utf-8"))
        item["_path"] = str(path)
        if slug is None or item.get("slug") == slug:
            out.append(item)
    return out


def tickers_of(universe) -> list[str]:
    """유니버스 표기: 이름(us_ai 등) | 종목 목록 | {tickers: [...]}"""
    if isinstance(universe, str):
        return config.named_universe(universe)
    if isinstance(universe, dict):
        return list(universe["tickers"])
    return list(universe)


def load_module(item: dict):
    return importlib.import_module(item["implementation"]["module"])


def check(item: dict) -> list[str]:
    name = item.get("slug", item.get("_path", "?"))
    problems = [f"{name}: '{key}' 칸이 없다" for key in REQUIRED if key not in item]
    if problems:
        return problems
    if not str(item["published"])[:4].isdigit():
        problems.append(f"{name}: published는 YYYY-MM-DD")
    if not item["testable"]:
        if not item.get("not_testable_reason"):
            problems.append(f"{name}: testable=false면 not_testable_reason이 필요하다")
        return problems
    impl = item.get("implementation") or {}
    problems += [f"{name}: implementation.{key} 칸이 없다" for key in IMPLEMENTATION if key not in impl]
    if not item.get("adaptation"):
        problems.append(f"{name}: adaptation(논문과 다르게 한 점, 없으면 '없음')이 필요하다")
    if problems:
        return problems
    try:
        tickers_of(impl["universe"]), tickers_of(impl["alt_universe"])
    except (KeyError, TypeError) as exc:
        problems.append(f"{name}: 유니버스 표기 오류 {exc}")
    bench = impl["benchmark"]
    if bench not in ("cash", "equal_weight") and not str(bench).startswith("ticker:"):
        problems.append(f"{name}: benchmark는 cash | equal_weight | ticker:<심볼>")
    try:
        module = load_module(item)
    except Exception as exc:
        return problems + [f"{name}: 모듈을 못 불러온다 {type(exc).__name__}: {exc}"]
    for attr in ("signal", "reference_signal", "PARAMS", "NEIGHBORS"):
        if not hasattr(module, attr):
            problems.append(f"{name}: 모듈에 {attr}가 없다")
    if hasattr(module, "PARAMS") and hasattr(module, "NEIGHBORS"):
        if len(module.NEIGHBORS) < 4:
            problems.append(f"{name}: NEIGHBORS(설정값 이웃)는 4개 이상")
        for neighbor in module.NEIGHBORS:
            extra = set(neighbor) - set(module.PARAMS)
            if extra or neighbor == {} or all(module.PARAMS[k] == v for k, v in neighbor.items()):
                problems.append(f"{name}: NEIGHBORS 항목 {neighbor}가 PARAMS의 값을 바꾸지 않거나 모르는 키다")
    return problems


def check_all(slug: str | None = None) -> list[str]:
    items = load_all(slug)
    problems = [p for item in items for p in check(item)]
    slugs = [item.get("slug") for item in items]
    problems += [f"{s}: slug가 겹친다" for s in set(slugs) if slugs.count(s) > 1]
    return problems
