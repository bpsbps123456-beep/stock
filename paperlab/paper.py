"""종이 기록. WORKS 판정을 받은 전략을 등록일과 코드 해시로 잠그고, 등록 뒤 성적만 따로 잰다.

등록 뒤에 전략 코드가 바뀌면 해시가 달라져 '코드 바뀜'으로 표시하고 성적을 이어 붙이지 않는다.
실제 주문은 내지 않는다(docs/desk_system.md §1).
"""

from __future__ import annotations

import json
from datetime import date

from . import config, data, engine, evaluate, spec, store


def load() -> dict:
    if config.LEDGER.exists():
        return json.loads(config.LEDGER.read_text(encoding="utf-8"))
    return {"entries": {}}


def update(today: date | None = None) -> dict:
    today = today or date.today()
    ledger = load()
    results = {r["slug"]: r for r in evaluate.load_results()}
    specs = {s["slug"]: s for s in spec.load_all()}
    for slug, result in results.items():
        if result["verdict"] == "WORKS" and slug not in ledger["entries"]:
            ledger["entries"][slug] = {"registered": today.isoformat(), "code_sha256": result["code_sha256"],
                                       "params": result["params"], "status": "진행"}
    for slug, entry in ledger["entries"].items():
        item = specs.get(slug)
        if item is None:
            entry["status"] = "설계도 없음"
            continue
        module = spec.load_module(item)
        if evaluate._file_hash(module) != entry["code_sha256"]:
            entry["status"] = "코드 바뀜(성적 중단)"
            continue
        impl = item["implementation"]
        tickers = spec.tickers_of(impl["universe"])
        extra = list(impl.get("extra_data", []))
        if str(impl["benchmark"]).startswith("ticker:"):
            extra.append(impl["benchmark"].split(":", 1)[1])
        panel = data.panel(tickers, extra)
        sim = engine.simulate(panel, module.signal(panel, entry["params"]),
                              long_only=impl.get("long_only", True), max_gross=float(impl.get("max_gross", 1.0)))
        bench = engine.benchmark(panel, impl["benchmark"])
        days = sim.index[sim.index > entry["registered"]]
        entry.update(
            status="진행", days=int(len(days)), through=str(sim.index[-1].date()),
            strategy=engine.total(sim["net"].reindex(days)), benchmark=engine.total(bench.reindex(days)),
            current_verdict=results.get(slug, {}).get("verdict"),
        )
        entry["excess"] = entry["strategy"] - entry["benchmark"]
    store._write_json(config.LEDGER, ledger)
    return ledger
