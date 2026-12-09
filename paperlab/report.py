"""아침 보고서. 어제까지 들어온 논문이 어디까지 갔고, 어떤 전략이 검증을 통과했는지 한 장으로 쓴다."""

from __future__ import annotations

from datetime import date

from . import config, evaluate, paper, store

ORDER = {"WORKS": 0, "DECAYED": 1, "FAILED": 2, "NOT TESTABLE": 3, "PENDING": 4}


def _pct(value, digits: int = 1) -> str:
    return "—" if value is None else f"{value * 100:+.{digits}f}%"


def _gate_line(result: dict) -> str:
    return " ".join(("○" if g["pass"] else "×") + g["key"] for g in result.get("gates", []))


def build(day: date) -> str:
    state = store.load_state()
    results = sorted(evaluate.load_results(), key=lambda r: (ORDER.get(r["verdict"], 9), r["slug"]))
    stages: dict[str, int] = {}
    new_today = 0
    for entry in state["papers"].values():
        stages[entry["stage"]] = stages.get(entry["stage"], 0) + 1
        new_today += entry.get("fetched") == day.isoformat()
    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

    lines = [f"# 논문 전략 검증 보고서 — {day.isoformat()}", ""]
    works = [r for r in results if r["verdict"] == "WORKS"]
    head = ("검증을 통과한 전략: " + ", ".join(r["slug"] for r in works)) if works else "검증을 통과한 전략(WORKS)은 없다."
    lines += [head, ""]
    near = sorted((r for r in results if r.get("gates") and r["verdict"] != "WORKS"),
                  key=lambda r: -sum(g["pass"] for g in r["gates"]))[:3]
    if near:
        lines += ["가장 가까웠던 전략(통과 관문 수): " + "; ".join(
            f"`{r['slug']}` {sum(g['pass'] for g in r['gates'])}/{len(r['gates'])}"
            f"(걸린 곳: {', '.join(g['key'] for g in r['gates'] if not g['pass'])})" for r in near), ""]
    lines += ["## 흐름", "", "| 단계 | 건수 |", "|---|---|",
              f"| 이번 수집에서 새로 들어온 논문 | {new_today} |",
              f"| 누적 수집 | {len(state['papers'])} |",
              f"| 단어 선별에서 버림 | {stages.get('prefilter_drop', 0)} |",
              f"| 초록 판정 대기 | {stages.get('candidate', 0)} |",
              f"| 초록 판정에서 버림 | {stages.get('triage_drop', 0)} |",
              f"| 초록 통과·전문 읽기 대기 | {stages.get('triage_keep', 0)} |",
              f"| 설계도 작성·판정 완료 | {stages.get('spec', 0) + stages.get('verdict', 0)} |", ""]
    lines += ["## 판정", "", "| 판정 | 전략 수 |", "|---|---|"]
    lines += [f"| {k} | {counts.get(k, 0)} |" for k in ORDER if counts.get(k)]
    lines += ["", f"평가 구간은 2026년뿐이다(지표 준비에만 {config.PRICE_START} 이후 자료 사용). "
              f"판정 비용은 {config.COST_PER_SIDE * 100:.0f}%(한쪽 {config.SENSITIVITY_COST * 100:.2f}%는 민감도 칸만), 체결은 신호 다음 날 시가. "
              "초과 수익은 전략 순수익 − 기준 수익이다.", ""]

    tested = [r for r in results if "base" in r]
    if tested:
        lines += ["## 전략별 성적 (초과 수익, 2026)", "",
                  "| 전략 | 판정 | 전체 | 상반기 | 하반기 | 최근 분기 | 한쪽 0.1%(민감도) | 이웃 통과 | 다른 종목 | 우연 확률 | 공개 후 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in tested:
            b = r["base"]
            share = sum(n["full_excess"] > 0 for n in r["neighbors"]) / max(len(r["neighbors"]), 1)
            post = r.get("post_publication")
            post_text = f"{_pct(post['excess'])}({post['days']}일)" if post else "기간 부족"
            lines.append(
                f"| {r['slug']} | {r['verdict']} | {_pct(b['full']['excess'])} | {_pct(b['h1']['excess'])} | "
                f"{_pct(b['h2']['excess'])} | {_pct(b['recent']['excess'])} | {_pct(r.get('cost_sens_full_excess', r.get('cost2_full_excess')))} | "
                f"{share * 100:.0f}% | {_pct(r['alt']['excess'])} | {b['bootstrap_p']:.2f} | {post_text} |")
        lines += ["", "## 급락 3건 (전략 / 기준, 하락 구간 → 저점 뒤 10거래일)", "",
                  "| 전략 | " + " | ".join(c["key"] for c in config.CRASHES) + " |",
                  "|---|" + "---|" * len(config.CRASHES)]
        for r in tested:
            cells = []
            for i in range(1, len(config.CRASHES) + 1):
                d, u = r["base"][f"crash{i}_decline"], r["base"][f"crash{i}_rebound"]
                cells.append(f"하락 {_pct(d['strategy'])} / {_pct(d['benchmark'])}, 반등 {_pct(u['strategy'])} / {_pct(u['benchmark'])}")
            lines.append(f"| {r['slug']} | " + " | ".join(cells) + " |")
        lines += ["", "급락 구간: " + "; ".join(f"{c['key']} {c['peak']}→{c['trough']}" for c in config.CRASHES)
                  + f". 반등은 저점 뒤 {config.REBOUND_DAYS}거래일(자료가 있는 만큼).", ""]

    lines += ["## 논문별 한 줄", ""]
    for r in results:
        lines.append(f"- **{r['verdict']}** `{r['slug']}` — {r['title']} ({r['id']}, 공개 {r['published']}): {r['reason']}")
        if r.get("gates"):
            lines.append(f"  - 관문: {_gate_line(r)}")
    if not results:
        lines.append("- 아직 판정한 전략이 없다.")

    ledger = paper.load()["entries"]
    lines += ["", "## 종이 기록", ""]
    if ledger:
        lines += ["| 전략 | 등록일 | 상태 | 거래일 | 전략 | 기준 | 초과 |", "|---|---|---|---|---|---|---|"]
        for slug, e in ledger.items():
            lines.append(f"| {slug} | {e['registered']} | {e['status']} | {e.get('days', 0)} | "
                         f"{_pct(e.get('strategy'))} | {_pct(e.get('benchmark'))} | {_pct(e.get('excess'))} |")
    else:
        lines.append("등록된 전략이 없다(WORKS 판정이 나오면 자동으로 등록된다).")
    total_configs = sum(r.get("tested_configs", 0) for r in tested)
    lines += ["", "## 시험 범위", "",
              f"- 판정한 전략 {len(results)}개, 그중 가격으로 돌린 전략 {len(tested)}개, 돌린 설정 합계 {total_configs}개"
              "(기본 1 + 비용 민감도 1 + 하루 지연 1 + 다른 종목 1 + 설정값 이웃).",
              "- 여러 전략을 한꺼번에 시험하므로 우연히 통과하는 전략이 섞일 수 있다. WORKS도 종이 기록으로 다시 확인한다.",
              "- 매수 추천이 아니다. 주문·비중 계산은 하지 않는다."]
    return "\n".join(lines) + "\n"


def write(day: date):
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS / f"{day.isoformat()}.md"
    path.write_text(build(day), encoding="utf-8")
    return path
