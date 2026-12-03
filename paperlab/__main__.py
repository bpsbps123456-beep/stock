"""py -m paperlab <fetch|queue|decide|spec-check|verify|backtest|report|paper|daily|status>"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from . import config, store


def cmd_fetch(args) -> int:
    from . import sources

    state = store.load_state()
    today = date.today()
    since = date.fromisoformat(args.since) if args.since else store.since_date(state, today)
    names = args.source or list(sources.FETCHERS)
    summary = {}
    for name in names:
        try:
            records = sources.FETCHERS[name](since)
        except Exception as exc:  # 한 곳이 막혀도 나머지는 받는다. 실패는 숨기지 않고 적는다.
            summary[name] = {"error": f"{type(exc).__name__}: {exc}"}
            continue
        fresh = store.add_records(state, records, today)
        passed = sum(state["papers"][r["id"]]["stage"] == "candidate" for r in fresh)
        summary[name] = {"받음": len(records), "새 논문": len(fresh), "단어 선별 통과": passed}
    if not any("error" in v for v in summary.values()):
        state["last_fetch"] = today.isoformat()
    store.save_state(state)
    print(json.dumps({"since": since.isoformat(), **summary}, ensure_ascii=False, indent=1))
    return 0


def cmd_queue(args) -> int:
    """초록 판정을 기다리는 논문을 한 줄씩 낸다(에이전트가 읽고 판정 파일을 쓴다)."""
    state = store.load_state()
    inbox = store.load_inbox()
    rows = [(pid, e) for pid, e in state["papers"].items() if e["stage"] == args.stage]
    rows.sort(key=lambda kv: (-kv[1].get("score", 0), kv[0]))
    for pid, entry in rows[args.offset: args.offset + args.limit if args.limit else None]:
        rec = inbox.get(pid, {})
        out = {"id": pid, "score": entry.get("score"), "published": rec.get("published"),
               "title": rec.get("title"), "abstract": rec.get("abstract", "")[: args.chars]}
        if args.stage != "candidate":
            out.update(reason=entry.get("reason"), rule_hint=entry.get("rule_hint"),
                       url=rec.get("url"), pdf_url=rec.get("pdf_url"))
        print(json.dumps(out, ensure_ascii=False))
    print(f"# {args.stage}: {len(rows)}건", file=sys.stderr)
    return 0


def cmd_decide(args) -> int:
    state = store.load_state()
    changed = store.apply_decisions(state)
    store.save_state(state)
    print(f"판정 반영 {changed}건")
    return cmd_status(args)


def cmd_status(args) -> int:
    state = store.load_state()
    counts: dict[str, int] = {}
    for entry in state["papers"].values():
        counts[entry["stage"]] = counts.get(entry["stage"], 0) + 1
    print(json.dumps({"last_fetch": state.get("last_fetch"), "단계별": counts}, ensure_ascii=False, indent=1))
    return 0


def cmd_spec_check(args) -> int:
    from . import spec

    problems = spec.check_all(args.slug)
    for line in problems:
        print(line)
    print("설계도 검사 통과" if not problems else f"문제 {len(problems)}건")
    return 1 if problems else 0


def cmd_verify(args) -> int:
    from . import spec, verify

    failed = 0
    for item in spec.load_all(args.slug):
        if not item.get("testable"):
            continue
        result = verify.run(item, cases=args.cases)
        failed += not result["ok"]
        print(json.dumps({"slug": item["slug"], **result}, ensure_ascii=False))
    return 1 if failed else 0


def cmd_backtest(args) -> int:
    from . import evaluate, spec

    for item in spec.load_all(args.slug):
        result = evaluate.run(item, refresh=args.refresh)
        print(f"{item['slug']}: {result['verdict']} — {result['reason']}")
    store.save_state(evaluate.sync_state(store.load_state()))
    return 0


def cmd_report(args) -> int:
    from . import report

    path = report.write(date.fromisoformat(args.date) if args.date else date.today())
    print(path)
    return 0


def cmd_paper(args) -> int:
    from . import paper

    print(json.dumps(paper.update(), ensure_ascii=False, indent=1))
    return 0


def cmd_daily(args) -> int:
    """AI 없이 되는 부분을 한 번에: 수집 -> 판정 반영 -> 설계도 있는 전략 재검증 -> 종이 기록 -> 보고서."""
    args.since, args.source = None, None
    cmd_fetch(args)
    state = store.load_state()
    store.apply_decisions(state)
    store.save_state(state)
    args.slug, args.refresh, args.date = None, True, None
    cmd_backtest(args)
    cmd_paper(args)
    return cmd_report(args)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="paperlab", description="논문 전략 검증기")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="새 논문 수집 + 단어 선별")
    p.add_argument("--since")
    p.add_argument("--source", action="append", choices=["arxiv", "nber", "ssrn"])
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("queue", help="단계별 대기 목록 출력")
    p.add_argument("--stage", default="candidate")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--chars", type=int, default=1200)
    p.set_defaults(func=cmd_queue)

    sub.add_parser("decide", help="초록 판정 파일 반영").set_defaults(func=cmd_decide)
    sub.add_parser("status", help="단계별 건수").set_defaults(func=cmd_status)

    p = sub.add_parser("spec-check", help="설계도(YAML) 형식 검사")
    p.add_argument("slug", nargs="?")
    p.set_defaults(func=cmd_spec_check)

    p = sub.add_parser("verify", help="수식=코드 일치·미래 정보 검사")
    p.add_argument("slug", nargs="?")
    p.add_argument("--cases", type=int, default=200)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("backtest", help="2026 백테스트·스트레스·판정")
    p.add_argument("slug", nargs="?")
    p.add_argument("--refresh", action="store_true", help="가격을 새로 받는다")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("report", help="아침 보고서 작성")
    p.add_argument("--date")
    p.set_defaults(func=cmd_report)

    sub.add_parser("paper", help="WORKS 전략 종이 기록 갱신").set_defaults(func=cmd_paper)
    sub.add_parser("daily", help="수집부터 보고서까지(AI 단계 제외)").set_defaults(func=cmd_daily)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
