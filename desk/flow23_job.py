"""화면 없이 실험 5의 개장 23분 신호를 수신한다. 과거 시각 입력·재생은 허용하지 않는다."""
import json
import sys
import time
from datetime import timedelta

from . import accel_flow as flow, config, ops, semi_accel as sa


def collect() -> dict:
    at = sa._ts()
    session = sa.timing(at)
    warm, query, deadline = flow.live_window(session["entry_open"])
    # 두 계절의 시작 시각 중 실제 미국 거래일의 해당 구간에서만 대기한다.
    if not warm - 3 * flow.MIN <= at < deadline:
        return dict(status="outside", ok=True)

    result = dict(entry=session["entry"], status="waiting", attempts=0, received=[], ok=False)
    wake = warm
    while (now := sa._ts()) < deadline:
        if now < wake:
            time.sleep(min(15, (wake - now).total_seconds()))
            continue
        result["attempts"] += 1
        try:
            # now 인자 없이 호출해야 실제 수신 시각을 검사하고 첫 유효 신호를 저장한다.
            data = flow.payload()
        except Exception as exc:
            data = dict(status="error", issue=type(exc).__name__)
        status = data["status"]
        result["status"] = status
        if status == "expired":
            break
        if status == "live":
            result["received"] = [p["rank"] for p in data["picks"] if "early" in p]
            result["issues"] = [p["ticker"] + " " + p["issue"] for p in data["picks"] if "issue" in p]
            if result["received"] == [1, 2, 3]:
                break
        elif status == "ready":
            wake = query
            continue
        else:
            result["issues"] = [data.get("issue") or status]
        now = sa._ts()
        # 준비 실패가 있어도 첫 실시간 조회 시각을 건너뛰지 않는다.
        wake = min(now + timedelta(seconds=4), query if now < query else deadline)
    result["ok"] = 1 in result["received"]
    return result


def main(argv):
    if argv:
        return 2
    entry = dict(job="flow23", at=sa._kst(sa._ts()))
    try:
        entry.update(collect())
    except Exception as exc:
        entry.update(status="error", ok=False, issues=[type(exc).__name__])
    entry["ended"] = sa._kst(sa._ts())
    ops._log(entry, config.record_dir(ops.RUN_LOG))
    if sys.stdout is not None:  # 예약 작업의 pythonw에는 콘솔이 없다.
        print(json.dumps(entry, ensure_ascii=False))
    return 0 if entry["ok"] else 1
