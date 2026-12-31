"""예약 실행과 놓친 날 표시(2026-12-09 사용자 "1·2·3번 다 진행해요", 지난 S&P 500 프로젝트 교훈 2번).

왜: 월초 방어 바구니와 개장 전 관찰 기록은 데스크 서버가 켜져 있을 때만 잠겼다. 그래서 2026-12 바구니는 일주일 늦게
만들어졌다(12/8). `.codex/schedule`의 브리핑 예약은 7/31 등록 뒤 한 번도 돌지 않았다. 지난 프로젝트에서도 한 번의 짧은
재시도는 실패를 거의 살리지 못했고(10건 중 0건), 몇 시간 간격으로 여러 번 시도하는 것만 통했다.

- `py -m desk observe`: 월초 바구니 집계(없을 때만)와 다음 세션 개장 전 관찰 기록(없을 때만)을 한 번 한다. 이미 있으면
  아무것도 쓰지 않는다. 실패하면 종료 코드 1.
- `py -m desk scheduled`: observe 뒤 2일 가속 상위 3 잠금·채점(공식 나스닥 상위 100·비교 반도체 51, `desk/semi_accel.py`, 진입 시가 전 기록을 한 번만
  잠그고 청산이 지난 기록을 종이 원장에 덧붙인다), 실험 탭 기록(`desk/experiments.py`), 그다음 한국 거래일 21:30 이후이고 오늘 성공 브리핑이 없으면
  `py gbrc.py briefing`. 관찰·가속·실험 기록이 실패해도 브리핑은 시도하고, 종료 코드는 1.
  Windows 작업 스케줄러가 하루 여러 번(07:00·12:00·18:00·22:00·23:30 한국시간, 깨우기·놓치면 바로 실행) 부른다.
  등록은 `py -m desk schedule-install`. 실행마다 config.CACHE/run_log.jsonl에 한 줄을 덧붙인다.
- 놓친 날: 마지막 성공 브리핑 뒤 지나간 한국 거래일 수. 2일 이상이면 데스크 첫 화면 경고와 브리핑 머리에 띄운다.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

from . import config

BRIEFINGS = config.ROOT / "data" / "derived" / "briefings"
RUN_LOG = config.CACHE / "run_log.jsonl"
BRIEFING_AFTER = (21, 30)          # 한국시간: TIME PDF(21:45 전후)가 나올 무렵부터 시도
WARN_MISSED = 2
TASK_NAME = "GBRC desk scheduled"
TASK_TIMES = ("07:00", "12:00", "18:00", "22:00", "23:30")
FLOW_TASK = "GBRC desk flow23"
FLOW_TIMES = ("22:49", "22:52", "23:49", "23:52")  # 한국시간, 표준시·서머타임, 두 번째는 시작 누락 대비
_SUCCESS = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")


def krx_sessions(start: date, end: date) -> list[date]:
    import exchange_calendars
    from datetime import timedelta
    pad = timedelta(days=10)  # 같은 날·주말 하루만 물어도 달력 범위가 비지 않게
    cal = exchange_calendars.get_calendar("XKRX", start=(start - pad).isoformat(), end=(max(end, start) + pad).isoformat())
    return [d.date() for d in cal.sessions_in_range(start.isoformat(), end.isoformat())]


def last_briefing(folder: Path = BRIEFINGS) -> date | None:
    days = [date.fromisoformat(m.group(1)) for p in folder.glob("*.md") if (m := _SUCCESS.match(p.name))]
    return max(days, default=None)


def briefing_gap(today: date | None = None, folder: Path = BRIEFINGS) -> dict:
    """마지막 성공 브리핑과, 그 뒤 오늘 전까지 브리핑 없이 지나간 한국 거래일."""
    today = today or datetime.now(config.KST).date()
    last = last_briefing(folder)
    if last is None:
        return dict(last=None, missed=[])
    missed = [d for d in krx_sessions(last, today) if last < d < today]
    return dict(last=last.isoformat(), missed=[d.isoformat() for d in missed])


def gap_warning(today: date | None = None, folder: Path = BRIEFINGS) -> str | None:
    gap = briefing_gap(today, folder)
    if gap["last"] is None or len(gap["missed"]) < WARN_MISSED:
        return None
    return (f"브리핑이 {len(gap['missed'])}거래일 빠졌습니다(마지막 성공 {gap['last']}). "
            "예약 실행(py -m desk schedule-install)과 컴퓨터 전원을 확인하세요.")


def _log(entry: dict, path: Path = RUN_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def observe() -> tuple[bool, str | None]:
    from .state import Desk
    desk = Desk()
    desk.maintain_paper()  # 매일 방어 명단·정산과 기존 월초 관찰 기록
    issue = desk.daily_issue or desk.ledger_issue or desk.capture_issue
    return issue is None, issue


def briefing_due(now: datetime | None = None, folder: Path = BRIEFINGS) -> bool:
    now = (now or datetime.now(config.KST)).astimezone(config.KST)
    today = now.date()
    if (now.hour, now.minute) < BRIEFING_AFTER or not krx_sessions(today, today):
        return False
    return not (folder / f"{today.isoformat()}.md").exists()


def run_observe(argv: list[str]) -> int:
    ok, issue = observe()
    _log(dict(at=datetime.now(config.KST).isoformat(timespec="seconds"), job="observe", ok=ok, issue=issue))
    print("observe:", "ok" if ok else f"실패 — {issue}")
    return 0 if ok else 1


def run_scheduled(argv: list[str]) -> int:
    started = datetime.now(config.KST)
    entry = dict(at=started.isoformat(timespec="seconds"), job="scheduled")
    try:
        entry["observe_ok"], entry["observe_issue"] = observe()
    except Exception as exc:  # 관찰이 실패해도 브리핑은 시도한다
        entry["observe_ok"], entry["observe_issue"] = False, f"{type(exc).__name__}: {exc}"
    try:  # 가속 상위 3 개장 전 잠금·채점(나스닥 상위 100 공식·반도체 51 비교, 실패해도 브리핑은 시도한다)
        from . import semi_accel
        entry["semi_ok"], entry["semi_issue"] = semi_accel.scheduled()
    except Exception as exc:
        entry["semi_ok"], entry["semi_issue"] = False, f"{type(exc).__name__}: {exc}"
    try:  # 실험 탭 종이 기록(§20). 별도 프로세스라 죽어도 브리핑은 시도한다. 가속 원장을 쓰므로 가속 뒤에 둔다
        from . import experiments
        entry["exp_ok"], entry["exp_issue"] = experiments.spawn()
    except Exception as exc:
        entry["exp_ok"], entry["exp_issue"] = False, f"{type(exc).__name__}: {exc}"
    if briefing_due(started):
        proc = subprocess.run([sys.executable, str(config.ROOT / "gbrc.py"), "briefing"], cwd=config.ROOT,
                              capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
        entry["briefing_exit"] = proc.returncode
    else:
        entry["briefing_exit"] = None  # 시각 전·휴장일·오늘 이미 성공
    _log(entry)
    print(json.dumps(entry, ensure_ascii=False))
    return 0 if entry["observe_ok"] and entry["semi_ok"] and entry["exp_ok"] and entry["briefing_exit"] in (None, 0) else 1


def install_script(python: str = sys.executable, root: Path = config.ROOT, *, flow23=False) -> str:
    """작업 스케줄러 등록 PowerShell(깨우기·놓치면 바로 실행·배터리에서도 실행)."""
    name, command, times = TASK_NAME, "-m desk scheduled", TASK_TIMES
    repeat, limit = "-Daily", "-Hours 1"
    if flow23:
        name, command, times = FLOW_TASK, "-B -m desk flow23", FLOW_TIMES
        repeat, limit = "-Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday", "-Minutes 8"
        windowless = Path(python).with_name("pythonw.exe")
        if windowless.is_file():
            python = str(windowless)
    triggers = ", ".join(f"(New-ScheduledTaskTrigger {repeat} -At '{t}')" for t in times)
    python, folder = python.replace("'", "''"), str(root).replace("'", "''")
    return (
        "$ErrorActionPreference = 'Stop'; "
        f"$a = New-ScheduledTaskAction -Execute '{python}' -Argument '{command}' -WorkingDirectory '{folder}'; "
        f"$t = @({triggers}); "
        "$s = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries "
        f"-DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan {limit}) -MultipleInstances IgnoreNew; "
        f"Register-ScheduledTask -TaskName '{name}' -Action $a -Trigger $t -Settings $s -Force | Out-Null; "
        f"(Get-ScheduledTask -TaskName '{name}').Triggers.Count"
    )


def run_install(argv: list[str]) -> int:
    if argv and argv != ["--flow23-only"]:
        return 2
    script = install_script(flow23=True)
    if not argv:
        script = install_script() + "; " + script
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((proc.stdout + proc.stderr).strip())
    return proc.returncode
