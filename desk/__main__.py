"""py -m desk [serve|open|validate [--skip-774]|screen [--month YYYY-MM] [--dry-run]|digest|ant|erules|kospi-flow|semi-accel [--json] [--refresh] [--context]|exp [--json] [--refresh|--market]|flow23|observe|scheduled|schedule-install [--flow23-only]]   (open = 야간데스크.cmd: reuse or start, then show the page)"""

import sys


def main() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "serve"
    if command == "validate":
        from .validate import main as run
        return run(sys.argv[2:])
    if command == "screen":
        from .defensive_screener import main as run
        return run(sys.argv[2:])
    if command == "serve":
        from .server import main as run
        return run()
    if command == "open":
        from .server import launch as run
        return run()
    if command == "ant":
        from .ant import main as run
        return run(sys.argv[2:])
    if command == "kospi-flow":
        from .kospi_flow import main as run
        return run(sys.argv[2:])
    if command == "erules":
        from .erules import main as run
        return run(sys.argv[2:])
    if command == "semi-accel":
        from .semi_accel import main as run
        return run(sys.argv[2:])
    if command == "exp":
        from .experiments import main as run
        return run(sys.argv[2:])
    if command == "flow23":
        from .flow23_job import main as run
        return run(sys.argv[2:])
    if command in ("observe", "scheduled", "schedule-install"):
        from . import ops
        run = {"observe": ops.run_observe, "scheduled": ops.run_scheduled, "schedule-install": ops.run_install}[command]
        return run(sys.argv[2:])
    if command == "digest":
        from .digest import briefing_block
        print(chr(10).join(briefing_block()))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
