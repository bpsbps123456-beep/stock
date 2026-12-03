"""results/*.json을 사람이 읽을 표로 찍는다(보고서 숫자 출처).

실행: py data/derived/analysis/move_odds_20261204/code/summary.py [창=240]
"""
import json
import sys
from pathlib import Path

TOP = Path(__file__).resolve().parent.parent
R = TOP / "results"
T = json.loads((R / "tables.json").read_text(encoding="utf-8"))
V = json.loads((R / "validation.json").read_text(encoding="utf-8"))
EV = json.loads((R / "events.json").read_text(encoding="utf-8"))
NU = json.loads((R / "null.json").read_text(encoding="utf-8"))
W = sys.argv[1] if len(sys.argv) > 1 else "240"
GRID = T["meta"]["grid"]
COLS = ("dn3_60", "up3_60", "dn5_240", "up5_240", "lower_240", "upfirst3_240", "neither3_240", "mae_240", "mfe_240")
pc = lambda x: float("nan") if x is None else x * 100

print("== 기준표 (분 가중, 다음 봉 시가 진입), 창", W, "· 칸: 날 수 / 분 수 / 지표 %")
for sym in ("SOXS", "SOXL"):
    for per in ("y2026", "recent", "h1", "h2", "y2025"):
        tw = T["tables"][sym][per][W]
        print(f"\n  {sym} {per} {T['meta']['symbols'][sym]['periods'][per]} · 날 {tw['n_days_total']}")
        print("    칸        날     분 " + " ".join(f"{c[:9]:>9}" for c in COLS))
        rows = [("평소", tw["base"])] + [(f"{'≤-' if s == 'dn' else '≥+'}{g}%", c)
                                          for s in ("dn", "up") for g, c in zip(GRID, tw["cells"][s]) if g in (3, 5, 8, 10, 12, 14, 16, 20)]
        for lab, c in rows:
            if not c["n_days"]:
                continue
            print(f"    {lab:7s} {c['n_days']:4d} {c.get('n_rows', 0):6d} " + " ".join(f"{pc(c[k]):9.1f}" for k in COLS))

print("\n== 사건 단위(하루 첫 돌파, 다음 봉 시가 진입) 대 같은 ET 분 다른 날 — 사건 / 대조 / 차 [95% 구간] p")
for sym in ("SOXS", "SOXL"):
    for per, cells in EV[sym].items():
        for key, cell in cells.items():
            parts = []
            for m in ("upfirst3_240", "lower_240", "ret_240", "dn3_60", "up3_60"):
                x = cell[m]
                if x["event"] is None:
                    continue
                ci = x["ci95"]
                parts.append(f"{m[:8]} {pc(x['event']):5.1f}/{pc(x['control']):5.1f} "
                             f"[{pc(ci[0]):+.1f},{pc(ci[1]):+.1f}] p{x['p']:.2f}" if ci[0] is not None else f"{m[:8]} –")
            u = cell["upfirst3_240"]
            ss, ps = u.get("same_session", {}), u.get("prev_session", {})
            print(f"  {sym} {per:6s} {key:4s} n{cell['n_events']:3d} | " + " | ".join(parts)
                  + f" | 같은세션 {ss.get('n')}건 {pc(ss.get('event')):.1f}/{pc(ss.get('control')):.1f}"
                  + f" 전세션 {ps.get('n')}건 {pc(ps.get('event')):.1f}/{pc(ps.get('control')):.1f}")

print("\n== 무작위 걸음 대조(날마다 수익 복원 추출) 2026 창 240: 날 / +3%먼저 / 4h뒤낮음 / 1h −3% / 1h +3%")
for sym in ("SOXS", "SOXL"):
    for sd, cells in NU[sym].items():
        print(f"  {sym} {sd} " + "  ".join(f"{k} {v['n_days']}일 {pc(v['upfirst3_240']):.1f}/{pc(v['lower_240']):.1f}/"
                                          f"{pc(v['dn3_60']):.1f}/{pc(v['up3_60']):.1f}" for k, v in cells.items()))

print("\n== 검증 BSS (분 가중): 상반기 표 → 하반기 / 최근 3개월 전 표 → 최근 3개월, 창", W)
for sym in ("SOXS", "SOXL"):
    for name in ("split", "recent_quarter"):
        print(f"  {sym} {name}")
        for m, d in V[sym][name][W].items():
            fb = lambda x: "  –  " if x is None else f"{x:+.3f}"
            parts = []
            for key, lab in (("all", "전체"), ("tail", "꼬리"), ("tail_dn", "하락꼬리"), ("tail_up", "상승꼬리")):
                a = d.get(key)
                if a:
                    parts.append(f"{lab} {fb(a['bss'])} ({pc(a['obs']):4.1f}/{pc(a['pred']):4.1f}%,{a['n_days']}일)")
            print(f"    {m:13s} " + " | ".join(parts))

print("\n== 월별 이동 전방 BSS (창 240, 전체 / 꼬리)")
for sym in ("SOXS", "SOXL"):
    for mo, d in V[sym]["monthly"].items():
        for kind, dd in d.items():
            row = dd["240"]
            s = " ".join(f"{m[:8]}:{(row[m]['all'] if row[m]['all'] is not None else float('nan')):+.2f}/"
                         f"{(row[m]['tail']['bss'] if row[m]['tail']['bss'] is not None else float('nan')):+.2f}"
                         for m in row)
            print(f"  {sym} {mo} {kind:9s} {s}")
