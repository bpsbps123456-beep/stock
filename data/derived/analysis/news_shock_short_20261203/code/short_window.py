"""Follow-up (user, 2026-12-03 after the verdict): "sell within 3-5 days, of course".

Every exit rule that closes the short inside 3-5 sessions, on the same frozen events and the same
entry rule as engine.py: plain holds (sell at the open of day 3/4/5), take-profit + stop-loss resting
orders with a day-3/4/5 time stop, and take-profit only (no stop). Post-hoc: 30 rules are compared, so
the best one is expected to look good by chance; the table reports all of them.
Run: py code/short_window.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import engine as E

NO_STOP = 10.0  # +1000% stop = no stop-loss
WINDOW = [3, 4, 5]
EXTRA = ([("hold", h) for h in WINDOW]
         + [("br", x, y, h) for x in (0.03, 0.05, 0.08) for y in (0.03, 0.05, NO_STOP) for h in WINDOW])


def label(r) -> str:
    if r[0] == "hold":
        return f"{r[1]}일째 시가 매도"
    stop = "손절 없음" if r[2] == NO_STOP else f"손절 {int(r[2]*100)}%"
    return f"익절 {int(r[1]*100)}% · {stop} · {r[3]}일째 정리"


def main() -> None:
    E.RULES = E.RULES + [r for r in EXTRA if r not in E.RULES]
    E.HOLDS = sorted(set(E.HOLDS) | set(WINDOW))
    events = json.loads((E.ROOT / "events_frozen.json").read_text(encoding="utf-8"))["events"]
    df = E.price_events(events)
    df["kept"] = E.decluster(df)
    df = E.add_excess(df, E.RULES)
    m = df[(df["direction"] == "negative") & df["kept"] & df["entry_session"].notna()]
    entry = pd.to_datetime(m["entry_session"])
    rows = []
    for r in EXTRA:
        n = E.rule_name(r)
        st = E.stats(m[f"fav_{n}"])
        rows.append({
            "rule": label(r), "n": st["n"], "mean_net": st["mean_net"], "median_net": st["median_net"], "win": st["win"],
            "excess": E.ex_stats(m[f"excess_{n}"])["mean_excess"],
            "excess_H1": E.ex_stats(m[entry < E.H2_START][f"excess_{n}"])["mean_excess"],
            "excess_H2": E.ex_stats(m[entry >= E.H2_START][f"excess_{n}"])["mean_excess"],
            "net_recent": E.stats(m[entry >= E.RECENT_START][f"fav_{n}"]).get("mean_net"),
            "perm_p": E.permutation_p(m, r),
        })
    out = pd.DataFrame(rows)
    # hindsight ceiling: the best of the day-3/4/5 opens, known only afterwards (not tradable)
    best = m[[f"fav_hold{h}" for h in WINDOW]].max(axis=1, skipna=False)
    ceiling = E.stats(best)
    inv = {}
    for th in ("SEMIS", "BROAD_MARKET", "CRYPTO"):
        g = m[m["theme"] == th]
        inv[th] = {h: E.stats(g[f"inv_hold{h}"]) for h in WINDOW if f"inv_hold{h}" in g}
    E.RES.mkdir(exist_ok=True)
    out.to_csv(E.RES / "window_3to5.csv", index=False, encoding="utf-8-sig")
    (E.RES / "window_3to5.json").write_text(json.dumps({"rules": rows, "hindsight_best_open_d3_5": ceiling, "inverse_long": inv,
                                                        "n_rules": len(EXTRA)}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 200)
    f = lambda v: f"{v*100:+.2f}%"
    show = out.copy()
    for c in ("mean_net", "median_net", "excess", "excess_H1", "excess_H2", "net_recent"):
        show[c] = show[c].map(f)
    show["win"] = (out["win"] * 100).round(0)
    print(show.to_string(index=False))
    print("hindsight ceiling", {k: (f(v) if "mean" in k or "median" in k else v) for k, v in ceiling.items()})
    for th, d in inv.items():
        print(th, {h: (s["n"], f(s["mean_net"])) for h, s in d.items() if s.get("n")})


if __name__ == "__main__":
    main()
