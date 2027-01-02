"""사후 반론 점검. audit.md의 분리된 판정 시점, 기계적인 순위 유지, 비교군의 중복."""

import numpy as np
import pandas as pd

from data.derived.analysis.sector_etf_20261231.early_return import engine as e


def compare_windows(frame, px, op, cat):
    boards, indiv = e.study.boards(cat, px)
    valid = indiv[20].notna()
    windows = {
        "day1": (0, 1, px),
        "to_confirm": (0, 2, px),
        "rest4": (1, 5, px),
        "next5": (1, 6, px),
        "after5": (3, 8, px),
        "after_open": (3, 8, op),
        "late10": (6, 16, px),
        "late_open": (6, 16, op),
    }
    partials = {
        name: e.window(source, end - start).shift(-end).where(valid)
        for name, (start, end, source) in windows.items()
    }
    fixed = [e.window(px, n).where(valid) for n in [19, 18]]
    ix = px.index
    data = frame[frame["first"] | (frame.fast & frame.old)]
    wanted = """panel pool day id name base_id base_name rank rank5 r20past r5past project1 project2 project5
                 flat_confirm kept confirm end5 end11 end12 end20 res_fwd5 r5 base5 fixed5 fixed_base5 up5 future base10 spy10 med10 sustained
                 n_etf n_beta n_turn price_gap old_roll recent composition older5 res5 fast main participation
                 fade gave led20 back20""".split()
    rows = []
    for kind, board in boards.items():
        group = e.grouping(board, kind)
        fixed_r = [group(d) for d in fixed]
        table = {w: group(value) for w, value in partials.items()}
        central = {w: values.median(axis=1) for w, values in table.items()}
        for obs in data[data.panel == kind].itertuples(index=False):
            d, key, base = obs.day, obs.id, obs.base_id
            row = {k: getattr(obs, k) for k in wanted}
            row["sample"] = "first" if obs.first else "rebound"
            i = ix.get_loc(d)
            for j in (1, 2, 3, 6, 8, 16):
                row["end" + str(j)] = ix[i + j] if i + j < len(ix) else ""
            if obs.first:
                for slot, fresh in enumerate(fixed_r, start=1):
                    leaders = fresh.loc[d].dropna()
                    others = leaders.drop(key)
                    row[f"rival{slot}"] = others.idxmax()
                    row[f"margin{slot}"] = leaders[key] - others.max()
            for label, values in table.items():
                _, end, _ = windows[label]
                if i + end >= len(ix):
                    continue
                a = values.at[d, key]
                b = values.at[d, base]
                spy = partials[label].at[d, "SPY"]
                m = central[label].at[d]
                if not np.isfinite([a, b, spy, m]).all():
                    raise ValueError(f"{d} {kind} {key} {label} 평가값 누락")
                row[label] = a
                row["leader_" + label] = b
                row["gap_" + label] = a - b
                row["spy_" + label] = spy
                row["med_" + label] = m
                row["beat_" + label] = int(a > max(0, b))
                row["strong_" + label] = int(a > max(0, spy, m))
            row["sign"] = (
                "missing"
                if not np.isfinite(obs.res_fwd5)
                else "positive"
                if obs.res_fwd5 > e.EPS
                else "nonpositive"
            )
            rows.append(row)
    return pd.DataFrame(rows)


def groups(cases):
    for panel, frame in cases.groupby("panel"):
        for pool in ("all", "former", "other"):
            group = frame if pool == "all" else frame[frame.pool == pool]
            if group.empty:
                continue
            for period, (start, end) in e.PERIODS.items():
                part = group[group.day.between(start, end)]
                yield dict(panel=panel, pool=pool, period=period), part, start, end


def verify_first(cases):
    out = []
    for item, signals, start, end in groups(cases[cases["sample"] == "first"]):
        g = signals[signals.end2.between(start, end)]
        for mode, x in (
            ("all", g),
            ("flat", g[g.flat_confirm]),
            ("needs_change", g[~g.flat_confirm]),
        ):
            n = x[x.kept == 1]
            test = x[x.end8.between(start, end)]
            on_time = test[test.end11.between(start, end)]
            out.append(
                dict(
                    **item,
                    mode=mode,
                    n=len(x),
                    kept=len(n),
                    failed=len(x) - len(n),
                    positive_confirm=int((n.to_confirm > 0).sum()),
                    beat_confirm=int(n.beat_to_confirm.sum()),
                    evaluated=len(test),
                    strong=int(test.strong_after5.sum()),
                    both=int((test.kept * test.strong_after5).sum()),
                    common=len(on_time),
                    first5=int(on_time.strong_next5.sum()),
                    confirmed5=int(on_time.strong_after5.sum()),
                    first10=int(on_time.sustained.sum()),
                )
            )
    return pd.DataFrame(out)


def window_summary(cases):
    out = []
    for sample, all_cases in cases.groupby("sample"):
        for item, g, start, end in groups(all_cases):
            ready = g[g.end16.between(start, end)]
            for sign in ("positive", "nonpositive", "missing"):
                dates = ready[ready.sign == sign]
                if dates.empty:
                    continue
                out.append(
                    dict(
                        **item,
                        sample=sample,
                        test="residual",
                        flag=sign,
                        n=len(dates),
                        days=dates.day.nunique(),
                        names=dates.id.nunique(),
                        strong=int(dates.strong_late10.sum()),
                        opening=int(dates.strong_late_open.sum()),
                        price=dates.late10.mean(),
                        excess=(dates.late10 - dates.spy_late10).mean(),
                        median_excess=(dates.late10 - dates.spy_late10).median(),
                        overlapping=int(dates.sustained.sum()),
                        cyber=int((dates.id == "cyber").sum()),
                    )
                )
            if sample == "first":
                z = g[g.end8.between(start, end)]
                for kept, dates in z.groupby("kept"):
                    same = dates[dates.end11.between(start, end)]
                    out.append(
                        dict(
                            **item,
                            sample=sample,
                            test="confirmed",
                            flag="yes" if kept else "no",
                            n=len(dates),
                            days=dates.day.nunique(),
                            names=dates.id.nunique(),
                            strong=int(dates.strong_after5.sum()),
                            opening=int(dates.strong_after_open.sum()),
                            price=dates.after5.mean(),
                            excess=(dates.after5 - dates.spy_after5).mean(),
                            median_excess=(dates.after5 - dates.spy_after5).median(),
                            common=len(same),
                            first5=int(same.strong_next5.sum()),
                            confirmed5=int(same.strong_after5.sum()),
                            first10=int(same.sustained.sum()),
                            cyber=int((dates.id == "cyber").sum()),
                        )
                    )
            else:
                z = g[g.end5.between(start, end)]
                for beat, dates in z.groupby("beat_day1"):
                    same = dates[dates.end6.between(start, end)]
                    out.append(
                        dict(
                            **item,
                            sample=sample,
                            test="next_day",
                            flag="yes" if beat else "no",
                            n=len(dates),
                            days=dates.day.nunique(),
                            names=dates.id.nunique(),
                            beat4=int(dates.beat_rest4.sum()),
                            price=dates.rest4.mean(),
                            leader_diff=dates.gap_rest4.mean(),
                            common=len(same),
                            beat5=int(same.beat_next5.sum()),
                            price5=same.next5.mean(),
                            leader_diff5=same.gap_next5.mean(),
                            cyber=int((dates.id == "cyber").sum()),
                        )
                    )
    return pd.DataFrame(out)


def blocks(alerts, daily, ix):
    """주 가설의 관찰일에 대조군도 자체적으로 중복을 제거해 날짜별로 짝짓는다."""
    pool = daily[daily.scope & daily.old].sort_values(["project5", "id"])
    rows = []
    for panel, a in alerts[(alerts.rule == "main") & alerts.old].groupby("panel"):
        candidates = pool[pool.panel == panel]
        last = {}
        for day, t in a.groupby("day"):
            i = ix.get_loc(day)
            available = candidates[candidates.day == day]
            chosen = [
                row
                for row in available.itertuples(index=False)
                if i - last.get(row.id, -100) > e.HORIZON
            ]
            for rank, event in enumerate(t.sort_values("slot").itertuples(index=False)):
                row = dict(
                    panel=panel,
                    day=day,
                    end12=event.end12,
                    id=event.id,
                    slot=rank,
                    paired_id=event.paired_id,
                    recovery=event.recovery,
                    reach=event.reach,
                    sustained=event.sustained,
                    joint=event.joint,
                    excess=event.excess,
                )
                if rank < len(chosen):
                    comp = chosen[rank]
                    last[comp.id] = i
                    for key in (
                        "id",
                        "project5",
                        "recovery",
                        "reach",
                        "sustained",
                        "joint",
                        "excess",
                    ):
                        row["control_" + key] = getattr(comp, key)
                rows.append(row)
    return pd.DataFrame(rows)


def run(daily, alerts, cat, px, op):
    cases = compare_windows(daily, px, op, cat)
    waiting = cases[(cases.end5 != "") & (cases.end16 == "")].copy()
    pending = waiting["panel pool sample day id name end5 res_fwd5 sign end6".split()].copy()
    pending["as_of"] = px.index[-1]
    pending["sessions_to_end"] = 16 - pending.day.map(
        lambda d: len(px.index) - 1 - px.index.get_loc(d)
    )
    return dict(
        audit_events=cases,
        audit_first=verify_first(cases),
        audit_windows=window_summary(cases),
        audit_pairs=blocks(alerts, daily, px.index),
        incomplete=pending,
    )
