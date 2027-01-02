"""주도권 복귀와 사후 강세를 별도로 집계한다. 산출 폴더는 BRIEF.md와 같다."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from data.derived.analysis.sector_etf_20261231.early_return import engine as e
from data.derived.analysis.sector_etf_20261231.early_return import audit as checks
from data.derived.analysis.sector_etf_20261231.early_return import review


def done(df, start, end):
    return df[df.day.between(start, end) & df.end12.between(start, end)]


def unique(df, column="recovery"):
    return df.loc[df[column].fillna("").ne(""), column].nunique()


def score(data):
    def add(c):
        return int(data[c].sum())

    def avg(c):
        return data[c].mean()

    rec = data[data.reach == 1]
    dates = unique(data)
    out = dict(
        n=len(data),
        days=data.day.nunique(),
        n_themes=data.id.nunique(),
        reach=add("reach"),
        distinct=dates,
        miss=len(data) - add("reach"),
        early=rec.early.median(),
        persist=add("sustained"),
        joint=add("joint"),
        hit_themes=data.loc[data.joint == 1, "id"].nunique(),
        price=avg("future"),
        gap=avg("excess"),
        median_gap=data.excess.median(),
        clean=add("open_success"),
        joint_open=add("joint_open"),
        open_gap=avg("excess_open"),
        up5=add("up5"),
        lose5=add("fade"),
        giveback=add("gave"),
        mean5=avg("gap5"),
        no_beta=int(data.res5.isna().sum()),
        no_turn=int(data.active_share.isna().sum()),
        future_missing=int(data.sustained.isna().sum()),
        open_missing=int(data.open_success.isna().sum()),
    )
    if "paired_id" in data:
        out.update(
            pair_reach=add("paired_reach"),
            pair_distinct=unique(data, "paired_recovery"),
            pair_persist=add("paired_sustained"),
            pair_joint=add("paired_joint"),
            pair_gap=avg("paired_excess"),
            same=int(data.id.eq(data.paired_id).sum()),
            paired_open=add("paired_open_success"),
            paired_joint_open=add("paired_joint_open"),
        )
    return out


def aggregate(panel, alerts, *, thin=False):
    rows = []
    for name, d in panel[panel.scope].groupby("panel"):
        for grp in ["former"] if thin else ["former", "other"]:
            candidates = d[d.pool == grp]
            a = alerts[(alerts.panel == name) & (alerts.pool == grp)]
            rules = e.CORE if thin else e.RULES
            for period, (start, end) in e.PERIODS.items():
                for rule in ("all", *rules):
                    x = candidates if rule == "all" else a[a.rule == rule]
                    sig = x[x.day.between(start, end)]
                    t = done(sig, start, end)
                    rows.append(
                        dict(
                            panel=name,
                            pool=grp,
                            period=period,
                            rule=rule,
                            total=len(sig),
                            pending=len(sig) - len(t),
                            **score(t),
                        )
                    )
    return pd.DataFrame(rows)


def firsts(frame):
    data = frame[frame.old & frame["first"]].copy()
    rows = []
    for p, g in data.groupby("panel"):
        for period, (s, t) in {
            **e.PERIODS,
            "10월": ("2026-10-01", "2026-10-31"),
            "12월": ("2026-12-01", e.END),
        }.items():
            a = g[g.day.between(s, t) & g.end5.between(s, t)]
            b = a[a.end11.between(s, t)]
            rows.append(
                dict(
                    panel=p,
                    period=period,
                    first=len(a),
                    kept=int(a.kept.sum()),
                    flat=int(a.flat_confirm.sum()),
                    both=int((a.flat_confirm & (a.kept == 1)).sum()),
                    up5=int(a.up5.sum()),
                    avg5=a.r5.mean(),
                    median5=a.r5.median(),
                    spy5=a.spy5.mean(),
                    beta_ok=a.res_fwd5.count(),
                    res5=a.res_fwd5.mean(),
                    rho=a.market_rho.mean(),
                    done11=len(b),
                    stay=int(b.sustained.sum()),
                    open_stay=int(b.open_success.sum()),
                    avg10=b.future.mean(),
                    real_n=int(b.kept.sum()),
                    real_stay=int(b.loc[b.kept == 1, "sustained"].sum()),
                    no_n=int((b.kept == 0).sum()),
                    no_stay=int(b.loc[b.kept == 0, "sustained"].sum()),
                )
            )
    return data, pd.DataFrame(rows)


def original(frame):
    """원 신호의 당일 기준을 유지한 채 각 변수로 나눠 기록한다."""
    orig = frame[frame.old & frame.fast].copy()
    rows = []
    for p, g in orig.groupby("panel"):
        for period, (s, t) in e.PERIODS.items():
            a = g[g.day.between(s, t)]
            for rule in ("original", *e.RULES):
                z = a if rule == "original" else a[a[rule]]
                h = z[z.end5.between(s, t)]
                v = z[z.end20.between(s, t)]
                u = done(z, s, t)
                rows.append(
                    dict(
                        panel=p,
                        period=period,
                        rule=rule,
                        total=len(a),
                        marked=len(z),
                        n5=len(h),
                        up5=int(h.up5.sum()),
                        fade=int(h.fade.sum()),
                        gave=int(h.gave.sum()),
                        avg5=h.r5.mean(),
                        gap5=h.gap5.mean(),
                        n20=len(v),
                        led20=int(v.led20.sum()),
                        days20=unique(v, "back20"),
                        n12=len(u),
                        reach=int(u.reach.sum()),
                        persist=int(u.sustained.sum()),
                        joint=int(u.joint.sum()),
                    )
                )
    return orig, pd.DataFrame(rows)


def recovered(history, alerts, ix):
    """실제 복귀일부터 되짚는다. D+12를 못 채운 예고도 실제 복귀 확인 시 별도 처리."""
    rows = []
    for h in history.itertuples(index=False):
        pool = alerts[
            (alerts.panel == h.panel)
            & alerts.old
            & (alerts.id == h.id)
            & (alerts.day >= h.start)
            & (alerts.day < h.raw)
        ]
        for rule in e.RULES:
            g = pool[pool.rule == rule]
            if len(g) > 1:
                raise AssertionError("같은 복귀에 중복 알림")
            date = g.day.iat[0] if len(g) else ""
            rows.append(
                dict(
                    panel=h.panel,
                    id=h.id,
                    name=h.name,
                    day=h.day,
                    raw=h.raw,
                    start=h.start,
                    rule=rule,
                    alert=date,
                    early=ix.get_loc(h.raw) - ix.get_loc(date) if date else np.nan,
                    mature=bool(date and g.end12.iat[0]),
                    attributed=bool(date and g.recovery.iat[0] == h.day),
                )
            )
    return pd.DataFrame(rows)


def forward(alerts):
    """선택에 들어가는 훈련 마지막 날은 평가 월의 첫날보다 빠르다."""
    parts = []
    logs = []
    for p, g in alerts[alerts.old].groupby("panel"):
        for month in range(9, 13):
            anchor = pd.Timestamp(2026, month, 1)
            a, b, c, d = [
                x.date().isoformat()
                for x in [
                    anchor - pd.DateOffset(months=2),
                    anchor - pd.Timedelta(days=1),
                    anchor,
                    anchor + pd.offsets.MonthEnd(0),
                ]
            ]
            trained = done(g, a, b)
            rates = {}
            evidence = {}
            for rule in e.CHOICES:
                h = trained[trained.rule == rule]
                good = int(h.joint.sum())
                evidence["train_" + rule] = len(h)
                evidence["good_" + rule] = good
                if len(h) >= 3:
                    rates[rule] = good / len(h)
            winner = max(rates, key=rates.get) if rates else "base"
            test = g[g.day.between(c, d) & g.end12.ne("")]
            for method in ("rolling", *e.CHOICES):
                choice = winner if method == "rolling" else method
                z = test.loc[test.rule == choice].copy()
                logs.append(
                    dict(
                        panel=p,
                        month=month,
                        from_day=a,
                        until=b,
                        first_day=c,
                        last_day=d,
                        policy=method,
                        chosen=choice,
                        fallback=not bool(rates),
                        **evidence,
                        **score(z),
                    )
                )
                z["policy"] = method
                z["month"] = month
                parts.append(z)
    out = pd.concat(parts, ignore_index=True)
    summary = []
    for (p, q), g in out.groupby(["panel", "policy"]):
        for period, (s, t) in {
            "9월 이후": ("2026-09-01", e.END),
            "4분기": e.PERIODS["4분기"],
            "11월 이후": e.PERIODS["11월 이후"],
        }.items():
            h = done(g, s, t).sort_values("day")
            overlap = (h.groupby("id").end12.shift(1).fillna("") >= h.day).sum()
            summary.append(dict(panel=p, policy=q, period=period, overlap=overlap, **score(h)))
    return pd.DataFrame(logs), pd.DataFrame(summary), out


def draw_dates(n, width=12):
    """원형 날짜 블록. 단면은 함께 뽑고 모든 시드를 합친다."""
    if n < width:
        raise ValueError("기간이 블록보다 짧음")
    all_draws = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        first = rng.integers(0, n, size=(500, (n + width - 1) // width))
        sample = (first[:, :, None] + np.arange(width)) % n
        all_draws.append(sample.reshape(500, -1)[:, :n])
    return np.vstack(all_draws)


def intervals(alerts, ix):
    # 0개인 재표집은 성공률의 분모로 쓰지 않는다. 차이는 짝을 함께 뽑는다.
    rows = []
    pairs = (
        "early_success",
        "joint",
        "sustained",
        "excess",
        "extra_joint",
        "extra_persist",
        "extra_gap",
    )
    for period, (s, t) in e.PERIODS.items():
        days = ix[(ix >= s) & (ix <= t)]
        days = days[: -e.HORIZON]
        draws = draw_dates(len(days))
        counts = np.zeros((len(draws), len(days)), dtype=np.int16)
        np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
        frame = done(alerts[(alerts.panel == "theme") & alerts.old], s, t)
        for rule in e.RULES:
            g = frame[frame.rule == rule].copy()
            g["early_success"] = g.reach
            g["extra_joint"] = g.joint - g.paired_joint
            g["extra_persist"] = g.sustained - g.paired_sustained
            g["extra_gap"] = g.excess - g.paired_excess
            g["count"] = 1
            table = g.groupby("day")[[*pairs, "count"]].sum().reindex(days, fill_value=0)
            m = counts @ table.to_numpy(dtype=float)
            ok = m[:, -1] > 0
            for j, label in enumerate(pairs):
                values = m[ok, j] / m[ok, -1]
                lo, hi = np.percentile(values, [2.5, 97.5]) if len(values) else (np.nan, np.nan)
                rows.append(
                    dict(
                        period=period,
                        rule=rule,
                        field=label,
                        n=len(g),
                        observed=g[label].mean(),
                        lo=lo,
                        hi=hi,
                        draws=len(draws),
                        valid=len(values),
                        empty=int((~ok).sum()),
                    )
                )
    return pd.DataFrame(rows)


def contributions(alerts):
    rows = []
    g = alerts[(alerts.panel == "theme") & alerts.old]
    for period, (s, t) in e.PERIODS.items():
        for r, a in done(g, s, t).groupby("rule"):
            for key, part in [
                ("all", a),
                ("without_cyber", a[a.id != "cyber"]),
                *list(a.groupby("id")),
            ]:
                rows.append(
                    dict(
                        period=period,
                        rule=r,
                        key=key,
                        contribution=part.excess.sum(),
                        dated_count=part.day.nunique(),
                        **score(part),
                    )
                )
    return pd.DataFrame(rows)


def run():
    tag, cat, px, op, turn = e.load()
    print("검증", tag, flush=True)
    data, alerts, h = e.with_comparison(cat, px, op, turn)
    e.reconcile(data, h)
    ready = done(data[data.scope], e.START, e.END)
    if ready[["joint", "reach", "open_success", "sustained", "excess"]].isna().any().any():
        raise ValueError("본표 결측을 확인하세요")
    full = aggregate(data, alerts)
    fast, sub = original(data)
    those, first = firsts(data)
    walk, months, signals = forward(alerts)
    tests = intervals(alerts, px.index)
    reduced, small, rh = e.with_comparison(cat, px, op, turn, thin=True)
    _, audit = e.thin_list(cat, px)
    return tag, dict(
        daily=data,
        alerts=alerts,
        summary=full,
        rebounds=fast,
        breakdown=sub,
        first_day=those,
        first_summary=first,
        actual=h,
        hits=recovered(h, alerts, px.index),
        walk=walk,
        walk_summary=months,
        walk_events=signals,
        intervals=tests,
        contribution=contributions(alerts),
        thin_universe=audit,
        thin_alerts=small,
        thin=aggregate(reduced, small, thin=True),
        thin_actual=rh,
        **checks.run(data, alerts, cat, px, op),
    )


def main():
    tag, files = run()
    _, catalog, prices, _, _ = e.load()
    html = review.render(files["audit_events"], files["alerts"], tag, catalog, prices)
    for stem, frame in files.items():
        frame.to_csv(
            e.HERE / (stem + ".csv"), index=False, lineterminator="\n", float_format="%.10g"
        )
    (e.HERE / "review.html").write_text(html, encoding="utf-8", newline="\n")
    print(tag, {k: len(v) for k, v in files.items()})
    print(
        files["summary"]
        .query("panel=='theme' & pool=='former' & period=='7월 이후'")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
